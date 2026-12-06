"""Benchmark broader pre-match features against the team GLM."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from data_construction import BASE_PATH, build_datasets, prepare_data
from expanded_features import START_YEAR, build_archival_team_frame, build_feature_frame, local_day
from model_fit import set_seed


VALIDATION_YEARS = (2022, 2023, 2025)
REPORT_YEAR = 2026
HISTORY = dict(
    batter_history_n=15, pitcher_history_n=10, team_position_history_n=8,
    team_runner_history_n=50, team_pwt_history_n=60, player_sample_size=20,
)
BASELINE = "Team GLM"
TEAM = ("base", "form")
ALL = TEAM + ("player", "hit", "spatial", "pitcher")


def make_features(args):
    if args.feature_file is not None and args.feature_file.is_file():
        frame = pd.read_csv(args.feature_file, dtype={"game_id": str})
    else:
        ctx = prepare_data(args.data_dir)
        features = build_datasets(ctx=ctx, progress=False, start_year=START_YEAR, **HISTORY)
        frame = build_feature_frame(args.data_dir, ctx, features)
        if args.feature_file is not None:
            args.feature_file.parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(args.feature_file, index=False)
    frame["date"] = pd.to_datetime(frame["date"], utc=True)
    return frame.sort_values(["date", "game_id"]).reset_index(drop=True)


def matrices(train, test, families, balance):
    cols = [
        col for col in train if col.split("_", 1)[0] in families
        and train[col].notna().mean() >= 0.1 and train[col].nunique(dropna=True) > 1
    ]
    baseline = families == ("base",)
    x, y = train[cols].to_numpy(dtype=float), test[cols].to_numpy(dtype=float)
    median = np.nanmedian(x, axis=0)
    x, y = [np.where(np.isfinite(values), values, median) for values in (x, y)]
    std = x.std(axis=0)
    std[std < 1e-8] = 1
    mean = x.mean(axis=0)
    x, y = [(values - mean) / std for values in (x, y)]
    if not baseline:
        x, y = np.clip(x, -6, 6), np.clip(y, -6, 6)
    if balance:
        groups = [col.split("_", 1)[0] for col in cols]
        scale = np.sqrt([max(1, groups.count(group) / 10) for group in groups])
        x, y = x / scale, y / scale
    return x, y


class SharedTeamTower(nn.Module):
    def __init__(self, feature_count):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(feature_count, 24), nn.Tanh())
        self.adjust = nn.Linear(24, 1, bias=False)
        nn.init.zeros_(self.adjust.weight)

    def forward(self, home, away):
        home_code = self.encode(home)
        away_code = self.encode(away)
        comparison = (home_code - away_code) * torch.sigmoid(home_code + away_code)
        return self.adjust(comparison).squeeze(-1)


def paired_team_arrays(train, test):
    diffs = [
        col for col in train if "_diff_" in col
        and col.replace("_diff_", "_avg_", 1) in train
        and train[col].notna().mean() >= 0.1 and train[col].nunique(dropna=True) > 1
    ]
    means = [col.replace("_diff_", "_avg_", 1) for col in diffs]
    def split(frame):
        middle = frame[means].to_numpy(dtype=float)
        half = frame[diffs].to_numpy(dtype=float) * 0.5
        return middle + half, middle - half
    reference = np.concatenate(split(train))
    median = np.nanmedian(reference, axis=0)
    reference = np.where(np.isfinite(reference), reference, median)
    average, deviation = reference.mean(axis=0), reference.std(axis=0)
    deviation[deviation < 1e-8] = 1
    families = [col.split("_", 1)[0] for col in diffs]
    weights = np.sqrt([max(1, families.count(family) / 10) for family in families])
    def transform(frame):
        return [
            torch.tensor(np.clip((np.where(np.isfinite(side), side, median) - average)
                                 / deviation, -6, 6) / weights, dtype=torch.float32)
            for side in split(frame)
        ]
    return transform(train), transform(test)


def siamese_predictions(train, test, train_offset, test_offset, label="Expanded Siamese"):
    prior, held_out = paired_team_arrays(train, test)
    target = torch.tensor(train["result"].to_numpy(), dtype=torch.float32)
    offsets = torch.tensor(train_offset, dtype=torch.float32)
    offsets_test = torch.tensor(test_offset, dtype=torch.float32)
    training = TensorDataset(*prior, target, offsets)
    loss_fn = nn.BCEWithLogitsLoss()
    forecasts = {(epoch, weight): [] for epoch in (8, 24) for weight in (0.25, 1.0)}
    for seed in (42, 43, 44):
        set_seed(seed)
        model = SharedTeamTower(prior[0].shape[1])
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.02)
        batches = DataLoader(training, batch_size=64, shuffle=True)
        for epoch in range(1, 25):
            for home, away, actual, base in batches:
                correction = model(home, away)
                loss = loss_fn(base + correction, actual) + 0.08 * correction.square().mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            if epoch in (8, 24):
                with torch.no_grad():
                    correction = model(*held_out)
                    for weight in (0.25, 1.0):
                        probability = torch.sigmoid(offsets_test + weight * correction).numpy()
                        forecasts[epoch, weight].append(probability)
    return {
        f"{label} e={epoch} w={weight:g}": np.mean(members, axis=0, dtype=np.float64)
        for (epoch, weight), members in forecasts.items()
    }


def archive_offsets(archival, test, year, half_life):
    history = archival.loc[local_day(archival["date"]).dt.year < year]
    x, y = matrices(history, test, ("form",), balance=True)
    age = (test["date"].min() - history["date"]).dt.days.to_numpy() / 365.25
    weights = 0.5 ** (age / half_life)
    model = LogisticRegression(C=0.15, max_iter=1000).fit(x, history["result"], sample_weight=weights)
    return model.decision_function(y)


def candidate_predictions(train, test, archival, year):
    predictions = {}
    groups = {
        "team form": TEAM, "player": TEAM + ("player",),
        "hits": TEAM + ("hit", "spatial", "pitcher"), "all": ALL,
    }
    x, y = matrices(train, test, ("base",), balance=False)
    control = LogisticRegression(max_iter=1000).fit(x, train["result"])
    predictions[BASELINE] = control.predict_proba(y)[:, 1]
    predictions.update(siamese_predictions(train, test, control.decision_function(x), control.decision_function(y)))
    for name, families in groups.items():
        x, y = matrices(train, test, families, balance=True)
        for c in (0.03, 0.15, 0.75):
            model = LogisticRegression(C=c, max_iter=1000).fit(x, train["result"])
            predictions[f"Ridge {name} C={c:g}"] = model.predict_proba(y)[:, 1]

    for name, families in (("team form", TEAM), ("all", ALL)):
        x, y = matrices(train, test, families, balance=False)
        boost = HistGradientBoostingClassifier(
            learning_rate=0.07, max_iter=75, max_leaf_nodes=7, min_samples_leaf=25,
            l2_regularization=8, early_stopping=False, random_state=42,
        ).fit(x, train["result"])
        predictions[f"Boosted {name}"] = boost.predict_proba(y)[:, 1]
        forest = ExtraTreesClassifier(
            n_estimators=300, max_depth=5, min_samples_leaf=20, max_features=0.5,
            n_jobs=2, random_state=42,
        ).fit(x, train["result"])
        predictions[f"Trees {name}"] = forest.predict_proba(y)[:, 1]

    for half_life in (3, 7):
        offsets = archive_offsets(archival, test, year, half_life)
        predictions[f"Archive form GLM h={half_life}"] = 1 / (1 + np.exp(-offsets))

    # Train the correction on archive forecasts that were made before each
    # training season, so it cannot learn from the baseline's in-sample errors.
    seasons = local_day(train["date"]).dt.year
    anchor_train = np.empty(len(train))
    for season in seasons.unique():
        in_season = seasons.eq(season)
        anchor_train[in_season.to_numpy()] = archive_offsets(
            archival, train.loc[in_season], season, 7
        )
    anchor_test = archive_offsets(archival, test, year, 7)
    archive_models = siamese_predictions(
        train, test, anchor_train, anchor_test, label="Archive Siamese"
    )
    archive_probability = predictions["Archive form GLM h=7"]
    for name in ("Ridge hits C=0.03", "Trees all"):
        for weight in (0.25, 0.50):
            archive_models[f"Archive + {name} w={weight:g}"] = (
                (1 - weight) * archive_probability + weight * predictions[name]
            )

    for name, probability in list(predictions.items()):
        if name != BASELINE:
            predictions[f"{name} + GLM"] = 0.5 * (probability + predictions[BASELINE])
    predictions.update(archive_models)
    return predictions


def fold(frame, archival, year):
    years = local_day(frame["date"]).dt.year
    train, test = frame.loc[years < year], frame.loc[years == year]
    if train.empty or test.empty:
        raise ValueError(f"Missing training or held-out rows for {year}.")
    predictions = candidate_predictions(train, test, archival, year)
    report = test[["game_id", "date", "home", "away", "result"]].reset_index(drop=True)
    print(f"{year}: {len(train)} training, {len(test)} held out, {len(predictions)} candidates")
    return report, predictions


def score(actual, probability):
    return {
        "log_loss": log_loss(actual, probability, labels=[0, 1]),
        "brier": brier_score_loss(actual, probability),
        "auc": roc_auc_score(actual, probability),
    }


def bootstrap_delta(report, control, candidate):
    actual = report["result"].to_numpy()
    control = np.clip(np.where(actual == 1, control, 1 - control), 1e-12, 1)
    candidate = np.clip(np.where(actual == 1, candidate, 1 - candidate), 1e-12, 1)
    paired = pd.DataFrame({"day": local_day(report["date"]), "delta": np.log(control / candidate)})
    by_day = paired.groupby("day")["delta"].agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(42)
    sample = by_day[rng.integers(len(by_day), size=(5000, len(by_day)))]
    delta = sample[:, :, 0].sum(axis=1) / sample[:, :, 1].sum(axis=1)
    return np.quantile(delta, [0.025, 0.975])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(BASE_PATH))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--feature-file", type=Path,
                        help="Explicit reusable feature CSV. Delete it after changing inputs or features.")
    args = parser.parse_args()
    output = args.output_dir or args.data_dir / "nn_data"
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    frame = make_features(args)
    print(f"Design matrix: {len(frame)} matches and {len(frame.columns)-5} features")
    archival = build_archival_team_frame(args.data_dir)
    print(f"Team-only training archive: {len(archival)} matches")
    folds = [fold(frame, archival, year) for year in VALIDATION_YEARS]
    targets = np.concatenate([report["result"].to_numpy() for report, _ in folds])
    ranks = []
    for name in folds[0][1]:
        pooled = np.concatenate([predictions[name] for _, predictions in folds])
        row = dict(model=name, **score(targets, pooled))
        for year, (report, predictions) in zip(VALIDATION_YEARS, folds):
            row[f"log_loss_{year}"] = log_loss(report["result"], predictions[name], labels=[0, 1])
        ranks.append(row)
    rankings = pd.DataFrame(ranks).sort_values(["log_loss", "model"])
    selected = rankings.iloc[0]["model"]
    rankings.to_csv(output / "expanded_validation.csv", index=False)
    print(rankings.head(12).to_string(index=False))
    print("Selected from pre-2026 validation:", selected)

    report, predictions = fold(frame, archival, REPORT_YEAR)
    for name in (BASELINE, selected):
        print(name, score(report["result"], predictions[name]))
    delta = bootstrap_delta(report, predictions[BASELINE], predictions[selected])
    print("2026 candidate minus baseline log loss, 95% match-day interval:", delta)
    report["glm_prob_home"] = predictions[BASELINE]
    report["selected_prob_home"] = predictions[selected]
    report["selected_model"] = selected
    report.to_csv(output / f"expanded_predictions_{REPORT_YEAR}.csv", index=False)
    retrospective = pd.DataFrame([
        dict(model=name, **score(report["result"], probability))
        for name, probability in predictions.items()
    ])
    retrospective.to_csv(output / f"expanded_scores_{REPORT_YEAR}.csv", index=False)


if __name__ == "__main__":
    main()
