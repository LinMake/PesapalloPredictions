"""Compare ridge, matched-input MLPs, and a role-aware Siamese model."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from context_features import ROLES, WINDOWS, match_context, reliable_roster
from data_construction import BASE_PATH
from evaluate_expanded import (
    REPORT_YEAR, VALIDATION_YEARS, archive_offsets, bootstrap_delta, make_features,
    matrices, score,
)
from expanded_features import build_archival_team_frame, local_day
from model_fit import set_seed


HITS = ("base", "form", "hit", "spatial", "pitcher")
CONTEXT = ("context", "venue")
CURRENT = "Current archive + hit ridge"
SEEDS = (42, 43, 44)
BLENDS = (0.25, 0.50, 0.75)


def join_context(frame, data_dir, context_file, prepared_context):
    if prepared_context is None:
        matches = pd.read_csv(data_dir / "all_home_runner_at_3.csv")
        matches["date"] = pd.to_datetime(matches["date"], utc=True)
        meta = match_context(matches, pd.read_csv(context_file))
        reliable = reliable_roster(data_dir, matches, frame["game_id"].astype(int))
        prepared_context = meta.merge(reliable, on="game_id", validate="one_to_one")
    context = prepared_context.copy()
    context["game_id"] = context["game_id"].astype(str)
    frame["game_id"] = frame["game_id"].astype(str)
    frame = frame.merge(context, on="game_id", validate="one_to_one")
    venue_indicators = pd.get_dummies(frame["stadium"], prefix="venue", dtype=float)
    pairs = {}
    for role in ROLES:
        prefix = f"rel_{role}_home_"
        for col in frame.filter(regex=f"^{prefix}"):
            suffix = col[len(prefix):]
            other = frame[f"rel_{role}_away_{suffix}"]
            pairs[f"reliable_{role}_diff_{suffix}"] = frame[col] - other
            pairs[f"reliable_{role}_avg_{suffix}"] = (frame[col] + other) / 2
    return pd.concat([frame, venue_indicators, pd.DataFrame(pairs, index=frame.index)], axis=1)


class FlatMLP(nn.Module):
    def __init__(self, feature_count, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(feature_count, width), nn.Tanh(),
                                 nn.Dropout(0.10), nn.Linear(width, 1))

    def forward(self, x, *unused):
        return self.net(x).squeeze(-1)


class RoleSiamese(nn.Module):
    def __init__(self, feature_count, role_dim):
        super().__init__()
        self.context = FlatMLP(feature_count, 16)
        self.roles = nn.ModuleList(nn.Sequential(nn.Linear(role_dim, 8), nn.Tanh()) for _ in ROLES)
        self.attack = nn.Sequential(nn.Linear(32, 12), nn.Tanh(), nn.Linear(12, 1, bias=False))

    def forward(self, context, home, away):
        home_codes = [encoder(home[:, pos]) for pos, encoder in enumerate(self.roles)]
        away_codes = [encoder(away[:, pos]) for pos, encoder in enumerate(self.roles)]
        home_score = self.attack(torch.cat(home_codes[:3] + [away_codes[-1]], dim=1))
        away_score = self.attack(torch.cat(away_codes[:3] + [home_codes[-1]], dim=1))
        return self.context(context) + (home_score - away_score).squeeze(-1)


def role_inputs(train, test):
    def collect(frame, side):
        blocks = []
        for role in ROLES:
            prefix = f"rel_{role}_{side}_"
            cols = sorted(col for col in frame if col.startswith(prefix))
            blocks.append(frame[cols].to_numpy(dtype=float))
        return np.stack(blocks, axis=1)

    reference = np.concatenate([collect(train, side) for side in ("home", "away")])
    keep = np.isfinite(reference).any(axis=0)
    # A role with sparse data remains centered at the train mean.
    reference = np.where(keep, reference, 0)
    median = np.nanmedian(reference, axis=0)
    reference = np.where(np.isfinite(reference), reference, median)
    average, deviation = reference.mean(axis=0), reference.std(axis=0)
    deviation[deviation < 1e-8] = 1

    def transform(frame):
        sides = []
        for side in ("home", "away"):
            values = collect(frame, side)
            values = np.where(keep & np.isfinite(values), values, median)
            sides.append(np.clip((values-average)/deviation, -5, 5))
        return sides

    return transform(train), transform(test)


def train_neural(x, y, actual, model_factory, roles=None):
    if roles is None:
        roles = ([], [])
    train = [torch.as_tensor(values, dtype=torch.float32) for values in [x, *roles[0]]]
    test = [torch.as_tensor(values, dtype=torch.float32) for values in [y, *roles[1]]]
    target = torch.as_tensor(actual.to_numpy(), dtype=torch.float32)
    forecasts = {epoch: [] for epoch in (6, 16)}
    for seed in SEEDS:
        set_seed(seed)
        model = model_factory()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.03)
        batches = DataLoader(TensorDataset(*train, target), batch_size=64, shuffle=True)
        for epoch in range(1, 17):
            model.train()
            for batch in batches:
                *features, labels = batch
                loss = nn.functional.binary_cross_entropy_with_logits(model(*features), labels)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            if epoch in forecasts:
                model.eval()
                with torch.no_grad():
                    forecasts[epoch].append(torch.sigmoid(model(*test)).numpy())
    return {epoch: np.mean(members, axis=0, dtype=np.float64) for epoch, members in forecasts.items()}


def add_blends(predictions, label, prob, archive):
    for blend in BLENDS:
        predictions[f"{label} w={blend:g}"] = (1-blend)*archive + blend*prob


def fold(frame, archival, year, n_choices):
    years = local_day(frame["date"]).dt.year
    train, test = frame.loc[years < year], frame.loc[years == year]
    offset = archive_offsets(archival, test, year, half_life=7)
    archive = 1/(1+np.exp(-offset))
    actual = train["result"]
    result = {}
    x, y = matrices(train, test, HITS, balance=True)
    control = LogisticRegression(C=0.03, max_iter=1000).fit(x, actual)
    result[CURRENT] = (archive+control.predict_proba(y)[:, 1])/2
    for c in (0.03, 0.15):
        candidate = LogisticRegression(C=c, max_iter=1000).fit(x, actual)
        add_blends(result, f"Ridge same inputs C={c:g}", candidate.predict_proba(y)[:, 1], archive)

    def mlps(label, x, y, widths):
        for width in widths:
            factory = lambda: FlatMLP(x.shape[1], width)
            for epoch, prob in train_neural(x, y, actual, factory).items():
                add_blends(result, f"{label} d={width} e={epoch}", prob, archive)

    mlps("MLP same inputs", x, y, (16, 32))
    roles = role_inputs(train, test)
    for n in n_choices:
        families = HITS + CONTEXT + ((f"h2h{n}", "series") if n else ())
        x, y = matrices(train, test, families, balance=True)
        for c in (0.03, 0.15):
            ridge = LogisticRegression(C=c, max_iter=1000).fit(x, actual)
            add_blends(result, f"Ridge context N={n} C={c:g}", ridge.predict_proba(y)[:, 1], archive)
        mlps(f"MLP context N={n}", x, y, (16,))

        ax, ay = matrices(train, test, families + ("reliable",), balance=True)
        ridge = LogisticRegression(C=0.03, max_iter=1000).fit(ax, actual)
        add_blends(result, f"Ridge reliable N={n}", ridge.predict_proba(ay)[:, 1], archive)
        mlps(f"MLP reliable N={n}", ax, ay, (16,))

        factory = lambda: RoleSiamese(x.shape[1], roles[0][0].shape[-1])
        for epoch, prob in train_neural(x, y, actual, factory, roles=roles).items():
            add_blends(result, f"Role Siamese N={n} e={epoch}", prob, archive)

        wx, wy = matrices(train, test, families + ("observed",), balance=True)
        weather_ridge = LogisticRegression(C=0.03, max_iter=1000).fit(wx, actual)
        add_blends(result, f"Observed weather ridge N={n}", weather_ridge.predict_proba(wy)[:, 1], archive)
        mlps(f"Observed weather MLP N={n}", wx, wy, (16,))

    cols = ["game_id", "date", "home", "away", "result", "context_playoff",
            "context_home_venue_count", "context_away_venue_count",
            "form_diff_lineup_retained", "form_avg_lineup_retained", "hit_avg_hit_all_located_15"]
    report = test[cols].reset_index(drop=True)
    print(f"{year}: {len(train)} training, {len(report)} held out, {len(result)} candidate forecasts")
    return report, result


def context_ablation(frame, archival, years):
    """Add one context family at a time to the same hit ridge."""
    blocks = {
        "Hit ridge": (),
        "Phase": ("context_playoff",),
        "Stadium": tuple(col for col in frame if col.startswith("venue_") or (
            col.startswith(("context_home_venue_", "context_away_venue_"))
        )),
        "Past venue weather": tuple(col for col in frame if col.startswith("context_venue_")),
        "Head-to-head N=6": tuple(col for col in frame if col.startswith("h2h6_")),
        "Observed rain and wind": ("observed_rain", "observed_wind"),
    }
    season = local_day(frame["date"]).dt.year
    rows = []
    for year in years:
        train, test = frame.loc[season < year], frame.loc[season == year]
        archive = 1/(1+np.exp(-archive_offsets(archival, test, year, half_life=7)))
        for block, columns in blocks.items():
            additions = frame[list(columns)].add_prefix("ablate_")
            ready_train = train.join(additions)
            ready_test = test.join(additions)
            x, y = matrices(ready_train, ready_test, HITS + ("ablate",), balance=True)
            model = LogisticRegression(C=0.03, max_iter=1000).fit(x, train["result"])
            probability = model.predict_proba(y)[:, 1]
            for weight in (0.25, 0.5):
                blend = (1-weight)*archive + weight*probability
                rows.append(dict(year=year, block=block, ridge_weight=weight,
                                 matches=len(test), **score(test["result"], blend)))
    return pd.DataFrame(rows)


def pooled_scores(folds):
    actual = np.concatenate([test["result"].to_numpy() for test, _ in folds])
    return pd.DataFrame([
        dict(model=name, **score(actual, np.concatenate([probs[name] for _, probs in folds])))
        for name in folds[0][1]
    ]).sort_values(["log_loss", "model"])


def logit(prob):
    clipped = np.clip(prob, 1e-6, 1-1e-6)
    return np.log(clipped/(1-clipped)).reshape(-1, 1)


def subgroup_scores(report, model_columns):
    retained = report["form_avg_lineup_retained"] - report["form_diff_lineup_retained"].abs()/2
    subsets = {
        "regular season": report["context_playoff"].eq(0),
        "playoffs": report["context_playoff"].eq(1),
        "at least one team retained at most nine": retained.lt(10),
        "both teams retained at least ten": retained.ge(10),
        "higher spatial coverage": report["hit_avg_hit_all_located_15"].ge(0.8),
        "lower spatial coverage": report["hit_avg_hit_all_located_15"].lt(0.8),
    }
    rows = []
    for label, mask in subsets.items():
        subset = report.loc[mask]
        if subset["result"].nunique() < 2:
            continue
        for model, column in model_columns.items():
            rows.append(dict(group=label, matches=len(subset), model=model,
                             **score(subset["result"], subset[column])))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(BASE_PATH))
    parser.add_argument("--context-file", type=Path, required=True, help="CSV from export_match_context.py.")
    parser.add_argument("--feature-file", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or args.data_dir / "nn_data"
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    archival = build_archival_team_frame(args.data_dir)
    frame = join_context(make_features(args), args.data_dir, args.context_file, None)
    context_ablation(frame, archival, (*VALIDATION_YEARS, REPORT_YEAR)).to_csv(
        output/"context_ablation.csv", index=False
    )
    folds = [fold(frame, archival, year, (0, *WINDOWS)) for year in VALIDATION_YEARS]
    rankings = pooled_scores(folds)
    for year, (held_out, probabilities) in zip(VALIDATION_YEARS, folds):
        rankings[f"log_loss_{year}"] = rankings["model"].map({
            name: score(held_out["result"], prob)["log_loss"] for name, prob in probabilities.items()
        })
    rankings.to_csv(output/"context_validation.csv", index=False)
    prospective = rankings.loc[~rankings["model"].str.startswith("Observed")]
    selected = prospective.iloc[0]["model"]
    select_weather = rankings.loc[rankings["model"].str.startswith("Observed")].iloc[0]["model"]
    window_model = prospective.loc[prospective["model"].str.startswith("Ridge context")].iloc[0]["model"]
    print("Selected prospective candidate:", selected)
    print("Best context ridge H2H setting:", window_model)
    print("Best weather-observation sensitivity candidate:", select_weather)
    print(prospective.head(15).to_string(index=False))
    report, predictions = fold(frame, archival, REPORT_YEAR, (0, *WINDOWS))
    report["current_prob_home"] = predictions[CURRENT]
    report["selected_prob_home"] = predictions[selected]
    report["observed_weather_prob_home"] = predictions[select_weather]
    best_neural = prospective.loc[prospective["model"].str.startswith(("MLP", "Role Siamese"))].iloc[0]["model"]
    best_role = prospective.loc[prospective["model"].str.startswith("Role Siamese")].iloc[0]["model"]
    report["neural_prob_home"] = predictions[best_neural]
    report["role_prob_home"] = predictions[best_role]
    report["neural_model"] = best_neural
    report["role_model"] = best_role
    actual = np.concatenate([known_rows["result"] for known_rows, _ in folds])
    calibration_rows = []
    for label, model in (("selected", selected), ("neural", best_neural), ("role", best_role)):
        known = np.concatenate([prob[model] for _, prob in folds])
        calibration = LogisticRegression(C=100, max_iter=1000).fit(logit(known), actual)
        calibrated = calibration.predict_proba(logit(predictions[model]))[:, 1]
        report[f"calibrated_{label}_prob_home"] = calibrated
        calibration_rows.append(dict(
            model=model, intercept=calibration.intercept_[0], slope=calibration.coef_[0, 0],
            uncalibrated_2026_log_loss=score(report["result"], predictions[model])["log_loss"],
            calibrated_2026_log_loss=score(report["result"], calibrated)["log_loss"],
        ))
    pd.DataFrame(calibration_rows).to_csv(output/"context_calibration.csv", index=False)
    report["selected_model"] = selected
    report.to_csv(output/"context_predictions_2026.csv", index=False)
    summaries = [
        dict(model=name, **score(report["result"], probability))
        for name, probability in predictions.items()
    ]
    summaries.append(dict(model="Calibrated selected",
                          **score(report["result"], report["calibrated_selected_prob_home"])))
    scores = pd.DataFrame(summaries).sort_values(["log_loss", "model"])
    scores.to_csv(output/"context_scores_2026.csv", index=False)
    model_columns = {CURRENT: "current_prob_home", selected: "selected_prob_home",
                     best_neural: "neural_prob_home", best_role: "role_prob_home"}
    subgroup_scores(report, model_columns).to_csv(output/"context_subgroups_2026.csv", index=False)
    for name in dict.fromkeys((CURRENT, selected, best_neural, best_role, select_weather, "Calibrated selected")):
        print(scores.loc[scores["model"].eq(name)].to_string(index=False))
    print("2026 prospective delta, paired 95% match-day interval:",
          bootstrap_delta(report, predictions[CURRENT], predictions[selected]))


if __name__ == "__main__":
    main()
