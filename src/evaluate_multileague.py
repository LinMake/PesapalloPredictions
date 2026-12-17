"""Evaluate shared and league-conditioned Siamese corrections on men's Superpesis."""

import argparse
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from data_construction import build_datasets, prepare_data
from evaluate_siamese import FIT_WINDOWS, SiameseCorrection, metrics, sigmoid
from model_fit import DEVICE, TEAM_FEATURE_COLS, prepare_inputs, set_seed

TARGET = "Miesten Superpesis"
LEAGUES = (TARGET, "Miesten Ykk\u00f6spesis", "Naisten Superpesis", "Naisten Ykk\u00f6spesis")
VALIDATION_YEARS = (2023, 2025)
REPORT_YEAR = 2026
START_YEAR = 2021
CHECKPOINTS = (4, 8, 12)
RESIDUAL_WEIGHTS = (0.25, 0.5, 1.0)
SEEDS = (42, 43)
VARIANTS = ("Men-only Siamese", "Pooled Siamese", "League-conditioned Siamese")


class SeasonSiamese(SiameseCorrection):
    """Reuse the shared matchup encoder and optionally condition its readout."""

    def __init__(self, spatial_dim, team_dim, conditioned):
        super().__init__(spatial_dim, team_dim)
        self.context_gate = nn.Linear(len(LEAGUES) + 1, 32, bias=False) if conditioned else None

    def forward(self, home_batters, away_batters, home_pitcher, away_pitcher,
                home_team, away_team, home_mask, away_mask, context):
        home = self.attack(home_batters, away_pitcher, home_team, home_mask)
        away = self.attack(away_batters, home_pitcher, away_team, away_mask)
        difference = home - away
        if self.context_gate is not None:
            difference = difference * (1 + torch.tanh(self.context_gate(context)))
        runs = torch.cat((self.run_score(home), self.run_score(away)), dim=1)
        return self.score(difference).squeeze(-1), runs


def contexts(matches):
    league = np.column_stack([matches["league"].eq(name) for name in LEAGUES])
    phase = matches["phase"].eq(2).to_numpy()[:, None]
    return torch.tensor(np.column_stack((league, phase)), dtype=torch.float32)


def baseline_offsets(prior, test):
    features = lambda frame: np.column_stack([
        frame[f"home_{col}"] - frame[f"away_{col}"] for col in TEAM_FEATURE_COLS
    ])
    offsets = np.empty(len(prior), dtype=np.float32)
    for league, group in prior.groupby("league", sort=False):
        group = group.sort_values("game_id")
        glm = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                            LogisticRegression(max_iter=1000))
        glm.fit(features(group), group["result"])
        offsets[group.index.to_numpy()] = glm.decision_function(features(group))
        if league == TARGET:
            test_offset = glm.decision_function(features(test))
    return offsets, test_offset


def schedule(data, year, pooled):
    """Cut training at the calendar-year boundary and score the same target games."""
    matches = data["matches"]
    held_out = matches["league"].eq(TARGET) & matches["year"].eq(year)
    prior = matches["year"].lt(year)
    if not pooled:
        prior &= matches["league"].eq(TARGET)
    subset = dict(data, matches=matches.loc[prior | held_out])
    return prepare_inputs(subset, test_year=year, start_year=START_YEAR)


def fit_variant(inputs, runs, variant, checkpoints):
    prior = pd.concat([inputs["train_matches"], inputs["val_matches"]], ignore_index=True)
    test = inputs["test_matches"]
    offsets, test_offset = baseline_offsets(prior, test)
    regulation = np.log1p(runs.reindex(prior["game_id"]).to_numpy(dtype=np.float32))
    finite = np.isfinite(regulation)
    for row_ids in prior.groupby("league").indices.values():
        observed = regulation[row_ids][finite[row_ids]]
        if observed.size:
            scale = max(float(observed.std()), 1e-6)
            regulation[row_ids] = (regulation[row_ids] - observed.mean()) / scale
    regulation = np.where(finite, regulation, 0)
    weights = np.where(prior["league"].eq(TARGET), 1.0, 0.5)
    features_and_label = [
        torch.cat((a, b)) for a, b in zip(inputs["train"].tensors, inputs["val"].tensors)
    ]
    dataset = TensorDataset(
        *features_and_label, contexts(prior), torch.tensor(offsets),
        torch.tensor(regulation, dtype=torch.float32), torch.tensor(finite),
        torch.tensor(weights, dtype=torch.float32),
    )
    test_loader = DataLoader(
        TensorDataset(*inputs["test"].tensors[:-1], contexts(test)), batch_size=128
    )
    corrections = {epoch: [] for epoch in checkpoints}
    for seed in SEEDS:
        set_seed(seed)
        model = SeasonSiamese(inputs["input_dim"], inputs["team_input_dim"],
                               variant == VARIANTS[2]).to(DEVICE)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
        batches = DataLoader(dataset, batch_size=64, shuffle=True)
        for epoch in range(1, max(checkpoints) + 1):
            model.train()
            for batch in batches:
                *features, target, info, base, run_targets, mask, weight = [
                    t.to(DEVICE) for t in batch
                ]
                residual, predicted_runs = model(*features, info)
                win_loss = nn.functional.binary_cross_entropy_with_logits(
                    base + residual, target, reduction="none"
                )
                run_loss = nn.functional.smooth_l1_loss(predicted_runs, run_targets, reduction="none")
                run_weight = weight[:, None] * mask
                loss = (
                    ((win_loss + 0.05 * residual.square()) * weight).sum() / weight.sum()
                    + 0.5 * (run_loss * run_weight).sum() / run_weight.sum().clamp(min=1)
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            if epoch in corrections:
                model.eval()
                with torch.no_grad():
                    parts = [
                        model(*(t.to(DEVICE) for t in batch))[0].cpu().numpy()
                        for batch in test_loader
                    ]
                corrections[epoch].append(np.concatenate(parts))

    candidates = {
        (epoch, weight): sigmoid(test_offset + weight * np.asarray(members)).mean(axis=0)
        for epoch, members in corrections.items() for weight in RESIDUAL_WEIGHTS
    }
    return test, sigmoid(test_offset), candidates


def collect_runs(source):
    scores = pd.DataFrame({
        side: source[f"runs_{side}_first_period"] + source[f"runs_{side}_second_period"]
        for side in ("home", "away")
    })
    scores.index = source["game_id"].astype(str)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ml-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "ml")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--features-cache", type=Path, help="Reuse a locally built feature bundle.")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.features_cache:
        with args.features_cache.open("rb") as stream:
            data, source = pickle.load(stream)
    else:
        ctx = prepare_data(ml_dir=args.ml_dir)
        data = build_datasets(ctx=ctx, start_year=START_YEAR, **FIT_WINDOWS)
        source = ctx["matches_df"]
    runs = collect_runs(source)
    matches = data["matches"]
    pitchers = data["pitchers_model"][["game_id", "team"]].drop_duplicates()
    eligible = pitchers.groupby("game_id")["team"].nunique().loc[lambda n: n.eq(2)].index
    missing_pitchers = matches.loc[~matches["game_id"].isin(eligible), ["game_id", "league", "year"]]
    if missing_pitchers["league"].eq(TARGET).any():
        raise ValueError("A target match is missing a pitcher; inspect the saved lineup before evaluation.")
    if not missing_pitchers.empty:
        print("Auxiliary matches skipped because a starting pitcher is missing", flush=True)
        print(missing_pitchers.to_string(index=False), flush=True)
        data = dict(data, matches=matches.loc[matches["game_id"].isin(eligible)])

    print("Match coverage before training", flush=True)
    print(data["matches"].groupby(["league", "year"]).size().unstack(fill_value=0).to_string(), flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    validation = {}
    grid = []
    for year in VALIDATION_YEARS:
        men = schedule(data, year, pooled=False)
        pooled = schedule(data, year, pooled=True)
        for variant in VARIANTS:
            print(f"Validating {variant} on {year}", flush=True)
            validation[year, variant] = fit_variant(
                men if variant == VARIANTS[0] else pooled, runs, variant, CHECKPOINTS,
            )
    settings = {}
    for variant in VARIANTS:
        for epoch in CHECKPOINTS:
            for weight in RESIDUAL_WEIGHTS:
                actual = np.concatenate([validation[y, variant][0]["result"] for y in VALIDATION_YEARS])
                probs = np.concatenate([validation[y, variant][2][epoch, weight] for y in VALIDATION_YEARS])
                loss, brier = metrics(actual, probs)
                grid.append(dict(model=variant, epoch=epoch, weight=weight, log_loss=loss, brier=brier))
        best = min((row for row in grid if row["model"] == variant), key=lambda row: row["log_loss"])
        settings[variant] = (best["epoch"], best["weight"])
    pd.DataFrame(grid).to_csv(args.output_dir / "validation_grid.csv", index=False)
    validation_summary = []
    actual = np.concatenate([validation[y, VARIANTS[0]][0]["result"] for y in VALIDATION_YEARS])
    glm = np.concatenate([validation[y, VARIANTS[0]][1] for y in VALIDATION_YEARS])
    loss, brier = metrics(actual, glm)
    validation_summary.append(dict(model="Target GLM", log_loss=loss, brier=brier))
    for variant, (epoch, weight) in settings.items():
        validation_summary.append(next(
            row for row in grid if row["model"] == variant and row["epoch"] == epoch
            and row["weight"] == weight
        ))
    validation_report = pd.DataFrame(validation_summary)
    validation_report.to_csv(args.output_dir / "validation_selected.csv", index=False)
    print(validation_report.to_string(index=False), flush=True)

    men = schedule(data, REPORT_YEAR, pooled=False)
    pooled = schedule(data, REPORT_YEAR, pooled=True)
    pred_columns = ["game_id", "date", "home", "away", "result", "phase", "league", "season"]
    predictions = men["test_matches"][pred_columns].copy()
    for variant in VARIANTS:
        epoch, weight = settings[variant]
        print(f"Evaluating {variant} on {REPORT_YEAR}", flush=True)
        matches, baseline, candidates = fit_variant(
            men if variant == VARIANTS[0] else pooled, runs, variant, (epoch,),
        )
        ids = pd.Index(matches["game_id"])
        if not ids.is_unique or set(ids) != set(predictions["game_id"]):
            raise ValueError("The test fixtures differ between model variants.")
        order = ids.get_indexer(predictions["game_id"])
        if "Target GLM" in predictions and not np.allclose(predictions["Target GLM"], baseline[order]):
            raise ValueError("The target GLM changed between model variants.")
        predictions["Target GLM"] = baseline[order]
        predictions[variant] = candidates[epoch, weight][order]
    predictions.to_csv(args.output_dir / "predictions_2026.csv", index=False)
    report = []
    for phase in ("all", 1, 2):
        subset = predictions if phase == "all" else predictions[predictions["phase"].eq(phase)]
        for model in ("Target GLM", *VARIANTS):
            loss, brier = metrics(subset["result"], subset[model])
            report.append(dict(phase=phase, model=model, matches=len(subset), log_loss=loss, brier=brier))
    result = pd.DataFrame(report)
    result.to_csv(args.output_dir / "comparison_2026.csv", index=False)
    print(result.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
