"""Test rest, travel, and auxiliary-league pretraining on men's Superpesis."""

import argparse
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from data_construction import BASE_PATH, normalize_id
from evaluate_expanded import REPORT_YEAR, VALIDATION_YEARS, make_features, score
from evaluate_spatial import (
    CONTROL, SpatialMatchup, baseline_archive_and_ridge, tensor_inputs,
)
from expanded_features import build_archival_team_frame, local_day
from ml_season_data import load_ml_season_data
from model_fit import set_seed
from spatial_profiles import HIT_STATS, profile_layout

TARGET = "Miesten Superpesis"
SCHEDULE_MODELS = ("rest", "travel", "rest + travel")
EPOCHS = (6, 16)
WEIGHTS = (0.25, 0.5)
SEEDS = (42, 43)
PRETRAIN_EPOCHS = 8


def schedule_matrix(frame, kind):
    columns = []
    if "rest" in kind:
        for side in ("home", "away"):
            columns.append(np.log1p(frame[f"{side}_rest_days"].clip(upper=14)))
    if "travel" in kind:
        columns.append(np.log1p(frame["away_travel_km"] / 50))
    return np.column_stack(columns)


def fit_schedule(train, test, training_offset, test_offset, kind):
    """Fit a ridge-regularized schedule correction to out-of-year anchor logits."""
    prior, heldout = schedule_matrix(train, kind), schedule_matrix(test, kind)
    medians = np.nanmedian(prior, axis=0)
    prior = np.where(np.isfinite(prior), prior, medians)
    heldout = np.where(np.isfinite(heldout), heldout, medians)
    center, scale = prior.mean(axis=0), prior.std(axis=0).clip(min=1e-6)
    prior, heldout = (prior - center) / scale, (heldout - center) / scale
    y = train["result"].to_numpy(dtype=float)

    def objective(coefs):
        logit = training_offset + prior @ coefs
        loss = np.sum(np.logaddexp(0, logit) - y * logit) + 10 * np.dot(coefs, coefs)
        gradient = prior.T @ (expit(logit) - y) + 20 * coefs
        return loss, gradient

    result = minimize(objective, np.zeros(prior.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(f"Schedule correction fit failed for {kind}: {result.message}")
    return training_offset + prior @ result.x, test_offset + heldout @ result.x


def train_network(train, auxiliary, test, train_y, auxiliary_y, offsets, auxiliary_offsets, heldout, transfer):
    """Control and transfer share the same target training data, encoder and offset."""
    predictions = {(epoch, weight): [] for epoch in EPOCHS for weight in WEIGHTS}

    def batches(inputs, outcomes, base):
        return DataLoader(TensorDataset(
            *inputs, torch.tensor(outcomes, dtype=torch.float32),
            torch.tensor(base, dtype=torch.float32),
        ), batch_size=64, shuffle=True)

    def step(model, optimizer, data):
        model.train()
        for spatial, exposure, raw, target, offset in data:
            residual = model(spatial, exposure, raw)
            loss = nn.functional.binary_cross_entropy_with_logits(
                offset + residual, target,
            ) + 0.1 * residual.square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    for seed in SEEDS:
        set_seed(seed)
        model = SpatialMatchup(train[0].shape[-2] * train[0].shape[-1])
        if transfer:
            pretraining = batches(auxiliary, auxiliary_y, auxiliary_offsets)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.04)
            for _ in range(PRETRAIN_EPOCHS):
                step(model, optimizer, pretraining)
        set_seed(seed)
        finetuning = batches(train, train_y, offsets)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.04)
        for epoch in range(1, max(EPOCHS) + 1):
            step(model, optimizer, finetuning)
            if epoch in EPOCHS:
                model.eval()
                with torch.no_grad():
                    correction = model(*test).numpy()
                for weight in WEIGHTS:
                    predictions[epoch, weight].append(expit(heldout + weight * correction))
    return {key: np.mean(members, axis=0) for key, members in predictions.items()}


def build_transfer_grid(ml_dir):
    """Build matching 4x4 profiles for the target and auxiliary leagues."""
    _, roster, matches, hits, _ = load_ml_season_data(ml_dir, extra_hit_stats=("score", "out"))
    days = matches[["game_id", "date"]].copy()
    days["day"] = local_day(days.pop("date"))
    roster = roster[["game_id", "team_role", "player_id", "att_pos", "def_pos"]].copy()
    roster["player_id"] = normalize_id(roster["player_id"])
    roster = roster.merge(days, on="game_id", validate="many_to_one").reset_index(drop=True)
    hits["player_id"] = normalize_id(hits.pop("batter_id"))
    ordered = matches.loc[matches["year"].between(2021, REPORT_YEAR), "game_id"].to_numpy()
    spatial, exposure = profile_layout(hits, roster, ordered, "grid", hit_stats=HIT_STATS)
    return ordered, spatial, exposure


def model_layout(grid, modern, heldout_year, *, scale_from_target=False):
    ordered, spatial, exposure = grid
    index = pd.Index(ordered.astype(int)).get_indexer(modern["game_id"].astype(int))
    if (index < 0).any():
        raise ValueError("A modern match is missing its 4x4 spatial profile.")
    train_mask = modern["year"].lt(heldout_year).to_numpy()
    test_mask = ~train_mask
    if scale_from_target:
        scale_mask = train_mask & modern["league"].eq(TARGET).to_numpy()
        if not scale_mask.any():
            raise ValueError("No men's Superpesis matches are available to fit the scaler.")
        _, tensors = tensor_inputs(spatial[index], exposure[index], scale_mask, np.ones_like(train_mask))
        return (
            tuple(t[train_mask] for t in tensors),
            tuple(t[test_mask] for t in tensors),
        )
    return tensor_inputs(spatial[index], exposure[index], train_mask, test_mask)


def chronological_fold(year, target, archive_base, all_matches, grid,
                       *, auxiliary_league=None, include_schedule=True):
    prior_mask = target["year"].lt(year)
    test_mask = target["year"].eq(year)
    prior, test = target.loc[prior_mask].copy(), target.loc[test_mask].copy()
    train_offset, heldout = archive_base[prior_mask], archive_base[test_mask]
    output = {CONTROL: expit(heldout)}
    offsets = {}
    for kind in SCHEDULE_MODELS if include_schedule else ():
        offsets[kind] = fit_schedule(prior, test, train_offset, heldout, kind)
        output[f"Archive + {kind}"] = expit(offsets[kind][1])
    if grid is None:
        return test, output

    auxiliary_mask = all_matches["year"].between(2021, year - 1)
    if auxiliary_league is None:
        auxiliary_mask &= all_matches["league"].ne(TARGET)
    else:
        auxiliary_mask &= all_matches["league"].eq(auxiliary_league)
    auxiliary = all_matches.loc[auxiliary_mask].copy()
    if auxiliary.empty:
        raise ValueError(f"No eligible auxiliary matches before {year}.")
    print(f"{year} fold: {len(prior)} target training, {len(auxiliary)} auxiliary, "
          f"{len(test)} held out", flush=True)
    modern = pd.concat([prior, auxiliary, test], ignore_index=True, sort=False)
    train, held_tensors = model_layout(
        grid, modern, year, scale_from_target=auxiliary_league is not None,
    )
    n_target = len(prior)
    train_t = tuple(t[:n_target] for t in train)
    aux_t = tuple(t[n_target:] for t in train)
    means = auxiliary.groupby("league")["result"].transform("mean").clip(0.01, 0.99)
    auxiliary_offsets = np.log(means / (1 - means)).to_numpy()
    for transfer in (False, True):
        for kind in ("", "rest + travel") if include_schedule else ("",):
            off, end = offsets[kind] if kind else (train_offset, heldout)
            result = train_network(
                train_t, aux_t, held_tensors, prior["result"].to_numpy(),
                auxiliary["result"].to_numpy(), off, auxiliary_offsets, end, transfer,
            )
            label = "4x4 pretrain + fine-tune" if transfer else "4x4 men-only"
            if kind:
                label += " + schedule"
            output.update({f"{label} e={e} w={w:g}": p for (e, w), p in result.items()})
    return test, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(BASE_PATH))
    parser.add_argument("--feature-file", type=Path)
    parser.add_argument("--match-file", type=Path, required=True, help="Combined match metadata and schedule features.")
    parser.add_argument("--grid-file", type=Path, help="Reuse a locally cached 4x4 profile file.")
    parser.add_argument("--ml-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "ml")
    schedule_mode = parser.add_mutually_exclusive_group()
    schedule_mode.add_argument("--schedule-only", action="store_true")
    schedule_mode.add_argument("--no-schedule", action="store_true")
    parser.add_argument("--auxiliary-league", help="Use one league for pretraining instead of all auxiliary leagues.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    all_matches = pd.read_csv(args.match_file, dtype={"game_id": str})
    target = make_features(args)
    metadata = all_matches[["game_id", "home_rest_days", "away_rest_days", "away_travel_km", "year", "league"]]
    target = target.merge(metadata, on="game_id", how="left", validate="one_to_one")
    if not target["league"].eq(TARGET).all():
        raise ValueError("Some benchmark fixtures are missing men's Superpesis league metadata.")
    if target["year"].isna().any():
        raise ValueError("Some benchmark fixtures are absent from the combined match metadata.")
    if not target["year"].eq(local_day(target["date"]).dt.year).all():
        raise ValueError("Benchmark and combined season dates disagree.")
    archive = build_archival_team_frame(args.data_dir)
    anchor = baseline_archive_and_ridge(target, archive)[CONTROL]
    if args.schedule_only:
        grid = None
    elif args.grid_file is not None:
        with args.grid_file.open("rb") as stream:
            grid = pickle.load(stream)
    else:
        grid = build_transfer_grid(args.ml_dir)

    fold_settings = dict(auxiliary_league=args.auxiliary_league, include_schedule=not args.no_schedule)
    validation = {}
    for year in VALIDATION_YEARS:
        print(f"Validating on {year}", flush=True)
        validation[year] = chronological_fold(year, target, anchor, all_matches, grid, **fold_settings)
    actual = np.concatenate([test["result"].to_numpy() for test, _ in validation.values()])
    rows = []
    for model in validation[VALIDATION_YEARS[0]][1]:
        probs = np.concatenate([forecasts[model] for _, forecasts in validation.values()])
        row = dict(model=model, **score(actual, probs))
        for year, (test, forecasts) in validation.items():
            row[f"log_loss_{year}"] = score(test["result"], forecasts[model])["log_loss"]
        rows.append(row)
    ranks = pd.DataFrame(rows).sort_values(["log_loss", "model"])
    ranks.to_csv(args.output_dir / "validation.csv", index=False)
    selected_models = [CONTROL]
    if not args.no_schedule:
        selected_models.extend(f"Archive + {kind}" for kind in SCHEDULE_MODELS)
    if grid is not None:
        families = ["4x4 men-only", "4x4 pretrain + fine-tune"]
        if not args.no_schedule:
            families.extend(["4x4 men-only + schedule", "4x4 pretrain + fine-tune + schedule"])
        for label in families:
            candidates = ranks[ranks["model"].str.startswith(label + " e=")]
            selected_models.append(candidates.iloc[0]["model"])
    selected = ranks[ranks["model"].isin(selected_models)]
    selected.to_csv(args.output_dir / "validation_selected.csv", index=False)
    print(selected.to_string(index=False), flush=True)
    print(f"Scoring {REPORT_YEAR}", flush=True)
    test, forecasts = chronological_fold(REPORT_YEAR, target, anchor, all_matches, grid, **fold_settings)
    report = test[["game_id", "date", "result", "home_rest_days", "away_rest_days", "away_travel_km"]].copy()
    rows = []
    for name in selected_models:
        report[name] = forecasts[name]
        rows.append(dict(model=name, matches=len(test), **score(test["result"], forecasts[name])))
    summary = pd.DataFrame(rows)
    summary.to_csv(args.output_dir / "comparison_2026.csv", index=False)
    report.to_csv(args.output_dir / "predictions_2026.csv", index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
