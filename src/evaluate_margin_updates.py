"""Compare 4x4 Siamese forecasts with opponent-adjusted regulation-score updates."""

import argparse
from collections import defaultdict
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import Ridge
import torch

from data_construction import BASE_PATH
from evaluate_adaptive import GRID, adaptive_probabilities, chronological_controls
from evaluate_binary_refinements import scores_by_game, with_scores
from evaluate_expanded import REPORT_YEAR, VALIDATION_YEARS, bootstrap_delta, make_features, score
from evaluate_spatial import CONTROL, baseline_archive_and_ridge, fit_correction, log_odds, tensor_inputs
from expanded_features import build_archival_team_frame, local_day


WIN_CONTROL = "Win-residual update"
RATES = (0.025, 0.075, 0.15)
HALF_LIVES = (30, 90)
TEMPERATURE = (0.9, 1.1)


def margin_updates(matches, offset, expected_margin, rate, half_life, use_win_residual):
    """Update after all games on a Finnish match day and reset each season."""
    rows = matches[["date", "home", "away", "result", "margin"]].assign(
        day=local_day(matches["date"]), offset=offset, expected_margin=expected_margin,
    ).reset_index(drop=True)
    strengths = defaultdict(float)
    forecasts = np.empty(len(rows))
    previous = None
    for day, group in rows.groupby("day", sort=True):
        if previous is not None:
            decay = 0.5 ** ((day - previous).days / half_life)
            for team in strengths:
                strengths[team] *= decay
        changes = defaultdict(float)
        for match in group.itertuples():
            tilt = strengths[match.home] - strengths[match.away]
            probability = expit(match.offset + tilt)
            forecasts[match.Index] = probability
            win_residual = match.result - probability
            if np.isfinite(match.margin):
                # The residual rating is in win-logit units. Discount the expected
                # score surprise when the same team's rating has already risen.
                surprise = np.clip(match.margin - match.expected_margin - 0.5 * tilt, -1, 1)
                if use_win_residual:
                    surprise = 0.5 * (surprise + win_residual)
            else:
                surprise = win_residual
            changes[match.home] += rate * surprise
            changes[match.away] -= rate * surprise
        for team, change in changes.items():
            strengths[team] += change
        previous = day
    return forecasts


def candidates(frame, offsets, year):
    prior = frame["year"].lt(year)
    heldout = frame["year"].eq(year)
    past = frame.loc[prior & frame["margin"].notna()]
    margin_model = Ridge(alpha=20).fit(offsets[past.index, None], past["margin"])
    matches = frame.loc[heldout].copy()
    offset = offsets[heldout]
    exp_margin = margin_model.predict(offset[:, None])
    forecasts = {GRID: expit(offset)}
    for temperature in TEMPERATURE:
        forecasts[f"Calibration temperature={temperature:g}"] = expit(offset / temperature)
    # Previously validated competitor, kept as a control.
    forecasts[WIN_CONTROL] = adaptive_probabilities(
        matches[["date", "home", "away", "result"]], offset, rate=0.025, half_life=90,
    )
    for rate in RATES:
        for half_life in HALF_LIVES:
            for label, mixed in (("Margin residual", False), ("Margin + win residual", True)):
                forecasts[f"{label} rate={rate:g} half_life={half_life}"] = margin_updates(
                    matches, offset, exp_margin, rate, half_life, mixed,
                )
    return matches, forecasts


def cached_controls(frame, data_dir, grid_file):
    with grid_file.open("rb") as stream:
        ids, spatial, exposure = pickle.load(stream)
    order = pd.Index(ids.astype(int)).get_indexer(frame["game_id"].astype(int))
    if (order < 0).any():
        raise ValueError("The cached spatial profiles do not cover every benchmark fixture.")
    archive = build_archival_team_frame(data_dir)
    baseline = baseline_archive_and_ridge(frame, archive)[CONTROL]
    logits = baseline.copy()
    years = local_day(frame["date"]).dt.year.to_numpy()
    spatial, exposure = spatial[order], exposure[order]
    for year in (*VALIDATION_YEARS, REPORT_YEAR):
        prior, test = years < year, years == year
        x, y = tensor_inputs(spatial, exposure, prior, test)
        logits[test] = log_odds(fit_correction(
            x, y, frame.loc[prior, "result"].to_numpy(), baseline[prior], baseline[test], False,
        )[16, 0.25])
        print(f"Built cached-input 4x4 forecasts for {year}.", flush=True)
    return logits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(BASE_PATH))
    parser.add_argument("--feature-file", type=Path)
    parser.add_argument("--grid-file", type=Path, help="Reuse combined-season 4x4 profiles.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    frame = make_features(args)
    frame["grid_offset"] = (cached_controls(frame, args.data_dir, args.grid_file)
                            if args.grid_file else chronological_controls(frame, args.data_dir)[GRID])
    n_matches = len(frame)
    frame = with_scores(frame, scores_by_game(args.data_dir / "all_home_runner_at_3.csv"))
    if len(frame) != n_matches:
        raise ValueError("The score archive does not cover all benchmark fixtures.")
    offsets = frame.pop("grid_offset").to_numpy()
    frame["year"] = local_day(frame["date"]).dt.year
    frame["margin"] = np.arcsinh((frame["home_runs"] - frame["away_runs"]) / 6)

    validation = [candidates(frame, offsets, year) for year in VALIDATION_YEARS]
    actual = np.concatenate([matches["result"] for matches, _ in validation])
    rows = []
    for model in validation[0][1]:
        pooled = np.concatenate([probs[model] for _, probs in validation])
        row = dict(model=model, **score(actual, pooled))
        for year, (matches, probs) in zip(VALIDATION_YEARS, validation):
            row[f"log_loss_{year}"] = score(matches["result"], probs[model])["log_loss"]
        rows.append(row)
    ranking = pd.DataFrame(rows).sort_values(["log_loss", "model"])
    ranking.to_csv(args.output_dir / "validation.csv", index=False)
    strongest_candidate = ranking.loc[~ranking["model"].isin((GRID, WIN_CONTROL)), "model"].iloc[0]
    selected = ranking.iloc[0]["model"]
    print(ranking.head(8).to_string(index=False), flush=True)
    print(f"Validation choice {selected}.", flush=True)

    matches, forecasts = candidates(frame, offsets, REPORT_YEAR)
    report = matches[["game_id", "date", "home", "away", "result"]].copy()
    names = list(dict.fromkeys([GRID, WIN_CONTROL, strongest_candidate, selected]))
    rows = []
    for name in names:
        report[name] = forecasts[name]
        stats = score(report["result"], forecasts[name])
        lo, hi = bootstrap_delta(report, forecasts[GRID], forecasts[name])
        rows.append(dict(model=name, matches=len(report), **stats,
                         delta_lo_95=lo, delta_hi_95=hi))
    report.to_csv(args.output_dir / "predictions_2026.csv", index=False)
    summary = pd.DataFrame(rows)
    summary.to_csv(args.output_dir / "comparison_2026.csv", index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
