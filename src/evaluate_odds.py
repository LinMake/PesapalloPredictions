"""Backtest the 2026 final-winner model against synthetic two-way prices."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import brier_score_loss, log_loss

from data_construction import BASE_PATH, build_datasets, prepare_data
from model_fit import evaluate, fit_model, prepare_inputs
from sklearn.linear_model import LogisticRegression
from torch.utils.data import TensorDataset


START_YEAR = 2021
YEAR = 2026
SEEDS = (42, 43, 44)
# Keep the prior batter, pitcher, PWT and player windows as the starting point.
HISTORY = dict(
    batter_history_n=15,
    pitcher_history_n=10,
    team_position_history_n=8,
    team_runner_history_n=10,
    team_pwt_history_n=60,
    player_sample_size=20,
)
TEAM_IDS = {
    "Vimpeli": 1050, "Sotkamo": 1056, "Kouvola": 1059, "Tampere": 5028,
    "Hyvinkaa": 1054, "Kitee": 1529, "Joensuu": 1057, "Raahe": 1052,
    "Kempele": 2946, "Imatra": 1223, "Koskenkorva": 1049, "Alajarvi": 2173,
}
JOIN_KEYS = ["match_day", "home", "away"]


def load_odds(path):
    raw_odds = pd.read_csv(path)
    odds = raw_odds.drop_duplicates().copy()
    print(f"Exact duplicate odds rows removed: {len(raw_odds) - len(odds)}.")
    odds["match_day"] = pd.to_datetime(odds["date"], format="%Y-%m-%d").dt.normalize()
    odds = odds.loc[odds["match_day"].dt.year == YEAR].copy()
    odds["home"] = odds["home_team"].str.strip().map(TEAM_IDS)
    odds["away"] = odds["away_team"].str.strip().map(TEAM_IDS)
    unmapped = odds[["home", "away"]].isna().any(axis=1)
    prices = odds[["odds_1", "odds_x", "odds_2"]].apply(pd.to_numeric, errors="coerce")
    valid_prices = (np.isfinite(prices) & prices.gt(1)).all(axis=1)
    print(f"Odds rows: {len(odds)}. Unmapped teams: {unmapped.sum()}. "
          f"Invalid prices among mapped teams: {(~valid_prices & ~unmapped).sum()}.")
    odds = odds.loc[~unmapped & valid_prices].drop(columns="date").copy()
    odds = odds.astype({"home": int, "away": int})
    implied = 1 / prices.loc[odds.index]
    odds["payout"] = 1 / implied.sum(axis=1)
    odds["market_prob_home"] = implied["odds_1"] / (implied["odds_1"] + implied["odds_2"])
    odds["market_prob_away"] = 1 - odds["market_prob_home"]

    for side in ("home", "away"):
        odds[f"odds_{side}"] = odds["payout"] / odds[f"market_prob_{side}"]
        odds[f"odds_{side}_99"] = 0.99 / odds[f"market_prob_{side}"]
    return odds


def evaluate_scenario(matches, suffix):
    selections = []
    for side, outcome in (("home", 1), ("away", 0)):
        price_col = f"odds_{side}{suffix}"
        ev_col = f"ev_{side}{suffix}"
        matches[ev_col] = matches[f"model_prob_{side}"] * matches[price_col] - 1
        matches[f"value_{side}{suffix}"] = (matches[price_col] > 1) & (matches[ev_col] > 0)
        bets = matches.loc[matches[f"value_{side}{suffix}"], [
            "game_id", "date", "home_team", "away_team", "result", price_col, ev_col,
        ]].rename(columns={price_col: "odds", ev_col: "expected_return"})
        bets["side"] = side
        bets["won"] = bets["result"].eq(outcome)
        bets["profit"] = np.where(bets["won"], bets["odds"] - 1, -1.0)
        selections.append(bets)

    bets = pd.concat(selections, ignore_index=True).sort_values(["date", "game_id", "side"])
    bets["cumulative_profit"] = bets["profit"].cumsum()
    summary = {
        "scenario": "99%" if suffix else "original payout",
        "bets": len(bets),
        "wins": int(bets["won"].sum()),
        "win_rate": bets["won"].mean(),
        "mean_odds": bets["odds"].mean(),
        "mean_ev": bets["expected_return"].mean(),
        "stake": len(bets),
        "profit": bets["profit"].sum(),
        "roi": bets["profit"].mean(),
    }
    return bets, summary


def ensemble(inputs, name):
    runs = [fit_model(inputs, seed=seed, evaluate_test=False) for seed in SEEDS]
    val_prob = np.mean([run["val"]["predictions"] for run in runs], axis=0, dtype=np.float64)
    val_loss = log_loss(inputs["val_matches"]["result"], val_prob, labels=[0, 1])
    print(f"{name}: validation log loss {val_loss:.5f}")
    return val_loss, runs


def without_spatial(inputs):
    reduced = dict(inputs)
    for split in ("train", "val", "test"):
        tensors = inputs[split].tensors
        reduced[split] = TensorDataset(*(torch.zeros_like(t) for t in tensors[:4]), *tensors[4:])
    return reduced


def glm_matrices(inputs):
    matrices = []
    for split in ("train", "val", "test"):
        rows = inputs[f"{split}_matches"]
        columns = ["pwt", "runner_at_3", "000", "001", "010", "100", "101", "011", "110", "111"]
        matrices.append(np.column_stack([rows[f"home_{col}"] - rows[f"away_{col}"] for col in columns]))
    train, val, test = matrices
    median = np.nanmedian(train, axis=0)
    train, val, test = [np.where(np.isnan(x), median, x) for x in matrices]
    scale = train.std(axis=0)
    scale[scale == 0] = 1
    return [(x - train.mean(axis=0)) / scale for x in (train, val, test)]


def compare_models(ctx):
    windows = [
        HISTORY,
        dict(HISTORY, team_position_history_n=4),
        dict(HISTORY, team_position_history_n=15),
        dict(HISTORY, team_runner_history_n=30),
        dict(HISTORY, team_runner_history_n=50),
    ]
    candidates = []
    best = None
    for history in windows:
        name = f"Spatial NN ({history['team_position_history_n']} position, {history['team_runner_history_n']} runner)"
        data = build_datasets(ctx=ctx, progress=False, start_year=START_YEAR, **history)
        inputs = prepare_inputs(data, test_year=YEAR, start_year=START_YEAR)
        loss, runs = ensemble(inputs, name)
        candidates.append({"model": name, "val_loss": loss})
        if best is None or loss < best[0]:
            best = (loss, name, inputs, runs)

    spatial_loss, spatial_name, inputs, runs = best
    no_spatial = without_spatial(inputs)
    ablation_loss, ablation_runs = ensemble(no_spatial, "Non-spatial NN")
    train, val, test = glm_matrices(inputs)
    glm = LogisticRegression(max_iter=1000).fit(train, inputs["train_matches"]["result"])
    glm_loss = log_loss(inputs["val_matches"]["result"], glm.predict_proba(val)[:, 1])
    print(f"Team GLM: validation log loss {glm_loss:.5f}")
    selected = min([(spatial_loss, spatial_name), (ablation_loss, "Non-spatial NN"),
                    (glm_loss, "Team GLM")])[1]

    matches = inputs["test_matches"][["game_id", "date", "home", "away", "result"]].copy()
    print("Train/validation/test:", inputs["n_train"], inputs["n_val"], inputs["n_test"])
    comparison = []
    for name, loss, members, dataset in (
        (spatial_name, spatial_loss, runs, inputs["test"]),
        ("Non-spatial NN", ablation_loss, ablation_runs, no_spatial["test"]),
        ("Team GLM", glm_loss, None, None),
    ):
        if members is None:
            prob = glm.predict_proba(test)[:, 1]
        else:
            holdouts = [evaluate(run["model"], dataset) for run in members]
            for holdout in holdouts:
                np.testing.assert_array_equal(holdout["actual"], matches["result"].to_numpy())
            prob = np.mean([row["predictions"] for row in holdouts], axis=0, dtype=np.float64)
        if name == selected:
            matches["model_prob_home"] = prob
        comparison.append({
            "model": name,
            "val_loss": loss,
            "test_loss": log_loss(matches["result"], prob, labels=[0, 1]),
            "test_brier": brier_score_loss(matches["result"], prob),
            "selected": name == selected,
        })
    print(pd.DataFrame(comparison).to_string(index=False))
    return matches, pd.DataFrame(comparison), pd.DataFrame(candidates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(BASE_PATH))
    parser.add_argument("--odds-file", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    odds_file = args.odds_file or (
        args.data_dir.parent / "historic_odds" / f"pesapallo_matches_{YEAR}.csv"
    )
    output = args.output_dir or args.data_dir / "nn_data"
    odds = load_odds(odds_file)
    # The model uses small batches and matrices, so avoid CPU thread overhead.
    torch.set_num_threads(2)
    matches, comparison, sweep = compare_models(prepare_data(args.data_dir))
    matches["model_prob_away"] = 1 - matches["model_prob_home"]
    matches["match_day"] = matches["date"].dt.tz_convert("Europe/Helsinki").dt.tz_localize(None).dt.normalize()

    joined = matches.merge(odds, on=JOIN_KEYS, how="outer", indicator=True, validate="one_to_one")
    print("Odds join:", joined["_merge"].value_counts().to_dict())
    matched = joined.loc[joined["_merge"].eq("both")].drop(columns="_merge").copy()
    if matched.empty:
        raise ValueError("No 2026 model matches joined to valid odds.")

    for label, rows, col in [
        ("All model matches", matches, "model_prob_home"),
        ("Matched model", matched, "model_prob_home"),
        ("Matched market", matched, "market_prob_home"),
    ]:
        loss = log_loss(rows["result"], rows[col], labels=[0, 1])
        brier = brier_score_loss(rows["result"], rows[col])
        print(f"{label}: n={len(rows)}, log loss={loss:.4f}, Brier={brier:.4f}")

    original, original_summary = evaluate_scenario(matched, "")
    payout_99, payout_99_summary = evaluate_scenario(matched, "_99")
    summary = pd.DataFrame([original_summary, payout_99_summary])
    output.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(output / f"model_comparison_{YEAR}.csv", index=False)
    sweep.to_csv(output / f"model_window_sweep_{YEAR}.csv", index=False)
    matches.to_csv(output / f"model_predictions_{YEAR}.csv", index=False)
    matched.to_csv(output / f"odds_predictions_{YEAR}.csv", index=False)
    joined.loc[joined["_merge"].ne("both")].to_csv(output / f"odds_unmatched_{YEAR}.csv", index=False)
    original.to_csv(output / f"value_bets_original_{YEAR}.csv", index=False)
    payout_99.to_csv(output / f"value_bets_99_{YEAR}.csv", index=False)
    summary.to_csv(output / f"betting_summary_{YEAR}.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
