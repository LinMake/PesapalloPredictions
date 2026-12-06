"""Backtest the 2026 final-winner model against synthetic two-way prices."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import brier_score_loss, log_loss

from data_construction import BASE_PATH, build_datasets, prepare_data
from model_fit import fit_model, prepare_inputs


YEAR = 2026
SEEDS = (42, 43, 44)
# Lowest mean validation log loss in the saved history-window sweep.
HISTORY = dict(
    batter_history_n=15,
    pitcher_history_n=10,
    team_position_history_n=60,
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
    data = build_datasets(ctx=prepare_data(args.data_dir), progress=False, **HISTORY)
    inputs = prepare_inputs(data, test_year=YEAR)
    matches = inputs["test_matches"].copy()
    print("Train/validation/test:", inputs["n_train"], inputs["n_val"], inputs["n_test"])
    predictions = []
    for seed in SEEDS:
        run = fit_model(inputs, seed=seed)
        test = run["test"]
        np.testing.assert_array_equal(test["actual"], matches["result"].to_numpy())
        predictions.append(test["predictions"])
        print(f"Seed {seed}: best epoch {run['best_epoch']}, validation loss {run['val']['loss']:.4f}")
    matches["model_prob_home"] = np.mean(predictions, axis=0, dtype=np.float64)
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
    matches.to_csv(output / f"model_predictions_{YEAR}.csv", index=False)
    matched.to_csv(output / f"odds_predictions_{YEAR}.csv", index=False)
    joined.loc[joined["_merge"].ne("both")].to_csv(output / f"odds_unmatched_{YEAR}.csv", index=False)
    original.to_csv(output / f"value_bets_original_{YEAR}.csv", index=False)
    payout_99.to_csv(output / f"value_bets_99_{YEAR}.csv", index=False)
    summary.to_csv(output / f"betting_summary_{YEAR}.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
