"""Compare spatial encodings using match history from four pesapallo leagues."""

import argparse
import gc
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from data_construction import BASE_PATH, normalize_id
from expanded_features import build_archival_team_frame, local_day
from ml_season_data import HIT_COLUMNS, check_match_keys, event_rows
from spatial_profiles import HIT_STATS, profile_layout

LAYOUTS = ("legacy", "grid", "soft", "fan")
VALIDATION_YEARS = (2022, 2023, 2025)
REPORT_YEAR = 2026
SETTINGS = (16, 0.25)
STYLES = ("Superpesis only", "Auxiliary pretraining")


def build_profiles(ml_dir, cache):
    """Stream saved game objects. Only compact hit rows remain in memory."""
    ml_dir = Path(ml_dir)
    games_dir = ml_dir.parent / "games"
    pairs = pd.read_pickle(ml_dir / "game_results.pickle")
    roster = pd.read_pickle(ml_dir / "starting_squads.pickle")
    check_match_keys(roster, pairs, "starting_squads")
    player_ids = pd.read_pickle(ml_dir / "player_id_dict.pickle")
    days = pairs[["game_id", "date"]].copy()
    days["day"] = local_day(pd.to_datetime(days.pop("date"), utc=True))
    roster = roster[["game_id", "team_role", "player_id", "att_pos", "def_pos"]].copy()
    roster["player_id"] = normalize_id(roster["player_id"].map(player_ids).combine_first(roster["player_id"]))
    roster = roster.merge(days, on="game_id", validate="many_to_one").reset_index(drop=True)

    hit_columns = [*HIT_COLUMNS, "score", "out"]
    parts_dir = cache / "hit_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    part_paths = []
    for (season, phase), batch in pairs.groupby(["season", "phase"], sort=False):
        part = parts_dir / f"{season}_{phase}.pickle"
        part_paths.append(part)
        if part.is_file():
            continue
        path = games_dir / f"game_info_{season}_{phase}.pickle"
        try:
            games = pd.read_pickle(path)
        except MemoryError:
            raise MemoryError(f"Could not load {path.name} with the available memory.") from None
        fixture = batch.set_index("game_id")
        if len(games) != len(fixture) or {g.id for g in games} != set(fixture.index):
            raise ValueError(f"{path.name} disagrees with combined fixtures.")
        hits = []
        for game in games:
            row = fixture.loc[game.id]
            if (game.home, game.away, game.result) != (row.home_team, row.away_team, row.game_result):
                raise ValueError(f"Incorrect fixture identity for {game.id}.")
            _, located = event_rows(game, player_ids, extra_hit_stats=("score", "out"))
            hits.extend(located)
        del games, game
        gc.collect()
        staged = part.with_suffix(".tmp")
        pd.DataFrame.from_records(hits, columns=hit_columns).to_pickle(staged)
        staged.replace(part)
        del hits
        if len(part_paths) % 25 == 0:
            print(f"Extracted hit rows from {len(part_paths)} season phases.", flush=True)

    hit_table = pd.concat([pd.read_pickle(part) for part in part_paths], ignore_index=True)
    hit_table["player_id"] = normalize_id(hit_table.pop("batter_id"))
    for col in ("x_coord", "y_coord"):
        hit_table[col] = pd.to_numeric(hit_table[col], errors="coerce")
    origin = hit_table["x_coord"].eq(0) & hit_table["y_coord"].eq(0)
    print(f"Found {len(hit_table):,} located hit rows and removed {int(origin.sum()):,} 0,0 placeholders.", flush=True)
    hit_table = hit_table.loc[~origin]
    order = days.loc[days["day"].dt.year.between(2021, REPORT_YEAR), "game_id"].to_numpy()
    cache.mkdir(parents=True, exist_ok=True)
    for layout in LAYOUTS:
        path = cache / f"{layout}.pickle"
        if path.is_file():
            continue
        spatial, exposure = profile_layout(hit_table, roster, order, layout, hit_stats=HIT_STATS)
        staged = path.with_suffix(".tmp")
        with staged.open("wb") as stream:
            pickle.dump((order, spatial, exposure), stream, protocol=4)
        staged.replace(path)
        print(f"{layout} profiles {spatial.shape}", flush=True)
        del spatial, exposure


def profile_forecasts(bundle, target, auxiliary, anchor):
    from evaluate_spatial import log_odds
    from evaluate_travel_transfer import model_layout, train_network

    years = target["year"].to_numpy()
    forecasts = {style: anchor.copy() for style in STYLES}
    for year in (*VALIDATION_YEARS, REPORT_YEAR):
        prior, test = years < year, years == year
        men = target.loc[prior]
        others = auxiliary.loc[auxiliary["year"].lt(year)]
        fixtures = pd.concat([men, others, target.loc[test]], ignore_index=True, sort=False)
        inputs, heldout = model_layout(bundle, fixtures, year, scale_from_target=True)
        n_men = len(men)
        target_inputs = tuple(tensor[:n_men] for tensor in inputs)
        aux_inputs = tuple(tensor[n_men:] for tensor in inputs)
        if min(n_men, len(others), int(test.sum())) == 0:
            raise ValueError(f"Empty training or test group in {year}.")
        aux_prior = others.groupby("league")["result"].transform("mean").clip(0.01, 0.99)
        aux_logits = log_odds(aux_prior.to_numpy())
        for style in STYLES:
            predictions = train_network(
                target_inputs, aux_inputs, heldout, men["result"].to_numpy(),
                others["result"].to_numpy(), anchor[prior], aux_logits, anchor[test],
                transfer=style == STYLES[1],
            )
            forecasts[style][test] = log_odds(predictions[SETTINGS])
        print(f"  {year}: {n_men} Superpesis, {len(others)} auxiliary, {int(test.sum())} held out", flush=True)
    return forecasts


def with_margin_update(frame, offsets, year):
    from sklearn.linear_model import Ridge

    from evaluate_margin_updates import margin_updates

    prior = frame["year"].lt(year) & frame["margin"].notna()
    heldout = frame["year"].eq(year)
    margin_model = Ridge(alpha=20).fit(offsets[prior, None], frame.loc[prior, "margin"])
    expected = margin_model.predict(offsets[heldout, None])
    return margin_updates(frame.loc[heldout], offsets[heldout], expected, 0.075, 90, False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(BASE_PATH))
    parser.add_argument("--ml-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "ml")
    parser.add_argument("--feature-file", type=Path)
    parser.add_argument("--match-file", type=Path, required=True, help="Combined match table with league and year.")
    parser.add_argument("--profile-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not all((args.profile_dir / (layout + ".pickle")).is_file() for layout in LAYOUTS):
        build_profiles(args.ml_dir, args.profile_dir)

    from scipy.special import expit

    from evaluate_binary_refinements import scores_by_game, with_scores
    from evaluate_expanded import bootstrap_delta, make_features, score
    from evaluate_spatial import CONTROL, baseline_archive_and_ridge
    from evaluate_travel_transfer import TARGET
    import torch

    torch.set_num_threads(2)
    all_matches = pd.read_csv(args.match_file, dtype={"game_id": str})
    if not all_matches["game_id"].is_unique:
        raise ValueError("Combined game IDs must be unique.")
    match_cols = ["game_id", "year", "league", "result"]
    target = make_features(args).merge(
        all_matches[match_cols], on="game_id", validate="one_to_one", how="left", suffixes=("", "_source"),
    )
    if not target["league"].eq(TARGET).all() or not target["result"].eq(target["result_source"]).all():
        raise ValueError("The combined data disagree with the Superpesis benchmark fixtures.")
    target = with_scores(target, scores_by_game(args.data_dir / "all_home_runner_at_3.csv"))
    target["margin"] = np.arcsinh((target["home_runs"] - target["away_runs"]) / 6)
    target_years = target["year"].to_numpy()
    auxiliary = all_matches.loc[
        all_matches["year"].between(2021, REPORT_YEAR - 1) & all_matches["league"].ne(TARGET),
        match_cols,
    ]
    archive = build_archival_team_frame(args.data_dir)
    anchor = baseline_archive_and_ridge(target, archive)[CONTROL]

    years = (*VALIDATION_YEARS, REPORT_YEAR)
    forecasts = {year: {} for year in years}
    for layout in LAYOUTS:
        with (args.profile_dir / (layout + ".pickle")).open("rb") as stream:
            bundle = pickle.load(stream)
        print(f"Comparing {layout}", flush=True)
        for style, offsets in profile_forecasts(bundle, target, auxiliary, anchor).items():
            for year in years:
                predictions = forecasts[year]
                predictions[(layout, style, "None")] = expit(offsets[target_years == year])
                predictions[(layout, style, "Run margin")] = with_margin_update(target, offsets, year)
        del bundle

    actual = np.concatenate([target.loc[target_years == year, "result"] for year in VALIDATION_YEARS])
    ranks = []
    for key in forecasts[VALIDATION_YEARS[0]]:
        combined = np.concatenate([forecasts[year][key] for year in VALIDATION_YEARS])
        row = dict(zip(("layout", "training", "update"), key), **score(actual, combined))
        for year in VALIDATION_YEARS:
            row[f"log_loss_{year}"] = score(
                target.loc[target_years == year, "result"], forecasts[year][key],
            )["log_loss"]
        ranks.append(row)
    validation = pd.DataFrame(ranks).sort_values(["log_loss", "layout", "training", "update"])
    validation.to_csv(args.output_dir / "validation.csv", index=False)
    print(validation.head(10).to_string(index=False), flush=True)

    heldout = target.loc[target_years == REPORT_YEAR, ["game_id", "date", "result"]].copy()
    benchmark = forecasts[REPORT_YEAR][("grid", STYLES[0], "Run margin")]
    selected = tuple(validation.iloc[0][["layout", "training", "update"]])
    rows = []
    for key, predictions in forecasts[REPORT_YEAR].items():
        heldout[" | ".join(key)] = predictions
        low, high = bootstrap_delta(heldout, benchmark, predictions)
        rows.append(dict(zip(("layout", "training", "update"), key),
                         selected_on_validation=key == selected, matches=len(heldout),
                         **score(heldout["result"], predictions), delta_lo_95=low, delta_hi_95=high))
    heldout.to_csv(args.output_dir / "predictions_2026.csv", index=False)
    report = pd.DataFrame(rows).sort_values("log_loss")
    report.to_csv(args.output_dir / "comparison_2026.csv", index=False)
    print(report.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
