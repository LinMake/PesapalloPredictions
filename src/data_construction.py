import os
from bisect import bisect_left

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from config import (
    N_PLAYERS,
    AREA_LEVELS,
    POSITION_LEVELS,
    FEATURE_CONFIG,
    PLAYER_FEATURE_CONFIG,
    PLAYER_PERCENTAGE_SOURCES,
    player_feature_cols,
    point_vars,
    home_player_cols,
    away_player_cols,
)

BASE_PATH = (
    r"C:\Users\Marku\Documents\Yliopisto"
    r"\Ohjelmointi\OmatProjektit\Pesapallo\data\analysis"
)

# ==================================================
# Part 1: window-independent preparation (run once)
# ==================================================

def normalize_id(values):
    return values.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)


def prepare_data(base_path=BASE_PATH):
    """Read and precompute everything that does NOT depend on the
    history window sizes. Returns a context dict that can be reused
    across many build_datasets() calls."""

    # ---------- Read ----------
    positions_df = pd.read_csv(
        os.path.join(base_path, "all_positions.csv"),
        dtype={"base_situation": str},
    )
    starting_squads_df = pd.read_csv(os.path.join(base_path, "starting_squads.csv"))
    matches_df = pd.read_csv(os.path.join(base_path, "all_home_runner_at_3.csv"))
    hit_stats_df = pd.read_csv(os.path.join(base_path, "hit_stats.csv"))
    player_info_df = pd.read_csv(os.path.join(base_path, "player_info.csv"))

    # ---------- Prepare ----------
    positions_df["date"] = pd.to_datetime(positions_df["date"], utc=True)
    matches_df["date"] = pd.to_datetime(matches_df["date"], utc=True)

    hit_stats_df = hit_stats_df.rename(columns={"game_date": "date"})
    hit_stats_df["batter_id"] = normalize_id(hit_stats_df["batter_id"])
    hit_stats_df["date"] = pd.to_datetime(hit_stats_df["date"])

    date_lookup = matches_df[["game_id", "date"]].drop_duplicates("game_id")
    starting_squads_df = starting_squads_df.merge(
        date_lookup, on="game_id", how="left", validate="many_to_one"
    )

    starting_squads_df["player_id"] = normalize_id(starting_squads_df["player_id"])
    player_info_df["player_id"] = normalize_id(player_info_df["player_id"])
    player_info_df["match_id"] = normalize_id(player_info_df["match_id"])

    if starting_squads_df["date"].isna().any():
        raise ValueError("Some lineup game IDs have no matching date.")

    # Spatial rates and their denominator use the same located observations.
    hit_stats_df = hit_stats_df.loc[hit_stats_df[["x_coord", "y_coord"]].notna().all(axis=1)].copy()
    # Field coordinates and sectors
    hit_stats_df["x_coord"] = hit_stats_df["x_coord"] / 2.5
    hit_stats_df["y_coord"] = abs(hit_stats_df["y_coord"] - 100)

    x, y = hit_stats_df["x_coord"], hit_stats_df["y_coord"]
    conditions = [
        (y > 65) & (x < 14),
        (y > 65) & (x < 26),
        y > 65,
        (y > 30) & (x < 14),
        (y > 30) & (x < 26),
        y > 30,
        (y <= 30) & (x < 21),
        y <= 30,
    ]
    hit_stats_df["area"] = np.select(conditions, AREA_LEVELS, default="unclassified")

    for col in point_vars:
        hit_stats_df[col] = pd.to_numeric(hit_stats_df[col], errors="coerce").fillna(0)

    # ---------- Hit statistics per game/batter ----------
    hit_aggregated = (
        hit_stats_df.loc[hit_stats_df["area"].isin(AREA_LEVELS)]
        .groupby(["game_id", "batter_id", "area"])[point_vars]
        .sum()
        .unstack("area", fill_value=0)
    )
    expected_cols = pd.MultiIndex.from_product([point_vars, AREA_LEVELS])
    hit_aggregated = hit_aggregated.reindex(columns=expected_cols, fill_value=0)
    hit_aggregated.columns = [f"{s}_{a}" for s, a in hit_aggregated.columns]

    point_feature_cols = [f"{s}_{a}" for s in point_vars for a in AREA_LEVELS]
    hit_counts = hit_stats_df.groupby(["game_id", "batter_id"]).size().rename("n_hits")
    hit_aggregated = hit_aggregated.join(hit_counts).fillna(0)

    feature_cols = point_feature_cols + ["n_hits"]
    player_game_features = {
        key: row
        for key, row in zip(
            hit_aggregated.index, hit_aggregated[feature_cols].to_numpy(dtype=float)
        )
    }
    zero_features = np.zeros(len(feature_cols), dtype=float)

    # ---------- Team statistics per match ----------
    lineup_players = (
        starting_squads_df[["game_id", "team_role", "player_id"]]
        .dropna(subset=["player_id"])
        .drop_duplicates()
        .copy()
    )
    lineup_players["features"] = [
        player_game_features.get((g, p), zero_features)
        for g, p in zip(lineup_players["game_id"], lineup_players["player_id"])
    ]
    team_features_df = pd.DataFrame(
        np.vstack(lineup_players["features"].values), columns=feature_cols
    )
    team_features_df[["game_id", "team_role"]] = (
        lineup_players[["game_id", "team_role"]].reset_index(drop=True)
    )
    team_features_df = team_features_df.groupby(
        ["game_id", "team_role"], as_index=False
    )[feature_cols].sum()

    team_game_features = {
        (row.game_id, row.team_role): row[feature_cols].to_numpy(dtype=float)
        for _, row in team_features_df.iterrows()
    }

    # ---------- Batter / pitcher appearance histories ----------
    appearances_df = (
        starting_squads_df[["player_id", "game_id", "date"]]
        .drop_duplicates(["player_id", "game_id"])
        .sort_values("date")
    )
    batter_histories = {
        pid: {"dates": g["date"].tolist(), "games": g["game_id"].tolist()}
        for pid, g in appearances_df.groupby("player_id")
    }

    pitcher_appearances_df = (
        starting_squads_df.loc[
            starting_squads_df["def_pos"] == "L",
            ["player_id", "game_id", "date", "team_role"],
        ]
        .drop_duplicates(["player_id", "game_id"])
        .sort_values("date")
    )
    pitcher_histories = {
        pid: {
            "dates": g["date"].tolist(),
            "games": g["game_id"].tolist(),
            "roles": g["team_role"].tolist(),
        }
        for pid, g in pitcher_appearances_df.groupby("player_id")
    }

    # ---------- Team match histories ----------
    team_match_histories = {}
    for game in matches_df.itertuples(index=False):
        home_total = game.runs_home_first_period + game.runs_home_second_period
        away_total = game.runs_away_first_period + game.runs_away_second_period
        team_match_histories.setdefault(game.home, []).append({
            "date": game.date, "runner_at_3": game.home_runner_at_3,
            "runs_scored": home_total, "runs_against": away_total,
        })
        team_match_histories.setdefault(game.away, []).append({
            "date": game.date, "runner_at_3": game.away_runner_at_3,
            "runs_scored": away_total, "runs_against": home_total,
        })
    for team_id in team_match_histories:
        team_match_histories[team_id].sort(key=lambda r: r["date"])
    team_match_dates = {
        t: [r["date"] for r in recs] for t, recs in team_match_histories.items()
    }

    # ---------- Team position histories ----------
    team_position_histories = {}
    for team_id, group in positions_df.groupby("team_id"):
        by_match = group.pivot(index="date", columns="base_situation", values="positions")
        by_match = by_match.sort_index().reindex(columns=POSITION_LEVELS)
        team_position_histories[team_id] = {
            "dates": by_match.index.tolist(),
            "values": by_match.to_numpy(dtype=float),
        }

    # ---------- Player advancement statistics ----------
    active_sources = {
        f: s for f, s in PLAYER_PERCENTAGE_SOURCES.items() if PLAYER_FEATURE_CONFIG[f]
    }
    source_cols = sorted({col for pair in active_sources.values() for col in pair})
    player_info_df = player_info_df[["match_id", "player_id"] + source_cols].copy()
    for col in source_cols:
        player_info_df[col] = pd.to_numeric(player_info_df[col], errors="coerce")

    # Use the match table's kickoff timestamp even if the player export's date differs.
    lineup_keys = starting_squads_df[["game_id", "player_id", "date"]].dropna().drop_duplicates()
    lineup_keys = lineup_keys.rename(columns={"game_id": "match_id"})
    lineup_keys["match_id"] = normalize_id(lineup_keys["match_id"])
    keys = ["match_id", "player_id"]
    player_info_df = player_info_df.merge(lineup_keys, on=keys, validate="many_to_one")
    player_info_df = player_info_df.drop_duplicates()
    # Conflicting source records cannot be attributed reliably.
    player_info_df = player_info_df.loc[~player_info_df.duplicated(keys, keep=False)].copy()

    for feature, (num, den) in active_sources.items():
        player_info_df[feature] = player_info_df[num] / player_info_df[den].replace(0, np.nan)
        player_info_df[feature] = player_info_df[feature].replace([np.inf, -np.inf], np.nan)

    player_info_df = player_info_df.sort_values(["player_id", "date"])
    player_histories = {
        pid: {
            "dates": g["date"].tolist(),
            "values": g[player_feature_cols].to_numpy(dtype=float),
        }
        for pid, g in player_info_df.groupby("player_id")
    }

    return {
        "matches_df": matches_df,
        "lineups_by_game": {g: grp for g, grp in starting_squads_df.groupby("game_id")},
        "feature_cols": feature_cols,
        "zero_features": zero_features,
        "player_game_features": player_game_features,
        "team_game_features": team_game_features,
        "batter_histories": batter_histories,
        "pitcher_histories": pitcher_histories,
        "team_match_histories": team_match_histories,
        "team_match_dates": team_match_dates,
        "team_position_histories": team_position_histories,
        "player_histories": player_histories,
    }


# ==================================================
# Part 2: window-dependent construction
# ==================================================

def create_model_features(df):
    """Normalise sector sums by n_hits and add log(n_hits)."""
    df = df.copy()
    model_cols = []
    for stat in point_vars:
        stat_cols = [f"{stat}_{a}" for a in AREA_LEVELS]
        df[stat_cols] = (
            df[stat_cols].div(df["n_hits"].replace(0, np.nan), axis=0).fillna(0)
        )
        model_cols.extend(stat_cols)
    if FEATURE_CONFIG["log_n_hits"]:
        df["log_n_hits"] = np.log1p(df["n_hits"])
        model_cols.append("log_n_hits")
    return df, model_cols


def build_datasets(
    batter_history_n=15,
    pitcher_history_n=10,
    team_position_history_n=8,
    team_runner_history_n=30,
    team_pwt_history_n=30,
    player_sample_size=20,
    ctx=None,
    save_dir=None,
    progress=True,
    start_year=None,
):
    """Build all model datasets for a given set of history window sizes.

    Parameters
    ----------
    batter_history_n, pitcher_history_n : int
        Number of previous appearances used for batter / pitcher hit stats.
    team_position_history_n : int
        Number of previous matches with position records used per team.
    team_runner_history_n, team_pwt_history_n : int
        Number of previous matches for runner-at-3 mean and Pythagorean win %.
    player_sample_size : int
        Number of previous matches for player advancement percentages.
    ctx : dict, optional
        Output of prepare_data(). Pass it when looping so the data is only
        read and preprocessed once. If None, prepare_data() is called.
    save_dir : str, optional
        If given, CSVs are written there (create one folder per setting).
    progress : bool
        Show the tqdm progress bar.
    start_year : int, optional
        First Finnish calendar year to predict. Older games remain in history.

    Returns
    -------
    dict with matches, batters, pitchers, batters_model, pitchers_model,
    teams, player_features (DataFrames) and model_feature_cols (list).
    """
    if ctx is None:
        ctx = prepare_data()

    matches_df = ctx["matches_df"]
    lineups_by_game = ctx["lineups_by_game"]
    feature_cols = ctx["feature_cols"]
    zero_features = ctx["zero_features"]
    player_game_features = ctx["player_game_features"]
    team_game_features = ctx["team_game_features"]
    batter_histories = ctx["batter_histories"]
    pitcher_histories = ctx["pitcher_histories"]
    team_match_histories = ctx["team_match_histories"]
    team_match_dates = ctx["team_match_dates"]
    team_position_histories = ctx["team_position_histories"]
    player_histories = ctx["player_histories"]
    n_pf = len(player_feature_cols)

    # ---------- Feature functions (use the window parameters) ----------
    def get_player_features(player_id, match_date):
        history = player_histories.get(player_id)
        if history is None:
            return np.full(n_pf, np.nan)
        end_idx = bisect_left(history["dates"], match_date)
        start_idx = max(0, end_idx - player_sample_size)
        prev = history["values"][start_idx:end_idx]
        if len(prev) == 0:
            return np.full(n_pf, np.nan)
        return np.array([
            np.nanmean(prev[:, i]) if np.isfinite(prev[:, i]).any() else np.nan
            for i in range(n_pf)
        ])

    def get_team_features(team_id, match_date):
        history = team_match_histories.get(team_id, [])
        dates = team_match_dates.get(team_id, [])
        end_idx = bisect_left(dates, match_date)
        prev_matches = history[
            max(0, end_idx - max(team_runner_history_n, team_pwt_history_n)):end_idx
        ]

        runner_values = [
            x["runner_at_3"]
            for x in prev_matches[-team_runner_history_n:]
            if pd.notna(x["runner_at_3"])
        ]
        runner_at_3 = np.mean(runner_values) if runner_values else np.nan

        pwt_hist = [
            match for match in history[:end_idx]
            if np.isfinite(match["runs_scored"]) and np.isfinite(match["runs_against"])
        ][-team_pwt_history_n:]
        if len(pwt_hist) < 5:
            pwt = 0.5
        else:
            rs = sum(x["runs_scored"] for x in pwt_hist)
            ra = sum(x["runs_against"] for x in pwt_hist)
            den = rs ** 2 + ra ** 2
            pwt = rs ** 2 / den if den > 0 else 0.5

        position_features = {level: 0.0 for level in POSITION_LEVELS}
        ph = team_position_histories.get(team_id)
        if ph is not None:
            e = bisect_left(ph["dates"], match_date)
            s = max(0, e - team_position_history_n)
            prev_pos = ph["values"][s:e]
            for i, level in enumerate(POSITION_LEVELS):
                values = prev_pos[:, i]
                values = values[np.isfinite(values)]
                if len(values):
                    position_features[level] = values.mean()

        features = {"runner_at_3": runner_at_3, "pwt": pwt}
        features.update(position_features)
        return features

    def get_batter_features(player_id, match_date):
        h = batter_histories.get(player_id)
        features = zero_features.copy()
        if h is None:
            return features
        end_idx = bisect_left(h["dates"], match_date)
        for game_id in h["games"][max(0, end_idx - batter_history_n):end_idx]:
            features += player_game_features.get((game_id, player_id), zero_features)
        return features

    def get_pitcher_features(player_id, match_date):
        h = pitcher_histories.get(player_id)
        features = zero_features.copy()
        if h is None:
            return features
        end_idx = bisect_left(h["dates"], match_date)
        start_idx = max(0, end_idx - pitcher_history_n)
        for game_id, role in zip(h["games"][start_idx:end_idx], h["roles"][start_idx:end_idx]):
            opp = "away" if role == "home" else "home"
            features += ctx["team_game_features"].get((game_id, opp), zero_features)
        return features

    # ---------- Main loop ----------
    match_rows, batter_rows, pitcher_rows = [], [], []
    team_rows, player_feature_rows = [], []

    matches_sorted = matches_df.sort_values("date")
    if start_year is not None:
        years = matches_sorted["date"].dt.tz_convert("Europe/Helsinki").dt.year
        matches_sorted = matches_sorted.loc[years >= start_year]
    iterator = matches_sorted.itertuples(index=False)
    if progress:
        iterator = tqdm(iterator, total=len(matches_sorted),
                        desc="Processing matches", unit="match")

    for game in iterator:
        game_id, game_date = game.game_id, game.date
        # A previous kickoff does not establish that its stats were available.
        cutoff = game_date.tz_convert("Europe/Helsinki").normalize()
        lineups = lineups_by_game.get(game_id, pd.DataFrame())

        # Player features in batting order
        player_feature_row = {"game_id": game_id}
        for role in ["home", "away"]:
            lineup = (
                lineups.loc[lineups["team_role"] == role]
                .dropna(subset=["player_id", "att_pos"])
                .sort_values("att_pos")
            ) if not lineups.empty else pd.DataFrame(columns=["player_id", "att_pos"])

            if lineup["att_pos"].duplicated().any() or lineup["player_id"].duplicated().any():
                raise ValueError(
                    f"Duplicate players or batting positions in {role} lineup, game {game_id}"
                )
            if len(lineup) > N_PLAYERS:
                raise ValueError(f"Too many players in {role} lineup, game {game_id}")

            players_by_position = dict(zip(lineup["att_pos"], lineup["player_id"]))
            for position in range(1, N_PLAYERS + 1):
                if position in players_by_position:
                    features = get_player_features(players_by_position[position], cutoff)
                else:
                    features = np.full(n_pf, np.nan)
                for feature, value in zip(player_feature_cols, features):
                    player_feature_row[f"{role}_{feature}_{position}"] = value
        player_feature_rows.append(player_feature_row)

        # Match info
        match_rows.append({
            "game_id": game_id, "home": game.home, "away": game.away,
            "date": game_date, "result": game.result,
        })

        # Team features
        team_row = {"game_id": game_id, "home_id": game.home, "away_id": game.away}
        for name, value in get_team_features(game.home, cutoff).items():
            team_row[f"home_{name}"] = value
        for name, value in get_team_features(game.away, cutoff).items():
            team_row[f"away_{name}"] = value
        team_rows.append(team_row)

        # Batters and pitchers
        if lineups.empty:
            continue
        for role in ["home", "away"]:
            lineup = lineups.loc[lineups["team_role"] == role]

            for pid in lineup["player_id"].dropna().unique():
                row = {"game_id": game_id, "team": role, "player_id": pid}
                row.update(dict(zip(feature_cols, get_batter_features(pid, cutoff))))
                batter_rows.append(row)

            pitcher_ids = lineup.loc[lineup["def_pos"] == "L", "player_id"].dropna().unique()
            if len(pitcher_ids) == 0:
                continue
            pid = pitcher_ids[0]
            row = {"game_id": game_id, "team": role, "player_id": pid}
            row.update(dict(zip(feature_cols, get_pitcher_features(pid, cutoff))))
            pitcher_rows.append(row)

    # ---------- Output DataFrames ----------
    id_cols = ["game_id", "team", "player_id"]
    matches_out = pd.DataFrame(match_rows)
    batters_out = pd.DataFrame(batter_rows, columns=id_cols + feature_cols)
    pitchers_out = pd.DataFrame(pitcher_rows, columns=id_cols + feature_cols)
    teams_out = pd.DataFrame(team_rows)
    player_features_out = pd.DataFrame(
        player_feature_rows,
        columns=["game_id"] + home_player_cols + away_player_cols,
    )
    batters_model_out, model_feature_cols = create_model_features(batters_out)
    pitchers_model_out, _ = create_model_features(pitchers_out)

    result = {
        "matches": matches_out,
        "batters": batters_out,
        "pitchers": pitchers_out,
        "batters_model": batters_model_out,
        "pitchers_model": pitchers_model_out,
        "teams": teams_out,
        "player_features": player_features_out,
        "model_feature_cols": model_feature_cols,
    }

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        for name in ["matches", "batters", "pitchers", "batters_model",
                     "pitchers_model", "teams", "player_features"]:
            result[name].to_csv(os.path.join(save_dir, f"{name}.csv"), index=False)

    return result


if __name__ == "__main__":
    # Example: run once with the original defaults and save
    out = build_datasets(save_dir=os.path.join(BASE_PATH, "nn_data"))
    print({k: v.shape for k, v in out.items() if hasattr(v, "shape")})
