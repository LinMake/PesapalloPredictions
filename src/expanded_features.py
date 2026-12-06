"""Construct optional pre-match features for the season benchmark."""

from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

from data_construction import normalize_id


START_YEAR = 2021
PLAYER_RATIOS = {
    "homeruns": "homeruns_tries", "scorings": "scorings_tries", "runs": "runs_tries",
    "scoring_contest_scorings": "scoring_contest_scorings_tries",
    "scoring_contest_runs": "scoring_contest_runs_tries",
    "batadv_succeeded": "batadv_tries", "batadv_caughts": "batadv_tries", "batadv_outs": "batadv_tries",
    "runpadv_succeeded": "runpadv_tries", "runpadv_caughts": "runpadv_tries", "runpadv_outs": "runpadv_tries",
    "runtadv_succeeded": "runtadv_tries", "runtadv_caughts": "runtadv_tries", "runtadv_out": "runtadv_tries",
}
for context in ("0", "1", "2", "3", "total"):
    prefix, suffix = ("batpe_total", "") if context == "total" else ("batpe", f"_{context}")
    for outcome in ("succeeded", "outs", "caughts"):
        PLAYER_RATIOS[f"{prefix}_{outcome}{suffix}"] = f"{prefix}_tries{suffix}"


def local_day(date):
    return date.dt.tz_convert("Europe/Helsinki").dt.tz_localize(None).dt.normalize()


def finite_mean(values):
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    count = finite.sum(axis=0)
    return np.divide(np.where(finite, values, 0).sum(axis=0), count,
                     out=np.full(np.shape(count), np.nan), where=count > 0)


def team_history(matches, roster, start_year=START_YEAR):
    """Update team ratings and rolling match records only after each match day."""
    records = defaultdict(lambda: deque(maxlen=80))
    past_lineup = {}
    opponents = defaultdict(lambda: deque(maxlen=12))
    elo = defaultdict(lambda: np.zeros(3))
    offense = defaultdict(float)
    defense = defaultdict(float)
    rows = []
    pace = np.log1p(12)
    speed = np.array([10.0, 22.0, 48.0])
    previous_year = None
    lineup = roster.groupby(["game_id", "team_role"])["player_id"].agg(set).to_dict()
    team_metrics = ["win", "scored", "allowed", "runner", "opponent_runner",
                    "period_wins", "shootout", "expected"]
    for day, group in matches.sort_values("date").groupby("day", sort=True):
        if previous_year is not None and day.year > previous_year:
            carry = 0.8 ** (day.year - previous_year)
            for value in elo.values():
                value *= carry
            for values in (offense, defense):
                for team in values:
                    values[team] *= carry
        previous_year = day.year
        updates = []
        for game in group.itertuples(index=False):
            home, away = game.home, game.away
            expected = 1 / (1 + 10 ** (-(elo[home] - elo[away] + 55) / 400))
            home_runs = game.runs_home_first_period + game.runs_home_second_period
            away_runs = game.runs_away_first_period + game.runs_away_second_period
            home_periods = (int(game.runs_home_first_period > game.runs_away_first_period)
                            + int(game.runs_home_second_period > game.runs_away_second_period))
            away_periods = (int(game.runs_home_first_period < game.runs_away_first_period)
                            + int(game.runs_home_second_period < game.runs_away_second_period))
            shootout = float(pd.notna(game.runs_home_scoring_contes))
            row = {"game_id": game.game_id}
            for side, team, opponent, won, runs, against, runner, opp_runner, periods, chance in [
                ("home", home, away, game.result, home_runs, away_runs,
                 game.home_runner_at_3, game.away_runner_at_3, home_periods, expected[1]),
                ("away", away, home, 1-game.result, away_runs, home_runs,
                 game.away_runner_at_3, game.home_runner_at_3, away_periods, 1-expected[1]),
            ]:
                history = records[team]
                squad = lineup.get((game.game_id, side), set())
                if start_year is None or day.year >= start_year:
                    dates = [entry[0] for entry in history]
                    row.update({
                        f"{side}_rest": min(60, (day - dates[-1]).days) if dates else np.nan,
                        f"{side}_week_games": sum((day - earlier).days <= 7 for earlier in dates),
                        f"{side}_fortnight_games": sum((day - earlier).days <= 14 for earlier in dates),
                        f"{side}_lineup_retained": len(squad & past_lineup.get(team, set())),
                        f"{side}_offense": offense[team],
                        f"{side}_opponent_defense": defense[opponent],
                        f"{side}_h2h": (sum(opponents[team, opponent]) + 3) / (len(opponents[team, opponent]) + 6),
                    })
                    for index, value in enumerate(elo[team]):
                        row[f"{side}_elo_{index}"] = value / 400
                    for window in (5, 15, 50):
                        recent = list(history)[-window:]
                        values = finite_mean([entry[1] for entry in recent]) if recent else [np.nan] * len(team_metrics)
                        for metric, value in zip(team_metrics, values):
                            row[f"{side}_{metric}_{window}"] = value
                    for venue in ("home", "away"):
                        recent = [entry for entry in history if entry[2] == venue][-20:]
                        row[f"{side}_{venue}_win"] = (sum(entry[1][0] for entry in recent) + 2) / (len(recent) + 4)
                error = np.log1p(runs) - (pace + offense[team] - defense[opponent]) if np.isfinite(runs) else 0
                updates.append((team, opponent, side, squad,
                                [won, runs, against, runner, opp_runner, periods, shootout, chance],
                                error, speed * (won - (expected if side == "home" else 1 - expected))))
            if start_year is None or day.year >= start_year:
                stamp = game.date.tz_convert("Europe/Helsinki")
                row["season_day"] = stamp.dayofyear
                row["weekend"] = int(stamp.dayofweek >= 5)
                row["start_hour"] = stamp.hour
                rows.append(row)
        for team, opponent, side, squad, values, error, adjustment in updates:
            records[team].append((day, values, side))
            opponents[team, opponent].append(values[0])
            past_lineup[team] = squad
            elo[team] += adjustment
            offense[team] += 0.045 * error
            defense[opponent] -= 0.045 * error
    return pd.DataFrame(rows)


def historical_player_rows(source, targets, columns, windows):
    """For each lineup slot, aggregate the player's prior-day appearances."""
    targets = targets.reset_index(drop=True)
    by_player = {player: rows.sort_values("day") for player, rows in source.groupby("player_id")}
    features = np.full((len(targets), len(columns) * len(windows)), np.nan, dtype=np.float32)
    for player, group in targets.groupby("player_id"):
        history = by_player.get(player)
        if history is None:
            continue
        end = np.searchsorted(history["day"].to_numpy(), group["day"].to_numpy())
        values = history[columns].to_numpy(dtype=float)
        valid = np.isfinite(values)
        cumulative = np.vstack([np.zeros(len(columns)), np.where(valid, values, 0).cumsum(axis=0)])
        counts = np.vstack([np.zeros(len(columns)), valid.cumsum(axis=0)])
        for i, window in enumerate(windows):
            start = np.maximum(0, end - window)
            sums = cumulative[end] - cumulative[start]
            count = counts[end] - counts[start]
            means = np.divide(sums, count, out=np.full_like(sums, np.nan), where=count > 0)
            features[group.index, i*len(columns):(i+1)*len(columns)] = means
    names = [f"{col}_{window}" for window in windows for col in columns]
    return targets.join(pd.DataFrame(features, columns=names)), names


def roster_summary(features, columns, prefix):
    """Summarize batting-order groups and retain the designated pitcher's profile."""
    block = pd.cut(features["att_pos"], [0, 4, 9, 12], labels=["top", "middle", "joker"])
    groups = []
    ids = ["game_id", "team_role"]
    for name in ("top", "middle", "joker", "pitcher", "all"):
        mask = features["def_pos"].eq("L") if name == "pitcher" else block.eq(name)
        selection = features if name == "all" else features.loc[mask]
        averages = selection.groupby(ids)[columns].mean()
        groups.append(averages.add_prefix(f"{prefix}_{name}_"))
    return pd.concat(groups, axis=1).reset_index()


def player_history(data_dir, roster, targets):
    columns = sorted(set(PLAYER_RATIOS) | set(PLAYER_RATIOS.values()) | {"turns_at_bat"})
    source = pd.read_csv(data_dir / "player_info.csv", usecols=["match_id", "player_id"] + columns)
    source["player_id"] = normalize_id(source["player_id"])
    source["game_id"] = pd.to_numeric(source.pop("match_id"), errors="coerce")
    source = source.merge(roster[["game_id", "player_id", "day"]].drop_duplicates(),
                          on=["game_id", "player_id"], validate="many_to_one")
    source[columns] = source[columns].apply(pd.to_numeric, errors="coerce")
    source = source.drop_duplicates().drop_duplicates(["game_id", "player_id"], keep=False)
    derived = {}
    for numerator, denominator in PLAYER_RATIOS.items():
        derived[f"{numerator}_rate"] = source[numerator] / source[denominator].where(source[denominator] > 0)
    for col in ("turns_at_bat", "batadv_tries", "runpadv_tries", "runtadv_tries"):
        derived[col] = source[col]
    source = source[["player_id", "day"]].join(pd.DataFrame(derived))
    history, names = historical_player_rows(source, targets, list(derived), (12, 35))
    return roster_summary(history, names, "player")


def hit_history(data_dir, roster, targets):
    source = pd.read_csv(
        data_dir / "hit_stats.csv",
        usecols=lambda col: col in {"game_id", "batter_id", "x_coord", "y_coord", "score", "out"}
        or col.startswith(("tailhits_", "pointhits_", "wound_", "out_")),
    ).rename(columns={"batter_id": "player_id"})
    source["player_id"] = normalize_id(source["player_id"])
    valid = source[["x_coord", "y_coord"]].notna().all(axis=1)
    source["located"] = valid.astype(float)
    source["x_coord"] = source["x_coord"].where(valid) / 2.5
    source["y_coord"] = (source["y_coord"].where(valid) - 100).abs()
    cols = [col for col in source if col not in ("game_id", "player_id")]
    source[cols] = source[cols].apply(pd.to_numeric, errors="coerce")
    source = source.groupby(["game_id", "player_id"], as_index=False)[cols].mean()
    source = source.merge(roster[["game_id", "player_id", "day"]].drop_duplicates(),
                          on=["game_id", "player_id"], validate="one_to_one")
    history, names = historical_player_rows(source, targets, cols, (15, 40))
    return roster_summary(history, names, "hit")


def pair_features(frame, columns, family):
    """Return differences and averages with aligned home and away columns."""
    home = frame[[f"home_{col}" for col in columns]].to_numpy(dtype=float)
    away = frame[[f"away_{col}" for col in columns]].to_numpy(dtype=float)
    result = pd.DataFrame(home - away, columns=[f"{family}_diff_{col}" for col in columns], index=frame.index)
    levels = pd.DataFrame((home + away) / 2, columns=[f"{family}_avg_{col}" for col in columns], index=frame.index)
    return result, levels


def build_feature_frame(data_dir, ctx, data):
    matches = ctx["matches_df"].copy()
    matches["day"] = local_day(matches["date"])
    roster = pd.read_csv(Path(data_dir) / "starting_squads.csv",
                         usecols=["game_id", "team_role", "player_id", "att_pos", "def_pos"])
    roster["player_id"] = normalize_id(roster["player_id"])
    roster = roster.merge(matches[["game_id", "day"]], on="game_id", validate="many_to_one")
    targets = roster.loc[roster["day"].dt.year >= START_YEAR].copy()
    frame = data["matches"].merge(data["teams"], on="game_id", validate="one_to_one")
    result = frame[["game_id", "date", "home", "away", "result"]].copy()

    team_cols = ["pwt", "runner_at_3", "000", "001", "010", "100", "101", "011", "110", "111"]
    controls, _ = pair_features(frame, team_cols, "base")
    expanded = team_history(matches, roster)
    later = result[["game_id"]].merge(expanded, on="game_id", validate="one_to_one")
    history_cols = [col[5:] for col in later if col.startswith("home_") and f"away_{col[5:]}" in later]
    form, levels = pair_features(later, history_cols, "form")
    schedule = later[["season_day", "weekend", "start_hour"]].add_prefix("form_")
    parts = [result, controls, form, levels, schedule]

    for name, summary in (
        ("player", player_history(data_dir, roster, targets)),
        ("hit", hit_history(data_dir, roster, targets)),
        ("spatial", data["batters_model"].groupby(["game_id", "team"], as_index=False)[data["model_feature_cols"]]
         .mean().rename(columns={"team": "team_role"})),
        ("pitcher", data["pitchers_model"][["game_id", "team"] + data["model_feature_cols"]]
         .rename(columns={"team": "team_role"})),
    ):
        cols = [col for col in summary if col not in ("game_id", "team_role")]
        wide = summary.set_index(["game_id", "team_role"])[cols].unstack("team_role")
        wide.columns = [f"{side}_{col}" for col, side in wide.columns]
        wide = result[["game_id"]].merge(wide, left_on="game_id", right_index=True,
                                         how="left", validate="one_to_one")
        parts.extend(pair_features(wide, cols, name))

    return pd.concat(parts, axis=1)

def build_archival_team_frame(data_dir):
    """Use older seasons for team-only model fitting and keep spatial fitting modern."""
    data_dir = Path(data_dir)
    matches = pd.read_csv(data_dir / "all_home_runner_at_3.csv")
    matches["date"] = pd.to_datetime(matches["date"], utc=True)
    matches["day"] = local_day(matches["date"])
    roster = pd.read_csv(data_dir / "starting_squads.csv",
                         usecols=["game_id", "team_role", "player_id"])
    roster["player_id"] = normalize_id(roster["player_id"])
    expanded = matches[["game_id", "date", "result"]].merge(
        team_history(matches, roster, start_year=None), on="game_id", validate="one_to_one"
    )
    columns = [col[5:] for col in expanded if col.startswith("home_") and f"away_{col[5:]}" in expanded]
    differences, levels = pair_features(expanded, columns, "form")
    schedule = expanded[["season_day", "weekend", "start_hour"]].add_prefix("form_")
    return pd.concat([expanded[["game_id", "date", "result"]], differences, levels, schedule], axis=1)
