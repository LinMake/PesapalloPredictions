"""Pregame context, venue-oriented head-to-head, and reliable roster features."""

from collections import defaultdict, deque

import numpy as np
import pandas as pd

from data_construction import normalize_id
from expanded_features import START_YEAR, local_day


WINDOWS = (3, 6, 10)
PLAYER_COUNTS = {
    "batadv_succeeded": "batadv_tries", "batadv_caughts": "batadv_tries",
    "batadv_outs": "batadv_tries", "runpadv_succeeded": "runpadv_tries",
    "runpadv_caughts": "runpadv_tries", "runpadv_outs": "runpadv_tries",
    "runtadv_succeeded": "runtadv_tries", "runtadv_caughts": "runtadv_tries",
    "runtadv_out": "runtadv_tries", "scorings": "scorings_tries", "homeruns": "homeruns_tries",
}
ROLES = ("top", "middle", "joker", "pitcher")


def match_context(matches, metadata):
    """Use only matches on strictly earlier Finnish calendar days."""
    matches = matches.merge(metadata.drop(columns="date", errors="ignore"), on="game_id",
                            how="left", validate="one_to_one")
    matches["day"] = local_day(matches["date"])
    meetings = defaultdict(lambda: deque(maxlen=max(WINDOWS)))
    postseason = defaultdict(lambda: deque(maxlen=max(WINDOWS)))
    venue_stats = defaultdict(lambda: deque(maxlen=30))
    venue_team = defaultdict(lambda: deque(maxlen=25))
    result = []
    for day, games in matches.sort_values("date").groupby("day", sort=True):
        updates = []
        for game in games.itertuples(index=False):
            pair = tuple(sorted((game.home, game.away)))
            runs_home = game.runs_home_first_period + game.runs_home_second_period
            runs_away = game.runs_away_first_period + game.runs_away_second_period
            venue = game.stadium if isinstance(game.stadium, str) else None
            weather = (game.observed_rain, game.observed_wind)
            playoff = game.phase == 2
            series = (pair, day.year, game.season_series)
            row = {
                "game_id": game.game_id,
                "stadium": venue if venue else "Unknown",
                "context_playoff": float(playoff) if pd.notna(game.phase) else np.nan,
                "observed_rain": weather[0], "observed_wind": weather[1],
            }

            prior_weather = np.asarray(venue_stats.get(venue, []), dtype=float).reshape(-1, 2)
            for i, label in enumerate(("rain", "wind")):
                values = prior_weather[:, i]
                values = values[np.isfinite(values)]
                row[f"context_venue_{label}_past"] = (values.sum() + 1) / (len(values) + 2)
                row[f"context_venue_{label}_count"] = np.log1p(len(values))
            for side, team in (("home", game.home), ("away", game.away)):
                history = venue_team.get((venue, team), [])
                row[f"context_{side}_venue_count"] = np.log1p(len(history))
                row[f"context_{side}_venue_win"] = (sum(x[0] for x in history) + 3) / (len(history) + 6)
                margins = [x[1] for x in history if np.isfinite(x[1])]
                row[f"context_{side}_venue_margin"] = sum(margins) / (len(margins) + 6)

            def oriented(previous, current_home):
                past_day, host, outcome, margin, _ = previous
                same_venue_role = host == current_home
                sign = 1 if same_venue_role else -1
                weight = 0.5 ** ((day - past_day).days / 730.5)
                return same_venue_role, sign * (2 * outcome - 1), sign * margin, weight

            for n in WINDOWS:
                last = [oriented(x, game.home) for x in list(meetings[pair])[-n:]]
                for group, records in (
                    ("overall", last), ("as_home", [x for x in last if x[0]]),
                    ("as_away", [x for x in last if not x[0]]),
                ):
                    mass = sum(x[3] for x in records)
                    row[f"h2h{n}_{group}_count"] = np.log1p(len(records))
                    row[f"h2h{n}_{group}_win"] = sum(x[1] * x[3] for x in records) / (3 + mass)
                    defined = [x for x in records if np.isfinite(x[2])]
                    row[f"h2h{n}_{group}_margin"] = sum(x[2] * x[3] for x in defined) / (
                        3 + sum(x[3] for x in defined)
                    )
            playoff_meetings = postseason.get(series, []) if playoff else []
            row["series_playoff_pair_count"] = len(playoff_meetings)
            row["series_playoff_pair_edge"] = sum(oriented(x, game.home)[1] for x in playoff_meetings) / (
                3 + len(playoff_meetings)
            )
            if day.year >= START_YEAR:
                result.append(row)
            updates.append((pair, series, playoff, (day, game.home, game.result, runs_home-runs_away, venue),
                            venue, weather, game.home, game.away))
        for pair, series, playoff, meeting, venue, weather, home, away in updates:
            meetings[pair].append(meeting)
            if playoff:
                postseason[series].append(meeting)
            if venue is not None:
                venue_stats[venue].append(weather)
                venue_team[venue, home].append((meeting[2], meeting[3]))
                venue_team[venue, away].append((1-meeting[2], -meeting[3]))
    return pd.DataFrame(result)


def reliable_roster(data_dir, matches, modern_ids):
    """Estimate player rates from counts with fixed pre-2021 role priors."""
    season = matches[["game_id", "date"]].copy()
    season["day"] = local_day(season["date"])
    roster = pd.read_csv(data_dir / "starting_squads.csv",
                         usecols=["game_id", "team_role", "player_id", "att_pos", "def_pos"])
    roster["player_id"] = normalize_id(roster["player_id"])
    roster["role"] = pd.cut(roster["att_pos"], bins=[0, 4, 9, 12], labels=ROLES[:3]).astype("object")
    roster = roster.merge(season[["game_id", "day"]], on="game_id", validate="many_to_one")
    counts = sorted(set(PLAYER_COUNTS) | set(PLAYER_COUNTS.values()))
    source = pd.read_csv(data_dir / "player_info.csv", usecols=["match_id", "player_id"] + counts)
    source["player_id"] = normalize_id(source["player_id"])
    source["game_id"] = pd.to_numeric(source.pop("match_id"), errors="coerce")
    source[counts] = source[counts].apply(pd.to_numeric, errors="coerce")
    source = source.drop_duplicates().drop_duplicates(["game_id", "player_id"], keep=False)
    source = source.merge(roster[["game_id", "player_id", "day", "role"]].drop_duplicates(
        ["game_id", "player_id"]), on=["game_id", "player_id"], validate="one_to_one")

    hit = pd.read_csv(data_dir / "hit_stats.csv", usecols=["game_id", "batter_id", "x_coord", "y_coord"])
    hit["player_id"] = normalize_id(hit.pop("batter_id"))
    hit["located"] = hit[["x_coord", "y_coord"]].notna().all(axis=1)
    coverage = hit.groupby(["game_id", "player_id"])["located"].agg(["sum", "count"])
    source = source.merge(coverage, on=["game_id", "player_id"], how="left", validate="one_to_one")

    numerators, denominators = list(PLAYER_COUNTS), list(PLAYER_COUNTS.values())
    successes = source[numerators].to_numpy(dtype=float)
    attempts = source[denominators].to_numpy(dtype=float)
    valid = np.isfinite(successes) & np.isfinite(attempts) & (successes >= 0) & (successes <= attempts)
    successes, attempts = np.where(valid, successes, 0), np.where(valid, attempts, 0)

    def prior_for(mask):
        return (successes[mask].sum(axis=0) + 1) / (attempts[mask].sum(axis=0) + 2)

    historical = source["day"].dt.year.lt(START_YEAR)
    priors = {role: prior_for(historical & source["role"].eq(role)) for role in ROLES[:3]}
    fallback = prior_for(historical)
    targets = roster.loc[roster["game_id"].isin(modern_ids)].reset_index(drop=True).copy()
    rates = np.vstack([priors.get(role, fallback) for role in targets["role"]])
    exposure = np.zeros_like(rates)
    located = np.zeros((len(targets), 2))
    source_days = source["day"].to_numpy()
    source_coverage = source[["sum", "count"]].fillna(0).to_numpy()
    groups = source.groupby("player_id").indices
    for player, group in targets.groupby("player_id"):
        history = groups.get(player)
        if history is None:
            continue
        ix = history[np.argsort(source_days[history], kind="stable")]
        end = np.searchsorted(source_days[ix], group["day"].to_numpy())
        for row, stop in zip(group.index, end):
            past = ix[max(0, stop-20):stop]
            total = attempts[past].sum(axis=0)
            rates[row] = (successes[past].sum(axis=0) + 20*rates[row]) / (total+20)
            exposure[row] = np.log1p(total)
            located[row] = source_coverage[past].sum(axis=0)

    names = [f"rate_{x}" for x in numerators] + [f"attempts_{x}" for x in numerators]
    values = np.column_stack((rates, exposure, (located[:, 0]+1)/(located[:, 1]+2), np.log1p(located[:, 1])))
    names += ["coverage", "hit_opportunities"]
    targets = targets.join(pd.DataFrame(values, columns=names))
    parts = []
    for role in ROLES:
        flag = targets["def_pos"].eq("L") if role == "pitcher" else targets["role"].eq(role)
        selected = targets.loc[flag].groupby(["game_id", "team_role"])[names].mean()
        wide = selected.unstack("team_role")
        wide.columns = [f"rel_{role}_{side}_{name}" for name, side in wide.columns]
        parts.append(wide)
    return pd.concat(parts, axis=1).reset_index()
