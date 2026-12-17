"""Load feature inputs from the combined season exports and saved game events."""

from pathlib import Path

import numpy as np
import pandas as pd

from config import point_vars

RUN_COLUMNS = [
    f"runs_{side}_{period}_period"
    for side in ("home", "away")
    for period in ("first", "second")
]
CONTEXT_COLUMNS = ("year", "season", "phase", "league", "series_id", "level_id")
HIT_COLUMNS = ["game_id", "batter_id", "game_date", "x_coord", "y_coord", *point_vars]


def check_match_keys(table, matches, name):
    """Check that the export describes exactly the selected game IDs and seasons."""
    keys = ["game_id", "season", "phase"]
    actual = table[keys].drop_duplicates()
    expected = matches[keys].drop_duplicates()
    if not actual.merge(expected, on=keys, how="outer", indicator=True)["_merge"].eq("both").all():
        raise ValueError(f"{name} and game_results disagree on game ID, season or phase.")


def add_canonical_ids(values, mapping):
    return values.map(mapping).combine_first(values)


def event_rows(game, player_ids, extra_hit_stats=()):
    """Return historical runner opportunities and located hitting observations."""
    counts = {game.home: 0, game.away: 0}
    attacks = 0
    hits = []
    for group in game.meta_stats or ():
        if group.get("groupType") != "o":
            continue
        events = group.get("events") or ()
        if not events:
            continue
        first_texts = events[0].get("texts") or ()
        if first_texts and first_texts[0] == "Ly\u00f6ntivuorossa":
            continue
        texts = [
            text for event in events for text in event.get("texts", ())
            if isinstance(text, dict)
        ]
        if group.get("period") in (0, 1) and group.get("team") in counts:
            attacks += 1
            counts[group["team"]] += sum(t.get("type") == "stat" and "runner-at-3" in t for t in texts)

        hit = group.get("hit") or {}
        batter = group.get("batter")
        if batter is None or hit.get("x") is None or hit.get("y") is None:
            continue
        stat_names = (*point_vars, *extra_hit_stats)
        stats = dict.fromkeys(stat_names, 0)
        for t in texts:
            for field in extra_hit_stats:
                stats[field] += int(t.get(field) is not None)
            for field, prefix in (("pointhits", "pointhits"), ("tailhits", "tailhits")):
                value = t.get(field)
                if isinstance(value, int) and value >= 0:
                    col = f"{prefix}_{min(value + 1, 4)}"
                    if col in stats:
                        stats[col] += 1
            value = t.get("pointhitf")
            if isinstance(value, int) and 0 <= value <= 3 and t.get("text") == "paloi":
                col = f"out_{value + 1}"
                if col in stats:
                    stats[col] += 1
        hits.append((game.id, player_ids.get(batter, batter), game.date, hit["x"], hit["y"],
                     *(stats[col] for col in stat_names)))
    runners = tuple(counts[t] if attacks else np.nan for t in (game.home, game.away))
    return runners, hits


def load_ml_season_data(ml_dir, *, extra_hit_stats=()):
    ml_dir = Path(ml_dir)
    data_dir = ml_dir.parent
    matches = pd.read_pickle(ml_dir / "game_results.pickle")
    positions = pd.read_pickle(ml_dir / "game_positions.pickle")
    squads = pd.read_pickle(ml_dir / "starting_squads.pickle")
    teams = pd.read_pickle(ml_dir / "team_id_info.pickle")
    players = pd.read_pickle(ml_dir / "player_id_dict.pickle")
    catalogue = pd.read_pickle(data_dir / "games" / "season_catalogue.pickle")
    catalogue = catalogue[["seasonseries", "year", "name", "series", "level"]].drop_duplicates()
    catalogue = catalogue.rename(columns={
        "seasonseries": "season", "name": "league", "series": "series_id", "level": "level_id",
    })
    matches = matches.merge(catalogue, on="season", how="left", validate="many_to_one")
    if matches[list(CONTEXT_COLUMNS)].isna().any().any() or matches["game_id"].duplicated().any():
        raise ValueError("Missing or duplicate match identities in the ML export.")
    check_match_keys(positions, matches, "game_positions")
    check_match_keys(squads, matches, "starting_squads")
    matches["date"] = pd.to_datetime(matches["date"], utc=True)
    matches["home"] = add_canonical_ids(matches["home_team"], teams)
    matches["away"] = add_canonical_ids(matches["away_team"], teams)

    participants = pd.concat([
        matches[["game_id", "series_id", side]].rename(columns={side: "team_id"})
        for side in ("home", "away")
    ], ignore_index=True)
    if participants.duplicated(["game_id", "team_id"]).any():
        raise ValueError("Team mapping merged two opposing teams.")
    if participants.groupby("team_id")["series_id"].nunique().gt(1).any():
        raise ValueError("Team mapping merged teams from different series.")
    positions["team_id"] = add_canonical_ids(positions["team_id"], teams)
    observed = positions[["game_id", "team_id"]].drop_duplicates()
    expected = participants[["game_id", "team_id"]]
    if not observed.merge(expected, how="outer", indicator=True)["_merge"].eq("both").all():
        raise ValueError("Position records do not match the two canonical teams.")
    if positions.duplicated(["game_id", "team_id", "Position"]).any():
        raise ValueError("Duplicate position records for a match and team.")
    positions = positions.rename(columns={"Position": "base_situation", "percentage": "positions"})
    # Align history to the canonical fixture kickoff on every table.
    positions["date"] = positions["game_id"].map(matches.set_index("game_id")["date"])
    squads["player_id"] = add_canonical_ids(squads["player_id"], players)
    if squads.duplicated(["game_id", "team_role", "att_pos"]).any():
        raise ValueError("Duplicate batting positions in the combined lineups.")
    if squads.duplicated(["game_id", "player_id"]).any():
        raise ValueError("The player mapping merged players within a match.")

    active_player_db = data_dir / "player_stats" / "player_info.pickle"
    player_info = pd.read_pickle(active_player_db if active_player_db.is_file() else ml_dir / "player_stats.pickle")
    player_info = player_info.loc[player_info["match_id"].isin(matches["game_id"])].copy()
    player_info["player_id"] = add_canonical_ids(player_info["player_id"], players)
    fixture_meta = matches.set_index("game_id")
    for col, source in (("series_season_series_id", "season"), ("series_phase_id", "phase"),
                        ("series_series_id", "series_id")):
        mismatch = player_info[col].ne(player_info["match_id"].map(fixture_meta[source]))
        if mismatch.fillna(True).any():
            raise ValueError(f"Player statistics disagree with matches on {col}.")

    details = []
    hits = []
    for (season, phase), fixtures in matches.groupby(["season", "phase"], sort=False):
        path = data_dir / "games" / f"game_info_{season}_{phase}.pickle"
        games = pd.read_pickle(path)
        fixture = fixtures.set_index("game_id")
        if len(games) != len(fixture) or {g.id for g in games} != set(fixture.index):
            raise ValueError(f"Match coverage differs in {path.name}.")
        for game in games:
            row = fixture.loc[game.id]
            if (game.home, game.away, game.result) != (row.home_team, row.away_team, row.game_result):
                raise ValueError(f"Saved game and match table disagree for {game.id}.")
            (home, away), game_hits = event_rows(game, players, extra_hit_stats)
            details.append((game.id, *(getattr(game, col) for col in RUN_COLUMNS),
                            home, away, game.stadium, game.town))
            hits.extend(game_hits)
        del games

    info = pd.DataFrame(details, columns=[
        "game_id", *RUN_COLUMNS, "home_runner_at_3", "away_runner_at_3", "stadium", "town",
    ])
    matches = matches.merge(info, on="game_id", how="left", validate="one_to_one")
    matches = matches.rename(columns={"game_result": "result"})
    hit_stats = pd.DataFrame(hits, columns=[*HIT_COLUMNS, *extra_hit_stats])
    for col in ("x_coord", "y_coord"):
        hit_stats[col] = pd.to_numeric(hit_stats[col], errors="coerce")
    return positions, squads, matches, hit_stats, player_info
