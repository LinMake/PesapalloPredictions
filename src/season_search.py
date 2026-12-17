#%%
# from itertools import count
import argparse
from typing import Optional, Tuple
import os
# current_file_path = os.path.abspath(__file__)
current_file_path = os.path.abspath(__file__)
# Set the working directory to the directory containing the script
# os.chdir(os.path.dirname(current_file_path))
os.chdir(os.path.dirname(current_file_path))
import requests
import json
from game import Game
from team import Team
from help_functions import save_to_pickle, PESISTULOKSET_HEADERS, get_with_retry
from event_handler import get_all_events, event_converter_narrow, get_meta_stats
import pandas as pd
from weather_gathering import get_weather_information_simple
from player_datagathering import update_player_database, get_season_ids
from RE24 import calculate_season_re24, calculate_season_base_positions, calculate_season_game_results, calculate_season_made_runs
from tqdm import tqdm


#%%

"""
TODO load current year team names and ids
TODO Save results in valid form
TODO Figure out how to find all the correct season events 
TODO move another folder
"""

PESISTULOKSET_API_KEY = 'wRX0tTke3DZ8RLKAMntjZ81LwgNQuSN9'


def collect_season_catalogue(save=True):
    """Fetch the Pesistulokset catalogue and return one row per phase group.

    Competition and phase rows are retained when groups have not been published.
    By default the DataFrame is saved as data/games/season_catalogue.pickle.
    """
    url = "https://www.pesistulokset.fi/api/v1/public/series-list"
    try:
        response = get_with_retry(
            url,
            params={"apikey": PESISTULOKSET_API_KEY},
            headers=PESISTULOKSET_HEADERS,
            timeout=30,
        )
    except requests.RequestException:
        raise RuntimeError("Could not connect to the Pesistulokset season catalogue.") from None
    if not response.ok:
        raise RuntimeError(f"Pesistulokset season catalogue returned HTTP {response.status_code}.")

    response.encoding = "utf-8-sig"
    payload = response.json()
    updated = None
    if isinstance(payload, list):
        season_records = payload
    elif isinstance(payload, dict) and "seasons" in payload:
        season_records = payload["seasons"]
        updated = pd.to_datetime(payload.get("updated"), unit="s", utc=True)
    elif isinstance(payload, dict) and "seasonSerieses" in payload:
        season_records = [payload]
    else:
        raise ValueError("Unexpected Pesistulokset season catalogue format.")

    rows = []
    for season_record in season_records:
        season = season_record["season"]
        for entry in season_record["seasonSerieses"]:
            competition = entry["seasonSeries"]
            level = entry.get("level") or {}
            series = entry.get("series") or {}
            region = entry.get("region") or {}
            organizer = entry.get("seriesOrganizer") or {}
            base = {
                "year": season["season"],
                "season": season["id"],
                "seasonseries": competition["id"],
                "name": competition["name"],
                "slug": competition.get("slug"),
                "level": level.get("id", competition.get("level")),
                "level_name": level.get("name"),
                "series": series.get("id", competition.get("series")),
                "series_name": series.get("name"),
                "sport": competition.get("sport"),
                "region_id": region.get("id"),
                "region_name": region.get("name"),
                "organizer_id": organizer.get("id"),
                "organizer_name": organizer.get("name"),
                "season_series_club_ids": entry.get("sportClubs") or [],
                "updated_utc": updated,
            }
            for phase_entry in entry.get("phases") or [{}]:
                phase = phase_entry.get("phase") or {}
                rules = phase.get("serialSystem") or competition.get("serialSystem") or {}
                for group_entry in phase_entry.get("groups") or [{}]:
                    group = group_entry.get("group") or {}
                    rows.append({
                        **base,
                        "phase": phase.get("id"),
                        "phase_name": phase.get("name"),
                        "first_match_date": phase.get("first_match_date"),
                        "last_match_date": phase.get("last_match_date"),
                        "phase_club_ids": phase_entry.get("sportClubs") or [],
                        "group_id": group.get("id"),
                        "group_name": group.get("name"),
                        "group_club_ids": group_entry.get("sportClubs") or [],
                        "is_playoff": group.get("is_playoff"),
                        "show_stats": group.get("show_stats"),
                        "show_result_board": group.get("show_result_board"),
                        "rules_url": rules.get("file"),
                    })

    if not rows:
        raise ValueError("The Pesistulokset season catalogue contains no competitions.")
    catalogue = pd.DataFrame.from_records(rows)
    ids = ["year", "season", "seasonseries", "level", "series", "region_id",
           "organizer_id", "phase", "group_id"]
    catalogue[ids] = catalogue[ids].astype("Int64")
    if save:
        save_to_pickle(catalogue, "games", "season_catalogue.pickle")
    return catalogue


SQUAD_COLUMNS = ["game_id", "team_role", "player_id", "name", "att_pos", "def_pos"]
REFEREE_COLUMNS = ["id", "first_name", "last_name", "city", "referee_role", "game_id"]


def _record(value):
    return value if isinstance(value, dict) else {}


def _records(value):
    return (row for row in value if isinstance(row, dict)) if isinstance(value, list) else ()


def fetch_match_details(game_id: int) -> dict:
    apiKey = "wRX0tTke3DZ8RLKAMntjZ81LwgNQuSN9"
    req = f'https://api.pesistulokset.fi/api/v1/public/match?id={game_id}&apikey={apiKey}'
    response = get_with_retry(req, headers=PESISTULOKSET_HEADERS)
    response.raise_for_status()
    response.encoding = 'utf-8-sig'
    return _record(json.loads(response.text))


def get_additional_match_info(
    game_id: int, *, match_details: Optional[dict] = None
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[int]]:
    """Return referee rows, prize rows, and spectator count for a match."""
    if match_details is None:
        match_details = fetch_match_details(game_id)

    referees = _record(match_details.get("referees"))
    referee_rows = []
    for role in ("PT", "ST"):
        referee = _record(referees.get(role))
        if referee:
            referee_rows.append({**referee, "referee_role": role, "game_id": game_id})
    referees_df = pd.DataFrame(referee_rows)
    referees_df = referees_df.reindex(columns=pd.Index(REFEREE_COLUMNS).union(referees_df.columns, sort=False))

    prizes = _record(match_details.get("prizes"))
    prize_rows = []
    for team in ("home", "away"):
        for award in _records(prizes.get(team)):
            player = _record(award.get("player"))
            prize = _record(award.get("prize"))
            if player.get("id") is not None and prize.get("id") is not None:
                prize_rows.append({
                    "player_id": player["id"],
                    "prize_id": prize["id"],
                    "team_role": team,
                    "game_id": game_id,
                })

    prizes_df = pd.DataFrame(
        prize_rows, columns=["player_id", "prize_id", "team_role", "game_id"]
    )
    spectators = _record(match_details.get("details")).get("spectators")
    return referees_df, prizes_df, spectators



def get_match_squad(game_id: int, *, match_details: Optional[dict] = None) -> pd.DataFrame:
    """Return one row per identified player in the available match lineups."""
    if match_details is None:
        match_details = fetch_match_details(game_id)

    rows = []
    for side in ("home", "away"):
        for player in _records(_record(match_details.get(side)).get("players")):
            player_id = player.get("id")
            if player_id is None:
                continue
            defensive_position = _record(player.get("defensive_position")).get("short_name")
            rows.append((game_id, side, player_id, player.get("name"), player.get("number"), defensive_position))
    squads = pd.DataFrame.from_records(rows, columns=SQUAD_COLUMNS)
    squads["att_pos"] = pd.to_numeric(squads["att_pos"], errors="coerce")
    return squads



def get_season_teams(phase, seasonseries, season, *, fixtures=()):
    """Fill gaps in the regular-season standings with teams from the fixtures."""
    req = f"https://www.pesistulokset.fi/api/v1/result-board?season={season}&seasonSeries={seasonseries}&phase=1"
    response = get_with_retry(req, headers=PESISTULOKSET_HEADERS)
    response.raise_for_status()
    response.encoding = "utf-8-sig"
    boards = _record(_record(response.json()).get("data")).get("result_boards")
    teams_by_id = {}

    def add_team(team):
        team = _record(team)
        team_id = team.get("id")
        if team_id is None:
            return
        saved = teams_by_id.setdefault(team_id, {})
        for key in ("name", "shorthand"):
            if not saved.get(key) and team.get(key):
                saved[key] = team[key]

    for board in _records(boards):
        for row in _records(board.get("resultBoard")):
            add_team(row.get("team"))
    for fixture in fixtures:
        for side in ("home", "away"):
            add_team(fixture.get(side))

    return [Team(team_id, fields.get("name"), fields.get("shorthand")) for team_id, fields in teams_by_id.items()]


WOMEN_2026_PHASE_1 = (1, 2, 1, 2946, 110, False)


def fetch_season_match_list(phase, seasonseries):
    """Fetch the match list shared by the preview and the full collector."""
    url = 'https://api.pesistulokset.fi/api/v1/public/matches-list' 
    params = {
        'seasonSeriesId': seasonseries,
        'phaseId': phase,
        'apikey': PESISTULOKSET_API_KEY,
    }
    response = get_with_retry(url, params=params, headers=PESISTULOKSET_HEADERS, timeout=30)
    if response.status_code != 200:
        raise RuntimeError(f"Pesistulokset match list returned HTTP {response.status_code}.")
    response.encoding = "utf-8-sig"
    return response.json()



def matches_by_id(data):
    matches = {}
    missing_ids = 0
    for phase_data in _records(data):
        for group in _records(phase_data.get("groups")):
            for match in _records(group.get("matches")):
                game_id = match.get("id")
                if game_id is None:
                    missing_ids += 1
                else:
                    matches[game_id] = match
    if missing_ids:
        print(f"Skipped {missing_ids} fixture records without an ID.")
    return matches


def test_women_2026_phase_1(limit=5):
    """Preview 2026 Naisten Superpesis regular-season fixtures."""
    _, _, phase, seasonseries, _, _ = WOMEN_2026_PHASE_1
    fixtures = matches_by_id(fetch_season_match_list(phase, seasonseries))
    if not fixtures:
        raise ValueError("No fixtures were returned for 2026 Naisten Superpesis phase 1.")
    preview = pd.DataFrame([
        {
            "game_id": match["id"],
            "date": match.get("date"),
            "home": (match.get("home") or {}).get("name"),
            "away": (match.get("away") or {}).get("name"),
            "completed": match.get("result") is not None and not match.get("canceled", False),
        }
        for match in fixtures.values()
    ]).sort_values(["date", "game_id"])
    print(f"2026 Naisten Superpesis regular season: {len(preview)} fixtures, "
          f"{preview['completed'].sum()} with results.")
    print(preview.head(limit).to_string(index=False))
    return preview.reset_index(drop=True)



def has_match_result(game):
    """Check that the fixture has a result and was not canceled."""
    result = _record(game.get("result"))
    return not game.get("canceled", False) and (
        result.get("periods_home") is not None or result.get("periods_away") is not None
    )


def save_season_additional_match_info(
    seasonseries, phase, season_referees, season_prizes, season_spectators
):
    referee_data = (
        pd.concat(season_referees, ignore_index=True)
        if season_referees else pd.DataFrame(columns=REFEREE_COLUMNS)
    )
    prize_data = (
        pd.concat(season_prizes, ignore_index=True)
        if season_prizes else pd.DataFrame(columns=["player_id", "prize_id", "team_role", "game_id"])
    )
    spectator_data = pd.DataFrame(season_spectators, columns=["game_id", "spectators"])
    save_to_pickle(referee_data, "games", f"referees_{seasonseries}_{phase}.pickle")
    save_to_pickle(prize_data, "games", f"prizes_{seasonseries}_{phase}.pickle")
    save_to_pickle(spectator_data, "games", f"spectators_{seasonseries}_{phase}.pickle")


def season_search_additional_match_info(
    level, series, phase, seasonseries, season, update_player_db=False
):
    """Backfill referees, prizes, and spectators using the same season tuple."""
    season_referees = []
    season_prizes = []
    season_spectators = []

    print(f"Collecting additional match info for season {season}, phase {phase}!")
    data = fetch_season_match_list(phase, seasonseries)
    games = matches_by_id(data).values()
    for game in tqdm(games, desc="Collecting additional match info", unit="game"):
        if not has_match_result(game):
            continue
        game_id = game["id"]
        referees, prizes, spectators = get_additional_match_info(game_id)
        season_referees.append(referees)
        season_prizes.append(prizes)
        season_spectators.append({"game_id": game_id, "spectators": spectators})

    save_season_additional_match_info(
        seasonseries, phase, season_referees, season_prizes, season_spectators
    )
    print(f"Saved additional match info for {len(season_spectators)} matches.")



def season_search(level, series, phase, seasonseries, season, update_player_db=True):
    """Collect and save season data while retaining matches with optional fields missing."""
    print(f"Collecting season {seasonseries}, phase {phase}!")
    fixtures = matches_by_id(fetch_season_match_list(phase, seasonseries))
    if not fixtures:
        print(f"No fixtures returned for season {seasonseries}, phase {phase}. Existing files were kept.")
        return

    if update_player_db:
        season_player_ids = get_season_ids(seasonSeries=seasonseries, phace=phase)
        for player_id in tqdm(season_player_ids, desc="Updating player database", unit="player"):
            update_player_database(player_id)

    games, all_season_events, meta_stats = [], [], []
    season_squads, season_referees, season_prizes, season_spectators = [], [], [], []
    gaps = dict(stadium=0, lineups=0, weather=0, events=0)
    for game_id, game in tqdm(fixtures.items(), desc="Collecting match data", unit="game"):
        if not has_match_result(game):
            continue
        home = _record(game.get("home")).get("id")
        away = _record(game.get("away")).get("id")
        date = game.get("date")
        result = _record(game.get("result"))
        periods_home = pd.to_numeric(result.get("periods_home"), errors="coerce")
        periods_away = pd.to_numeric(result.get("periods_away"), errors="coerce")
        if home is None or away is None or not isinstance(date, str) or pd.isna(pd.to_datetime(date, errors="coerce", utc=True)):
            print(f"Skipping match {game_id}: missing a team ID or a valid match date.")
            continue
        if pd.isna(periods_home) or pd.isna(periods_away):
            print(f"Skipping match {game_id}: missing a valid period result.")
            continue

        details = fetch_match_details(game_id)
        listed_stadium = _record(game.get("stadium"))
        detailed_stadium = _record(details.get("stadium"))
        stadium = listed_stadium.get("name") or detailed_stadium.get("name")
        address = listed_stadium.get("address") or detailed_stadium.get("address")
        town = convert_address_to_town(address)
        squad = get_match_squad(game_id, match_details=details)
        weather_obs = get_weather_information_simple(game_id, match_details=details)
        referees, prizes, spectators = get_additional_match_info(game_id, match_details=details)
        game_meta = get_meta_stats(game_id)
        events = get_all_events(game_id, match_events=game_meta)
        home_squad = squad.loc[squad["team_role"].eq("home")]
        away_squad = squad.loc[squad["team_role"].eq("away")]

        gaps["stadium"] += int(not stadium)
        gaps["lineups"] += int(home_squad.empty or away_squad.empty)
        gaps["weather"] += int(not weather_obs)
        gaps["events"] += int(not game_meta)
        runs = [
            pd.to_numeric(result.get(f"runs_{side}_{period}"), errors="coerce")
            if period in ("first_period", "second_period") else result.get(f"runs_{side}_{period}")
            for period in ("first_period", "second_period", "super_inning", "scoring_contest")
            for side in ("home", "away")
        ]
        games.append(Game(
            game_id, home, away, *runs, int(periods_home > periods_away),
            home_squad, away_squad, stadium, town, date, weather_obs, events, game_meta,
        ))
        meta_stats.append(events)
        all_season_events.append(event_converter_narrow(events))
        season_squads.append(squad)
        season_referees.append(referees)
        season_prizes.append(prizes)
        season_spectators.append({"game_id": game_id, "spectators": spectators})

    if not games:
        print(f"No usable completed matches for season {seasonseries}, phase {phase}. Existing files were kept.")
        return

    teams = get_season_teams(phase, seasonseries, season, fixtures=fixtures.values())
    suffix = f"{seasonseries}_{phase}.pickle"
    save_to_pickle(games, "games", f"game_info_{suffix}")
    save_to_pickle(meta_stats, "meta", f"meta_stats_{suffix}")
    save_to_pickle(teams, "teams", f"teams_info_{suffix}")
    save_to_pickle(all_season_events, "events", f"all_season_events_{suffix}")
    save_to_pickle(pd.concat(season_squads, ignore_index=True), "games", f"starting_squads_{suffix}")
    save_season_additional_match_info(seasonseries, phase, season_referees, season_prizes, season_spectators)
    calculate_season_base_positions(season=seasonseries, phase=phase)
    calculate_season_game_results(seasonseries, phase)
    print(f"Saved {len(games)} matches for season {seasonseries}, phase {phase}.")
    for field, count in gaps.items():
        if count:
            print(f"  Missing {field}: {count} match(es).")


def convert_address_to_town(address):
    parts = address.split() if isinstance(address, str) else []
    return parts[-1] if parts else None


#%%

# Pesistulokset season catalogue, 2005-2026 with 2024 excluded.
# Tuple order: level, series, phase, seasonseries, season, update_player_db.

seasons = [
    # Naisten Superpesis
    #(1, 2, 1, 2946, 110, True),  # 2026 regular season
    #(1, 2, 2, 2946, 110, True),  # 2026 playoffs
    #(1, 2, 1, 1956, 109, True),  # 2025 regular season
    #(1, 2, 2, 1956, 109, True),  # 2025 playoffs
    #(1, 2, 1, 917, 34, True),  # 2023 regular season
    #(1, 2, 2, 917, 34, True),  # 2023 playoffs
    #(1, 2, 1, 348, 33, True),  # 2022 regular season
    #(1, 2, 2, 348, 33, True),  # 2022 playoffs
    #(1, 2, 1, 209, 32, True),  # 2021 regular season
    #(1, 2, 2, 209, 32, True),  # 2021 playoffs
    #(1, 2, 1, 327, 31, True),  # 2020 regular season
    #(1, 2, 2, 327, 31, True),  # 2020 playoffs
    #(1, 2, 1, 194, 30, True),  # 2019 regular season
    #(1, 2, 2, 194, 30, True),  # 2019 playoffs
    #(1, 2, 1, 183, 29, True),  # 2018 regular season
    #(1, 2, 2, 183, 29, True),  # 2018 playoffs
    #(1, 2, 1, 175, 28, True),  # 2017 regular season
    #(1, 2, 2, 175, 28, True),  # 2017 playoffs
    #(1, 2, 1, 166, 27, True),  # 2016 regular season
    #(1, 2, 2, 166, 27, True),  # 2016 playoffs
    #(1, 2, 1, 157, 26, True),  # 2015 regular season
    #(1, 2, 2, 157, 26, True),  # 2015 playoffs
    #(1, 2, 1, 148, 25, True),  # 2014 regular season
    #(1, 2, 2, 148, 25, True),  # 2014 playoffs
    #(1, 2, 1, 137, 24, True),  # 2013 regular season
    #(1, 2, 2, 137, 24, True),  # 2013 playoffs
    #(1, 2, 1, 128, 23, True),  # 2012 regular season
    #(1, 2, 2, 128, 23, True),  # 2012 playoffs
    #(1, 2, 1, 121, 22, True),  # 2011 regular season
    #(1, 2, 2, 121, 22, True),  # 2011 playoffs
    #(1, 2, 1, 112, 20, True),  # 2010 regular season
    #(1, 2, 2, 112, 20, True),  # 2010 playoffs
    #(1, 2, 1, 106, 21, True),  # 2009 regular season
    #(1, 2, 2, 106, 21, True),  # 2009 playoffs
    #(1, 2, 1, 96, 19, True),  # 2008 regular season
    #(1, 2, 2, 96, 19, True),  # 2008 playoffs
    #(1, 2, 1, 89, 18, True),  # 2007 regular season
    #(1, 2, 2, 89, 18, True),  # 2007 playoffs
    #(1, 2, 1, 79, 17, True),  # 2006 regular season
    #(1, 2, 2, 79, 17, True),  # 2006 playoffs
    #(1, 2, 1, 70, 15, True),  # 2005 regular season
    #(1, 2, 2, 70, 15, True),  # 2005 playoffs

    # Miesten Ykköspesis
    #(2, 1, 1, 2954, 110, True),  # 2026 regular season
    #(2, 1, 2, 2954, 110, True),  # 2026 playoffs
    #(2, 1, 1, 1959, 109, True),  # 2025 regular season
    #(2, 1, 2, 1959, 109, True),  # 2025 playoffs
    #(2, 1, 1, 925, 34, True),  # 2023 regular season
    #(2, 1, 2, 925, 34, True),  # 2023 playoffs
    #(2, 1, 1, 349, 33, True),  # 2022 regular season
    #(2, 1, 2, 349, 33, True),  # 2022 playoffs
    (2, 1, 1, 212, 32, True),  # 2021 regular season
    (2, 1, 2, 212, 32, True),  # 2021 playoffs
    (2, 1, 1, 325, 31, True),  # 2020 regular season
    (2, 1, 2, 325, 31, True),  # 2020 playoffs
    (2, 1, 1, 197, 30, True),  # 2019 regular season
    (2, 1, 2, 197, 30, True),  # 2019 playoffs
    (2, 1, 1, 187, 29, True),  # 2018 regular season
    (2, 1, 2, 187, 29, True),  # 2018 playoffs
    (2, 1, 1, 176, 28, True),  # 2017 regular season
    (2, 1, 2, 176, 28, True),  # 2017 playoffs
    (2, 1, 1, 167, 27, True),  # 2016 regular season
    (2, 1, 2, 167, 27, True),  # 2016 playoffs
    (2, 1, 1, 158, 26, True),  # 2015 regular season
    (2, 1, 2, 158, 26, True),  # 2015 playoffs
    (2, 1, 1, 149, 25, True),  # 2014 regular season
    (2, 1, 2, 149, 25, True),  # 2014 playoffs
    (2, 1, 1, 140, 24, True),  # 2013 regular season
    (2, 1, 2, 140, 24, True),  # 2013 playoffs
    (2, 1, 1, 130, 23, True),  # 2012 regular season
    (2, 1, 2, 130, 23, True),  # 2012 playoffs
    (2, 1, 1, 123, 22, True),  # 2011 regular season
    (2, 1, 2, 123, 22, True),  # 2011 playoffs
    (2, 1, 1, 113, 20, True),  # 2010 regular season
    (2, 1, 2, 113, 20, True),  # 2010 playoffs
    (2, 1, 1, 108, 21, True),  # 2009 regular season
    (2, 1, 2, 108, 21, True),  # 2009 playoffs
    (2, 1, 1, 97, 19, True),  # 2008 regular season
    (2, 1, 2, 97, 19, True),  # 2008 playoffs
    (2, 1, 1, 88, 18, True),  # 2007 regular season
    (2, 1, 2, 88, 18, True),  # 2007 playoffs
    (2, 1, 1, 80, 17, True),  # 2006 regular season
    (2, 1, 2, 80, 17, True),  # 2006 playoffs
    (2, 1, 1, 73, 15, True),  # 2005 regular season
    (2, 1, 2, 73, 15, True),  # 2005 playoffs

    # Naisten Ykköspesis
    (2, 2, 1, 2955, 110, True),  # 2026 regular season
    (2, 2, 2, 2955, 110, True),  # 2026 playoffs
    (2, 2, 1, 1960, 109, True),  # 2025 regular season
    (2, 2, 2, 1960, 109, True),  # 2025 playoffs
    (2, 2, 1, 926, 34, True),  # 2023 regular season
    (2, 2, 2, 926, 34, True),  # 2023 playoffs
    (2, 2, 1, 350, 33, True),  # 2022 regular season
    (2, 2, 2, 350, 33, True),  # 2022 playoffs
    (2, 2, 1, 213, 32, True),  # 2021 regular season
    (2, 2, 2, 213, 32, True),  # 2021 playoffs
    (2, 2, 1, 328, 31, True),  # 2020 regular season
    (2, 2, 2, 328, 31, True),  # 2020 playoffs
    (2, 2, 1, 198, 30, True),  # 2019 regular season
    (2, 2, 2, 198, 30, True),  # 2019 playoffs
    (2, 2, 1, 189, 29, True),  # 2018 regular season
    (2, 2, 2, 189, 29, True),  # 2018 playoffs
    (2, 2, 1, 179, 28, True),  # 2017 regular season
    (2, 2, 1, 170, 27, True),  # 2016 regular season
    (2, 2, 2, 170, 27, True),  # 2016 playoffs
    (2, 2, 1, 161, 26, True),  # 2015 regular season
    (2, 2, 1, 150, 25, True),  # 2014 regular season
    (2, 2, 2, 150, 25, True),  # 2014 playoffs
    (2, 2, 1, 139, 24, True),  # 2013 regular season
    (2, 2, 2, 139, 24, True),  # 2013 playoffs
    (2, 2, 1, 133, 23, True),  # 2012 regular season
    (2, 2, 2, 133, 23, True),  # 2012 playoffs
    (2, 2, 1, 122, 22, True),  # 2011 regular season
    (2, 2, 2, 122, 22, True),  # 2011 playoffs
    (2, 2, 1, 115, 20, True),  # 2010 regular season
    (2, 2, 2, 115, 20, True),  # 2010 playoffs
    (2, 2, 1, 107, 21, True),  # 2009 regular season
    (2, 2, 2, 107, 21, True),  # 2009 playoffs
    (2, 2, 1, 103, 19, True),  # 2008 regular season
    (2, 2, 2, 103, 19, True),  # 2008 playoffs
    (2, 2, 1, 90, 18, True),  # 2007 regular season
    (2, 2, 2, 90, 18, True),  # 2007 playoffs
    (2, 2, 1, 81, 17, True),  # 2006 regular season
    (2, 2, 1, 74, 15, True),  # 2005 regular season
]





# %%

# Miesten Talvisuper (2024-2026)
# The competition started in the 2024 season.
# Tuple order: level, series, phase, seasonseries, season, update_player_db.
seasons = [
    (26, 1, 14, 2963, 110, True),  # 2026 group stage
    (26, 1, 2, 2963, 110, True),   # 2026 playoffs
    (26, 1, 14, 1957, 109, True),  # 2025 group stage
    (26, 1, 2, 1957, 109, True),   # 2025 playoffs
    (26, 1, 14, 1299, 108, True),  # 2024 group stage
    (26, 1, 2, 1299, 108, True),   # 2024 playoffs
]



# %%
# Miesten Superpesis 2024
# Tuple order: level, series, phase, seasonseries, season, update_player_db.
seasons = [
    (1, 1, 1, 1292, 108, True),  # Alkusarja and both continuation groups
    (1, 1, 2, 1292, 108, True),  # Ylemmät pudotuspelit
    (1, 1, 3, 1292, 108, True),  # Alemmat pudotuspelit and Superpesis-karsinta
]


# %%
# Additional match info backfill for archived and previously configured seasons.
# Entries group (season series ID, season ID, phases) by (level, series).
ADDITIONAL_MATCH_INFO_SEASONS = {
    (1, 1): [  # Miesten Superpesis
        (2945, 110, (1, 2)),  # 2026
        (1955, 109, (1, 2)),  # 2025
        (1292, 108, (1, 2, 3)),  # 2024
        (916, 34, (1, 2)),  # 2023
        (347, 33, (1, 2)),  # 2022
        (208, 32, (1, 2)),  # 2021
        (324, 31, (1, 2)),  # 2020
        (193, 30, (1, 2)),  # 2019
        (182, 29, (1, 2)),  # 2018
        (174, 28, (1, 2)),  # 2017
        (165, 27, (1, 2)),  # 2016
        (156, 26, (1,)),  # 2015
        (147, 25, (1, 2)),  # 2014
        (136, 24, (1, 2)),  # 2013
        (127, 23, (1, 2)),  # 2012
        (119, 22, (1, 2)),  # 2011
        (111, 20, (1, 2)),  # 2010
        (105, 21, (1, 2)),  # 2009
        (94, 19, (1, 2)),  # 2008
        (87, 18, (1, 2)),  # 2007
        (78, 17, (1, 2)),  # 2006
        (71, 15, (1, 2)),  # 2005
    ],
    (1, 2): [  # Naisten Superpesis
        (2946, 110, (1, 2)),  # 2026
        (1956, 109, (1, 2)),  # 2025
        (1293, 108, (1, 2, 3)),  # 2024
        (917, 34, (1, 2)),  # 2023
        (348, 33, (1, 2)),  # 2022
        (209, 32, (1, 2)),  # 2021
        (327, 31, (1, 2)),  # 2020
        (194, 30, (1, 2)),  # 2019
        (183, 29, (1, 2)),  # 2018
        (175, 28, (1, 2)),  # 2017
        (166, 27, (1, 2)),  # 2016
        (157, 26, (1, 2)),  # 2015
        (148, 25, (1, 2)),  # 2014
        (137, 24, (1, 2)),  # 2013
        (128, 23, (1, 2)),  # 2012
        (121, 22, (1, 2)),  # 2011
        (112, 20, (1, 2)),  # 2010
        (106, 21, (1, 2)),  # 2009
        (96, 19, (1, 2)),  # 2008
        (89, 18, (1, 2)),  # 2007
        (79, 17, (1, 2)),  # 2006
        (70, 15, (1, 2)),  # 2005
    ],
    (2, 1): [  # Miesten Ykköspesis
        (2954, 110, (1, 2)),  # 2026
        (1959, 109, (1, 2)),  # 2025
        (1294, 108, (1, 2, 3)),  # 2024
        (925, 34, (1, 2)),  # 2023
        (349, 33, (1, 2)),  # 2022
        (212, 32, (1, 2)),  # 2021
        (325, 31, (1, 2)),  # 2020
        (197, 30, (1, 2)),  # 2019
        (187, 29, (1, 2)),  # 2018
        (176, 28, (1, 2)),  # 2017
        (167, 27, (1, 2)),  # 2016
        (158, 26, (1, 2)),  # 2015
        (149, 25, (1, 2)),  # 2014
        (140, 24, (1, 2)),  # 2013
        (130, 23, (1, 2)),  # 2012
        (123, 22, (1, 2)),  # 2011
        (113, 20, (1, 2)),  # 2010
        (108, 21, (1, 2)),  # 2009
        (97, 19, (1, 2)),  # 2008
        (88, 18, (1, 2)),  # 2007
        (80, 17, (1, 2)),  # 2006
        (73, 15, (1, 2)),  # 2005
    ],
    (2, 2): [  # Naisten Ykköspesis
        (2955, 110, (1, 2)),  # 2026
        (1960, 109, (1, 2)),  # 2025
        (1295, 108, (1, 2, 3)),  # 2024
        (926, 34, (1, 2)),  # 2023
        (350, 33, (1, 2)),  # 2022
        (213, 32, (1, 2)),  # 2021
        (328, 31, (1, 2)),  # 2020
        (198, 30, (1, 2)),  # 2019
        (189, 29, (1, 2)),  # 2018
        (179, 28, (1,)),  # 2017
        (170, 27, (1, 2)),  # 2016
        (161, 26, (1,)),  # 2015
        (150, 25, (1, 2)),  # 2014
        (139, 24, (1, 2)),  # 2013
        (133, 23, (1, 2)),  # 2012
        (122, 22, (1, 2)),  # 2011
        (115, 20, (1, 2)),  # 2010
        (107, 21, (1, 2)),  # 2009
        (103, 19, (1, 2)),  # 2008
        (90, 18, (1, 2)),  # 2007
        (81, 17, (1,)),  # 2006
        (74, 15, (1,)),  # 2005
    ],
    (26, 1): [  # Miesten Talvisuper
        (2963, 110, (2, 14)),  # 2026
        (1957, 109, (2, 14)),  # 2025
        (1299, 108, (2, 14)),  # 2024
    ],
}

def season_search_all_additional_match_info(*, overwrite=False):
    """Backfill the three match metadata files for every configured season phase."""
    games_folder = os.path.join(os.path.dirname(current_file_path), "..", "data", "games")
    for (level, series), seasons in ADDITIONAL_MATCH_INFO_SEASONS.items():
        for seasonseries, season, phases in seasons:
            for phase in phases:
                output_files = [
                    os.path.join(games_folder, f"{dataset}_{seasonseries}_{phase}.pickle")
                    for dataset in ("referees", "prizes", "spectators")
                ]
                if not overwrite and all(os.path.isfile(path) for path in output_files):
                    continue
                print(f"Season series {seasonseries}, phase {phase}")
                season_search_additional_match_info(level, series, phase, seasonseries, season)

#


#%%
# Naisten Ykköspesis backfill for missing match exports.
# Tuple order: level, series, phase, seasonseries, season, update_player_db.
seasons = [
    (2, 2, 1, 115, 20, True),  # 2010 regular season
    (2, 2, 2, 115, 20, True),  # 2010 upper playoffs
    (2, 2, 1, 107, 21, True),  # 2009 regular season
    (2, 2, 2, 107, 21, True),  # 2009 upper playoffs
    (2, 2, 1, 103, 19, True),  # 2008 regular season
    (2, 2, 2, 103, 19, True),  # 2008 upper playoffs
    (2, 2, 1, 90, 18, True),  # 2007 regular season
    (2, 2, 2, 90, 18, True),  # 2007 upper playoffs
    (2, 2, 1, 81, 17, True),  # 2006 regular season
    (2, 2, 1, 74, 15, True),  # 2005 regular season
]

if __name__ == "__main__":
    games_folder = os.path.join(os.path.dirname(current_file_path), "..", "data", "games")
    for season in seasons:
        _, _, phase, seasonseries, _, _ = season
        exports = ("game_info", "starting_squads", "game_positions", "game_results")
        if all(os.path.isfile(os.path.join(games_folder, f"{name}_{seasonseries}_{phase}.pickle"))
               for name in exports):
            print(f"Skipping season series {seasonseries}, phase {phase}: match exports already exist.")
            continue
        season_search(*season)

# %%
