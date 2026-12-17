#%%
import tensorflow as tf
from tensorflow.keras import layers, Model # type: ignore
from sklearn.preprocessing import OneHotEncoder
import pickle
import numpy as np
import pandas as pd
from player_datagathering import update_pd_player_ids, update_player_id, collect_season_trohies
import os
import matplotlib.pyplot as plt
from RE24 import get_re24_stats, get_re24_batter_stats
from tqdm import tqdm
from help_functions import save_to_pickle, PESISTULOKSET_HEADERS, get_with_retry
import json
# Get the directory of the current script
script_directory = os.path.dirname(os.path.abspath(__file__))
data_directory = os.path.join(script_directory, "..", "data")



##########################################################################
# HOW TO IMPROVE
# - improve player stats
#   - player age --> experience (number of games)
#   - player awards (palkititut)
#   - tehdyt virheet...
#   - syöttäjän made runs against 
# - moving average / 
# - A. Consistency Metric (mean AND variance)
# Under performing / Over performing
# Experience score (Awards + ITÄ-LÄNSI ETC), categorize (rookie/experience/)
# PRIZES
# https://api.pesistulokset.fi/api/v1/public/match?id=11775&apikey=wRX0tTke3DZ8RLKAMntjZ81LwgNQuSN9
# SAME AS match squads?
# SAME STATS FOR BATTER AND PITCHER! 
#   - maybe shorter sample for pitcher? (also )

# Team features: number of games recently (recovery) - no apparent affection
# normalize player stats relative to league averages?
# Team run differential × ballpark factor

# TODO EVERY SEASON TEAM HAS DIFFERENT NUMBER: UPDATE ALL TEAM ID's to newest one
# Basically same what has been done to the players...

#%%
def get_team_name(team_id):
    '''Get team name using requests'''
    url = 'https://api.pesistulokset.fi/api/v1/public/teams-other-seasons'
    params = {
        'team': team_id,
        'apikey': 'wRX0tTke3DZ8RLKAMntjZ81LwgNQuSN9'

    }
    team_name = None
    response = get_with_retry(url, params=params, headers=PESISTULOKSET_HEADERS)
    response.encoding = 'utf-8-sig' 
    data = json.loads(response.text)
    for dat in data:
        if dat['team']['id'] == team_id:
            team_name = dat['team']['name']
            return team_name
    return team_name

def get_player_stats():
    file_name = "../data/player_stats/player_info.pickle"
    with open(file_name, 'rb') as f:
        player_stats = pickle.load(f)
        player_stats['match_date'] = pd.to_datetime(player_stats['match_date'])
        player_stats = update_pd_player_ids(player_stats)
    player_stats["season"] = player_stats["series_season_series_id"]
    player_stats["phase"] = player_stats["series_phase_id"]
    return player_stats




def get_season_game_results(season, phase = None):
    file_name = os.path.join(data_directory, "games", f"game_results_{season}_{phase}.pickle")
    with open(file_name, 'rb') as f:
        game_results = pickle.load(f)
        game_results_pd = pd.DataFrame(game_results, 
                                columns=['game_id', 'date', 'home_team',
                                'away_team', 'game_result'])
        game_results_pd['date'] = pd.to_datetime(game_results_pd['date']).dt.tz_localize(None)
    game_results_pd["season"] = season
    game_results_pd["phase"] = phase
    return game_results_pd



def get_season_starting_squads(season, phase):  
    file_name = os.path.join(data_directory, "games", f"starting_squads_{season}_{phase}.pickle")
    with open(file_name, 'rb') as f:
        starting_squads = pickle.load(f)
    starting_squads["season"] = season
    starting_squads["phase"] = phase
    return starting_squads

def get_season_game_positions(season, phase):
    file_name = os.path.join(data_directory, "games", f"game_positions_{season}_{phase}.pickle")
    with open(file_name, 'rb') as f:
        game_positions = pickle.load(f)
    game_positions["season"] = season
    game_positions["phase"] = phase
    return game_positions

def get_season_games(season,phase):
    file_path = os.path.join(data_directory, "games", f"game_info_{season}_{phase}.pickle")
    with open(file_path, 'rb') as f:
        game_stats = pickle.load(f)
    for game in game_stats:
        game.season = season
        game.phase = phase
    return game_stats


def sort_pd_by_array(df, array):
    '''very custom '''
    # Create a custom sorting order using Categorical
    df['player_id'] = pd.Categorical(
        df['player_id'],
        categories=array,
        ordered=True
    )
    sorted_df = df.sort_values(by='player_id')

    return(sorted_df)

def fix_nan_array(array):
    for idx, x in enumerate(array):
        if np.isnan(x):
            array[idx] = idx
        if np.sum(array == x) > 1:
            array[idx] = idx
    return array

# Do this at some point
#collect_season_trophies(player_id_dict.values())
#%%
season_ids = [
    # Miesten Superpesis
    2945, 1955, 1292, 916, 347, 208, 324, 193, 182, 174, 165,
    147, 136, 127, 119, 111, 105, 94, 87, 78, 71,

    # Naisten Superpesis
    2946, 1956, 1293, 917, 348, 209, 327, 194, 183, 175, 166,
    157, 148, 137, 128, 121, 112, 106, 96, 89, 79, 70,

    # Miesten Ykköspesis
    2954, 1959, 1294, 925, 349, 212, 325, 197, 187, 176, 167,
    158, 149, 140, 130, 123, 113, 108, 97, 88, 80, 73,

    # Naisten Ykköspesis (2026, 2025, 2023, 2022)
    2955, 1960, 926, 350
]

# The 2024 summer leagues also have lower playoffs in phase 3.
summer_phases_by_season = {
    1292: (1, 2, 3),  # Miesten Superpesis
    1293: (1, 2, 3),  # Naisten Superpesis
    1294: (1, 2, 3),  # Miesten Ykkospesis
}

# Miesten Talvisuper (2026, 2025, 2024). Phase 14 is Alkulohkot.
talvisuper_season_ids = [2963, 1957, 1299]
all_game_stats = []


def load_season_exports(season, phase):
    return (
        get_season_games(season, phase),
        get_season_starting_squads(season, phase),
        get_season_game_positions(season, phase),
        get_season_game_results(season, phase),
    )


summer_exports = []
for season in season_ids:
    for phase in summer_phases_by_season.get(season, (1, 2)):
        print(f"Summer season series {season}, phase {phase}")
        summer_exports.append(load_season_exports(season, phase))

talvisuper_exports = []
for season in talvisuper_season_ids:
    for phase in (14, 2):
        print(f"Miesten Talvisuper season series {season}, phase {phase}")
        talvisuper_exports.append(load_season_exports(season, phase))

combined_exports = summer_exports + talvisuper_exports
all_game_stats.extend(game for games, _, _, _ in combined_exports for game in games)
all_starting_squads = pd.concat([squads for _, squads, _, _ in combined_exports], ignore_index=True)
all_game_positions = pd.concat([positions for _, _, positions, _ in combined_exports], ignore_index=True)
all_game_results = pd.concat([results for _, _, _, results in combined_exports], ignore_index=True)
del combined_exports, summer_exports, talvisuper_exports


def match_team_ids(matches):
    return set(matches["home_team"].dropna()) | set(matches["away_team"].dropna())


is_talvisuper = all_game_results["season"].isin(talvisuper_season_ids)
talvisuper_team_ids = match_team_ids(all_game_results.loc[is_talvisuper])
talvisuper_only_team_ids = talvisuper_team_ids - match_team_ids(all_game_results.loc[~is_talvisuper])

#%%
# The result is five separate DataFrames, one for each data type, containing data across all seasons
# Update player_ids most comprehensive way
all_ids = np.unique(np.concatenate([
    all_starting_squads['player_id']
]))
player_id_dict = {
    id: update_player_id(id) for id in tqdm(all_ids, desc="Processing Player IDs")
}
all_starting_squads['player_id'] = all_starting_squads['player_id'].map(player_id_dict)


unique_teams = pd.concat([
    all_game_positions['team_id']
]).unique()
#%%

team_id_dict = {}
for team_id in tqdm(unique_teams, desc="Processing Team IDs"):
    team_name = get_team_name(team_id)
    if not team_name:
        raise ValueError(f"No team name found for team ID {team_id}.")
    if not team_name in team_id_dict:
        team_id_dict[team_name] = [team_id]
    elif not team_id in team_id_dict[team_name]:
        team_id_dict[team_name].append(team_id)
    else:
        pass

#%%
# Use the original player pickle, where home_id and away_id are raw team IDs.
player_stats = pd.read_pickle(os.path.join(data_directory, "player_stats", "player_info.pickle"))

matches = player_stats.loc[
    player_stats["series_series_id"].isin([1, 2])
    & player_stats["series_level_id"].isin([1, 2]),
    ["home_id", "away_id", "series_series_id"],
].drop_duplicates()

team_ids_by_series = {
    series_id: set(rows["home_id"].dropna()) | set(rows["away_id"].dropna())
    for series_id, rows in matches.groupby("series_series_id")
}
team_ids_by_series[1].update(talvisuper_team_ids)

original_ids = {team_id for ids in team_id_dict.values() for team_id in ids}
men = team_ids_by_series[1]
women = team_ids_by_series[2]
unclassified = original_ids - (men | women)
ambiguous = original_ids & men & women
if unclassified or ambiguous:
    raise ValueError(f"Unknown team IDs: {unclassified}. Ambiguous IDs: {ambiguous}.")

# Keys are now (series_id, team_name).
split_teams = {}
for name, team_ids in team_id_dict.items():
    for series_id, allowed_ids in team_ids_by_series.items():
        selected_ids = [team_id for team_id in team_ids if team_id in allowed_ids]
        if selected_ids:
            split_teams[(series_id, name)] = selected_ids

aliases = [
    (1, "Kiteen Pallo", "Kiteen Pallo -90"),
    (1, "Puna-Mustat, Helsinki", "PunaMustat"),
    (2, "Manse PP, Tampere", "Mansen Räpsä, Hämeenkyrö/Tampere"),
    (2, "Fera, Rauma", "Rauman Lukko"),
    (2, "Roihuttaret, Helsinki", "Roihu, Helsinki"),
    (2, "Pöytyän Urheilijat Pesäpallo", "Pöytyän Urheilijat"),
    (2, "Pattijoen Urheilijat Naiset, Raahe", "Pattijoen Urheilijat, Raahe"),
    (2, "Lavepesis, Lappajärvi", "Lappajärven Veikot"),
    (2, "Pesäkarhut-Akatemia, Pori", "Pesäkarhut Akatemia, Pori"),
    (2, "Jokilaakson Pesäkuula, Ylivieska", "Jokilaakson PesäKuula, Ylivieska"),
]

for series_id, current_name, old_name in aliases:
    split_teams[(series_id, current_name)] += split_teams.pop((series_id, old_name))

# Move the historical women's first team to Jussittaret.
# The women's Ykköspesis team keeps its own Maila-Jussit entry.
maila_jussit = (2, "Seinäjoen Maila-Jussit")
jussittaret = (2, "Jussittaret, Seinäjoki")
first_team_ids = {8799, 5442, 4822, 5095, 3532, 3319, 3118, 2945, 2753}

split_teams[jussittaret] += [
    team_id for team_id in split_teams[maila_jussit] if team_id in first_team_ids
]
split_teams[maila_jussit] = [
    team_id for team_id in split_teams[maila_jussit] if team_id not in first_team_ids
]

merged_ids = []
for (series_id, name), team_ids in split_teams.items():
    if not set(team_ids) <= team_ids_by_series[series_id]:
        raise ValueError(f"Team IDs assigned to the wrong series: {name}")
    merged_ids.extend(team_ids)

if len(merged_ids) != len(original_ids) or set(merged_ids) != original_ids:
    raise ValueError("The team mappings contain missing or duplicate IDs.")

team_id_dict = split_teams

#%%
team_id_info = {}
for values in team_id_dict.values():
    # Keep the existing summer canonical ID for clubs with both types of matches.
    canonical_id = next(
        (team_id for team_id in reversed(values) if team_id not in talvisuper_only_team_ids),
        values[-1],
    )
    for value in values:
        team_id_info[value] = canonical_id

#%%
all_game_positions['team_id'] = all_game_positions['team_id'].map(team_id_info)
#%%
# Save all results to ml folder
chunk_size = 1000

for part_number, start in enumerate(range(0, len(all_game_stats), chunk_size), start=1):
    chunk = all_game_stats[start:start + chunk_size]
    save_to_pickle(chunk, "ml", f"game_stats_part_{part_number:04d}.pickle")
#%%
save_to_pickle(all_starting_squads, "ml", "starting_squads.pickle")
save_to_pickle(all_game_results, "ml", "game_results.pickle" )
save_to_pickle(all_game_positions, "ml", "game_positions.pickle" )
save_to_pickle(player_id_dict, "ml", "player_id_dict.pickle")
save_to_pickle(team_id_info, "ml", "team_id_info.pickle")




# %%
from season_search import ADDITIONAL_MATCH_INFO_SEASONS


def compress_additional_match_info():
    """Combine the collected referee, prize, and spectator tables by season and phase."""
    season_tables = {dataset: [] for dataset in ("referees", "prizes", "spectators")}
    games_directory = os.path.join(data_directory, "games")

    for (level, series), seasons in ADDITIONAL_MATCH_INFO_SEASONS.items():
        for seasonseries, _, phases in seasons:
            for phase in phases:
                for dataset, tables in season_tables.items():
                    file_name = f"{dataset}_{seasonseries}_{phase}.pickle"
                    data = pd.read_pickle(os.path.join(games_directory, file_name))
                    tables.append(data.assign(season=seasonseries, phase=phase, level=level, series=series))

    combined = {
        dataset: pd.concat(tables, ignore_index=True)
        for dataset, tables in season_tables.items()
    }
    prizes = combined["prizes"]
    prizes["raw_player_id"] = prizes["player_id"]

    id_map_path = os.path.join(data_directory, "ml", "player_id_dict.pickle")
    prize_id_map = pd.read_pickle(id_map_path)

    missing_ids = sorted(set(prizes["raw_player_id"].dropna()) - prize_id_map.keys())
    for player_id in tqdm(missing_ids, desc="Updating prize player IDs", unit="player"):
        canonical_id = update_player_id(int(player_id))
        if pd.isna(canonical_id):
            raise ValueError(f"No canonical ID returned for player {player_id}")
        prize_id_map[player_id] = int(canonical_id)

    prizes["player_id"] = prizes["raw_player_id"].map(prize_id_map)

    if missing_ids:
        save_to_pickle(prize_id_map, "ml", "player_id_dict.pickle")
    for dataset, data in combined.items():
        save_to_pickle(data, "ml", f"{dataset}.pickle")
        print(f"Saved {len(data):,} rows to ml/{dataset}.pickle")


compress_additional_match_info()

# %%

# %%
# Naisten Ykköspesis backfill. Run after the imports and loader definitions.
def backfill_naisten_ykkospesis():
    """Add saved women's Ykköspesis fixtures to the existing ML exports."""
    from collections import defaultdict
    from pathlib import Path

    data = Path(data_directory)
    ml = data / "ml"
    catalogue = pd.read_pickle(data / "games" / "season_catalogue.pickle")
    season_ids = {
        74, 81, 90, 103, 107, 115, 122, 133, 139, 150, 161, 170, 179, 189,
        198, 328, 213, 350, 926, 1295, 1960, 2955,
    }
    official = catalogue.loc[catalogue["phase"].isin((1, 2, 3))]
    phases = official.loc[official["seasonseries"].isin(season_ids)]
    phases = phases[["year", "seasonseries", "phase"]].drop_duplicates().sort_values(["year", "phase"])
    if set(phases["seasonseries"]) != season_ids:
        raise ValueError("The season catalogue is missing Naisten Ykköspesis seasons.")

    results = pd.read_pickle(ml / "game_results.pickle")
    existing_ids = set(results["game_id"])
    additions = {"game_results": [], "starting_squads": [], "game_positions": []}
    metadata = {name: [] for name in ("referees", "prizes", "spectators")}
    missing_by_phase = {}
    target_ids = set()
    for year, season, phase in phases.itertuples(index=False, name=None):
        games = get_season_game_results(season, phase)
        game_ids = set(games["game_id"])
        if not game_ids or len(game_ids) != len(games) or target_ids & game_ids:
            raise ValueError(f"Empty or duplicate match results for {season}, phase {phase}.")
        target_ids.update(game_ids)
        missing = game_ids - existing_ids
        if missing:
            print(f"{year}, phase {phase}: {len(missing)} new matches")
            missing_by_phase[season, phase] = missing
            additions["game_results"].append(games.loc[games["game_id"].isin(missing)])
            for name, load in (
                ("starting_squads", get_season_starting_squads),
                ("game_positions", get_season_game_positions),
            ):
                table = load(season, phase)
                table = table.loc[table["game_id"].isin(missing)]
                if set(table["game_id"]) != missing:
                    raise ValueError(f"Missing {name} rows for {season}, phase {phase}.")
                additions[name].append(table)
        for name, tables in metadata.items():
            path = data / "games" / f"{name}_{season}_{phase}.pickle"
            table = pd.read_pickle(path)
            table = table.loc[table["game_id"].isin(game_ids)]
            tables.append(table.assign(season=season, phase=phase, level=2, series=2))

    new_tables = {name: pd.concat(tables, ignore_index=True)
                  for name, tables in additions.items() if tables}
    metadata = {name: pd.concat(tables, ignore_index=True) for name, tables in metadata.items()}
    player_map = pd.read_pickle(ml / "player_id_dict.pickle")
    prizes = metadata["prizes"]
    prizes["raw_player_id"] = prizes["player_id"]
    players = set(prizes["player_id"].dropna())
    if new_tables:
        players.update(new_tables["starting_squads"]["player_id"].dropna())
    for player_id in tqdm(sorted(players - player_map.keys()), desc="Mapping new player IDs"):
        canonical_id = update_player_id(int(player_id))
        if pd.isna(canonical_id):
            raise ValueError(f"No canonical ID returned for player {player_id}.")
        player_map[player_id] = int(canonical_id)
    prizes["player_id"] = prizes["raw_player_id"].map(player_map)

    if new_tables:
        team_map = pd.read_pickle(ml / "team_id_info.pickle")
        squads = new_tables["starting_squads"]
        squads["player_id"] = squads["player_id"].map(player_map)
        positions = new_tables["game_positions"]
        new_results = new_tables["game_results"]
        required_teams = set(new_results["home_team"]) | set(new_results["away_team"]) | set(positions["team_id"].dropna())
        new_team_ids = required_teams - team_map.keys()
        known_by_name = defaultdict(set)
        new_by_name = defaultdict(set)
        women = official.loc[official["series"].eq(2) & official["level"].isin((1, 2))]
        for season, phase in women[["seasonseries", "phase"]].drop_duplicates().itertuples(index=False, name=None):
            path = data / "teams" / f"teams_info_{season}_{phase}.pickle"
            if not path.is_file():
                continue
            for team in pd.read_pickle(path):
                if not team.name:
                    continue
                name = " ".join(team.name.casefold().split())
                if team.id in team_map:
                    known_by_name[name].add(team_map[team.id])
                elif season in season_ids and team.id in new_team_ids:
                    new_by_name[name].add(team.id)

        candidates = defaultdict(set)
        for name, raw_ids in new_by_name.items():
            known = known_by_name[name]
            if len(known) > 1:
                print(f"Multiple women's teams named {name!r}; retaining the new raw IDs.")
                continue
            canonical_id = next(iter(known)) if known else min(raw_ids)
            for team_id in raw_ids:
                candidates[team_id].add(canonical_id)
        for team_id in new_team_ids:
            options = candidates[team_id]
            team_map[team_id] = next(iter(options)) if len(options) == 1 else team_id
        home = new_results["home_team"].map(team_map)
        away = new_results["away_team"].map(team_map)
        collisions = set(home.loc[home.eq(away)])
        if collisions:
            print("Keeping separate raw IDs for same-name teams that played each other.")
            for team_id in new_team_ids:
                if team_map[team_id] in collisions:
                    team_map[team_id] = team_id
        if new_results["home_team"].map(team_map).eq(new_results["away_team"].map(team_map)).any():
            raise ValueError("An existing team ID mapping combines opposing teams.")
        positions["team_id"] = positions["team_id"].map(team_map)
        save_to_pickle(team_map, "ml", "team_id_info.pickle")
    save_to_pickle(player_map, "ml", "player_id_dict.pickle")

    for (season, phase), missing in missing_by_phase.items():
        # A stable numeric part per phase lets an interrupted run retry safely.
        part = f"game_stats_part_{1_000_000 + 100 * season + phase:07d}.pickle"
        path = ml / part
        previous = pd.read_pickle(path) if path.is_file() else []
        games = {game.id: game for game in previous}
        loaded = {game.id: game for game in get_season_games(season, phase) if game.id in missing}
        if set(loaded) != missing:
            raise ValueError(f"Missing game objects for {season}, phase {phase}.")
        games.update(loaded)
        save_to_pickle(list(games.values()), "ml", part)

    for name in ("starting_squads", "game_positions"):
        if name in new_tables:
            current = pd.read_pickle(ml / f"{name}.pickle")
            incoming = new_tables[name]
            keep = ~current["game_id"].isin(incoming["game_id"])
            save_to_pickle(pd.concat([current.loc[keep], incoming], ignore_index=True), "ml", f"{name}.pickle")
    for name, incoming in metadata.items():
        current = pd.read_pickle(ml / f"{name}.pickle")
        keep = ~current["game_id"].isin(target_ids)
        save_to_pickle(pd.concat([current.loc[keep], incoming], ignore_index=True), "ml", f"{name}.pickle")
    if new_tables:
        # Write results last. They mark the match backfill as complete on a rerun.
        results = pd.concat([results, new_tables["game_results"]], ignore_index=True)
        save_to_pickle(results, "ml", "game_results.pickle")
    print(f"Added {sum(map(len, missing_by_phase.values())):,} matches to the ML exports.")


backfill_naisten_ykkospesis()

# %%
