#%%
import pickle
import numpy as np
import pandas as pd
from player_datagathering import update_pd_player_ids, update_player_id, collect_season_trohies
from RE24 import get_re24_stats, get_re24_batter_stats
from tqdm import tqdm
from help_functions import save_to_pickle, PESISTULOKSET_HEADERS, get_with_retry
import json

#%%
def get_player_stats():
    file_name = "../data/player_stats/player_info.pickle"
    with open(file_name, 'rb') as f:
        player_stats = pickle.load(f)
        player_stats['match_date'] = pd.to_datetime(player_stats['match_date'])
        player_stats = update_pd_player_ids(player_stats)
    return player_stats


def get_season_games(season):
    file_path = f"../data/games/game_info_{season}.pickle"
    with open(file_path, 'rb') as f:
        game_stats = pickle.load(f)
    return game_stats

def get_season_result_board(season_series: int) ->  pd.DataFrame:
    '''Get pesapallo season result borad 
    Args:
        season_series (int): Season series in

    Returns:
        pd.DataFrame : season result board (team name, team id, games, wins, losses, and points)

    Exmple:
        get_match_squad(39729)
    '''
    apiKey = "wRX0tTke3DZ8RLKAMntjZ81LwgNQuSN9"
    req = f'https://api.pesistulokset.fi/api/v1/public/result-board-list?seasonSeries={season_series}&phase=1&apikey={apiKey}'
    response = get_with_retry(req, headers=PESISTULOKSET_HEADERS)
    response.encoding = 'utf-8-sig' 
    response = json.loads(response.text)
    result_board = response["data"][0]["resultBoard"]
    team_name = []
    team_id = []
    games = []
    wins = []
    losses = []
    points = []
    for team in result_board:
        team_name.append(team["team"]["name"])
        team_id.append(team["team"]["id"])
        games.append(team["stats"]["matches"])
        wins.append(team["stats"]["wins"])
        losses.append(team["stats"]["losses"])
        points.append(team["stats"]["points"])

    result_board_pd = pd.DataFrame({
        "team_name": team_name,
        "team_id": team_id,
        "games": games,
        "wins": wins,
        "losses": losses,
        "points": points,
    })
    return result_board_pd


#%%
file_path = "../data/player_stats/player_info.pickle"
with open(file_path, 'rb') as f:
    player_stats = pickle.load(f)

season = 347
season_games = get_season_games(season)
season_result_board_pd = get_season_result_board(season)

#%%
empty_board = season_result_board_pd[["team_id"]].copy()
empty_board["games"] = 0
empty_board["wins"] = 0
empty_board["losses"] = 0

# %%
for game in season_games:
    home_team = game.home
    away_team = game.away

    # Update games played
    empty_board.loc[empty_board["team_id"] == home_team, "games"] += 1
    empty_board.loc[empty_board["team_id"] == away_team, "games"] += 1

    if game.result == 1:
        # Home team wins
        empty_board.loc[empty_board["team_id"] == home_team, "wins"] += 1
        empty_board.loc[empty_board["team_id"] == away_team, "losses"] += 1
    else:
        # Away team wins
        empty_board.loc[empty_board["team_id"] == away_team, "wins"] += 1
        empty_board.loc[empty_board["team_id"] == home_team, "losses"] += 1
# %%
temp = season_games[1]