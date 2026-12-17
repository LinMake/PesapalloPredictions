'''
Pesapallo (deep) neural network
'''
#%%
from multiprocessing.sharedctypes import Value
from operator import concat
from telnetlib import GA
import pandas as pd
import numpy as np
from team import *
from game import Game
from bs4 import BeautifulSoup
from urllib.request import Request, urlopen
from event_handler import*
import pickle
import sys
from weather_gathering import get_weather_information
np.set_printoptions(threshold=sys.maxsize)

#%%
'''
Let's combine our data
'''

file_name = "game_info.pickle"
with open(file_name, 'rb') as f:
    game_stats = pickle.load(f)

file_name = "game_info.pickle"
with open(file_name, 'rb') as f:
    season_games = pickle.load(f)

file_name = "player_ids.pickle"
with open(file_name, 'rb') as f:
    player_ids = pickle.load(f)

player_ids = np.array(player_ids) # From stats
player_ids_pd = pd.DataFrame(player_ids, columns=["player_id","team"])

file_name = 'hit_evaluation.pickle'
with open(file_name, 'rb') as f:
    hits = pickle.load(f)

file_name = "player_stats.pickle"
with open(file_name, 'rb') as f:
    player_stats = pickle.load(f)
    player_stats['match_date'] = pd.to_datetime(player_stats['match_date'])
    player_stats['team_id'] = player_stats['team_id'].astype(str)


#%%
def weighted_avg(series):
    alpha = 0.01  # Set your desired alpha value
    weights = np.power(1 - alpha, np.arange(1, len(series) + 1))
    return np.average(series, weights=weights)


#%%

# TODO add to testing file
for game in season_games:
    for player_info in game.home_squad:
        player_name = player_info[0]
        if not player_stats['player_name'].str.contains(player_name).any():
            print(f'Player {player_name} is not in player_stats')
    for player_info in game.away_squad:
        player_name = player_info[0]
        if not player_stats['player_name'].str.contains(player_name).any():
            print(f'Player {player_name} is not in player_stats')

# All players included!

# %%
            
## For one game
first_game = season_games[0]
game_date = pd.to_datetime(first_game.date).date()
home_squad = first_game.home_squad
away_squad = first_game.away_squad
home_squad_info = np.column_stack((np.array([player_info[0] for player_info in (home_squad)]),
                                   np.repeat(first_game.home, len(home_squad)))) 
away_squad_info = np.column_stack((np.array([player_info[0] for player_info in (away_squad)]),
                                   np.repeat(first_game.away, len(away_squad)))) 

home_squad_info_pd = pd.DataFrame(home_squad_info, columns = ["player_name","id"])
away_squad_info_pd = pd.DataFrame(away_squad_info, columns = ["player_name","id"])
game_squad_info_pd = pd.concat([home_squad_info_pd, away_squad_info_pd], ignore_index=True)

player_stats_index = [1] + list(range(9, len(player_stats.columns)))

match_players = [player_info[0] for player_info in (home_squad + away_squad)]

player_stats_all = player_stats[player_stats['player_name'].isin(match_players)].iloc[:, player_stats_index]
player_summary_stats = player_stats_all.groupby(['player_name']).head(30).groupby('player_name').apply(lambda x: x.apply(weighted_avg)).reset_index()
player_summary_stats = pd.merge(player_summary_stats, game_squad_info_pd)
# %%



# add team info

# %%
