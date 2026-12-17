#%%
from operator import concat
import requests
import json
import re
import pandas as pd
import numpy as np
from team import Team
from player import Player
import pickle as pickle
import numpy as np
from player_datagathering import update_player_database, update_player_id
#%%
# Finally some prediction tries!

# Test to collect all the data

file_path = "../data/player_stats/player_info.pickle"
with open(file_path, 'rb') as f:
    all_player_stats = pickle.load(f)
    all_player_stats = all_player_stats.sort_values(by=['match_date', 'player_id'])

file_path = "../data/player_stats/player_ids.pickle"
with open(file_path, 'rb') as f:
    player_ids = pickle.load(f)

file_path = "../data/games/game_info_347.pickle"
with open(file_path, 'rb') as f:
    season_games = pickle.load(f)

# Create dictionary that contains players name and needed stats

#%%
# first data formalization
first_game = season_games[1]
home_squad = first_game.home_squad
away_squad = first_game.away_squad

# For each player, gather stats
first_player_id = update_player_id(home_squad[0][0])
# %%
all_player_stats['player_id'] = all_player_stats['player_id'].map(player_ids)
#%%
# Collect all games and formalize data
y = []
for game in season_games:
    y.append(game.result)
    home_squad = first_game.home_squad
    away_squad = first_game.away_squad
    home_ids = [player_ids[item[0]] if item[0] in player_ids else update_player_id(item[0]) for item in home_squad]
    away_ids = [player_ids[item[0]] if item[0] in player_ids else update_player_id(item[0]) for item in away_squad]
    date = game.date
    
# %%
