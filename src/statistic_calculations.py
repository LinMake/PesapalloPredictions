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
from player_datagathering import update_player_id
import sys
from weather_gathering import get_weather_information

pd.set_option('display.max_rows', 30)
pd.set_option('display.max_columns', 30)


#%%


file_path = "../data/games/game_info_347.pickle" 
with open(file_path, 'rb') as f:
    season_games = pickle.load(f)

file_path = "../data/player_stats/player_info.pickle" 
with open(file_path, 'rb') as f:
    player_stats = pickle.load(f)

file_path = "../data/meta/meta_stats_324.pickle" 
with open(file_path, 'rb') as f:
    meta_stats = pickle.load(f)

file_path = "../data/teams/teams_info_347.pickle" 
with open(file_path, 'rb') as f:
    teams_info = pickle.load(f)

#%%
# Evaluate batter stats

seasons = [
    #(1, 1, 1, 347, 33),  # season_2022
    #(1, 1, 1, 208, 32),  # season_2021
    #(1, 1, 1, 324, 31),  # season_2020
    #(1, 1, 1, 193, 30),  # season_2019
    (1, 1, 1, 182, 29),  # season_2018
    (1, 1, 1, 174, 28),  # season_2017
    (1, 1, 1, 165, 27),  # season_2016
    (1, 1, 1, 147, 26),   # season_2015
    (1, 1, 1, 136, 25),   # season_2014
    (1, 1, 1, 127, 24),   # season_2013
    (1, 1, 1, 119, 23),   # season_2012
    (1, 1, 1, 111, 22),   # season_2011
    (1, 1, 1, 105, 21),   # season_2009
    (1, 1, 1, 94, 20),  # season_2008
    (1, 1, 1, 87, 19),  # season_2007
    (1, 1, 1, 78, 18),   # season_2006
    (1, 1, 1, 71, 17)   # season_2005
]





#%%
# Lets evaluate season 324 (2020)
