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
from player_datagathering import check_player_id
import math
from sklearn.linear_model import LinearRegression
#%%

# import data
file_name = "game_info.pickle"
with open(file_name, 'rb') as f:
    game_stats = pickle.load(f)

def get_humidity_average(weather_obs):
    humidity_average = -1
    if weather_obs:
        fist_weather_obs = float(weather_obs[3])
        second_weather_obs = float(weather_obs[15])
        if math.isnan(fist_weather_obs) and math.isnan(second_weather_obs):
            return humidity_average
        elif math.isnan(fist_weather_obs) and (not math.isnan(second_weather_obs)):
            return float(second_weather_obs)
        elif math.isnan(second_weather_obs) and (not math.isnan(fist_weather_obs)):
            return fist_weather_obs
        else:
            return ((fist_weather_obs + second_weather_obs) / 2)
        
    return humidity_average
            

#%%
game_stats_array = []
ind = 0
for game in game_stats:
    game_stats_array.append([game.runs_home_first_period
                            + game.runs_away_first_period
                            + game.runs_home_second_period
                            + game.runs_away_second_period
                            , get_humidity_average(game.weather_obs)])
    if game.weather_obs:
        if not math.isnan(float(game.weather_obs[4])):
            ind = ind + 1

#%%
humidity_stat_np = np.array(game_stats_array)

# Calculate the mean excluding -1 values

humidity_mean = np.mean(humidity_stat_np[humidity_stat_np[:,1] != -1,1])

# Replace -1 values with the mean
humidity_stat_np[humidity_stat_np[:,1] == -1,1] = humidity_mean

humidity_stat_pd = pd.DataFrame(humidity_stat_np, columns = ["runs", "humidity"])
humidity_stat_pd.to_csv('humidity_stats.csv', index=False)

# %%
# Simple linear regression for humidity analysis
