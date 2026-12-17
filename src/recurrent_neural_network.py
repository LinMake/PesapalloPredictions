#%%
import tensorflow as tf
from tensorflow.keras import layers, Model # type: ignore
from sklearn.preprocessing import OneHotEncoder
import pickle
import numpy as np
import pandas as pd
from player_datagathering import update_pd_player_ids

#%%
file_name = "../data/player_stats/player_info.pickle"
with open(file_name, 'rb') as f:
    player_stats = pickle.load(f)
    player_stats['match_date'] = pd.to_datetime(player_stats['match_date'])
    player_stats = update_pd_player_ids(player_stats)
