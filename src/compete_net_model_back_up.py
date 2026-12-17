#%%
import tensorflow as tf
from tensorflow.keras import layers, Model # type: ignore
from sklearn.preprocessing import OneHotEncoder
import pickle
import numpy as np
import pandas as pd
from player_datagathering import update_pd_player_ids, update_player_id
import os
import matplotlib.pyplot as plt
from RE24 import get_re24_stats, get_re24_batter_stats
from tqdm import tqdm
from help_functions import save_to_pickle

# Get the directory of the current script
script_directory = os.path.dirname(os.path.abspath(__file__))
#%%
# Encoder class definition
class Encoder(Model):
    """Encoder for batters and pitchers using a dense layer with tanh activation."""
    def __init__(self, output_size):
        super(Encoder, self).__init__()
        self.fc = layers.Dense(output_size, activation='tanh')  # Fully connected layer with tanh activation
    
    def call(self, x):
        return self.fc(x)

# CompeteNet model definition
class CompeteNet(tf.keras.Model):
    def __init__(self, hidden_size, output_size):
        super(CompeteNet, self).__init__()
        
        # Batter and pitcher encoders
        self.batter_encoder = Encoder(output_size)
        self.pitcher_encoder = Encoder(output_size)
        
        # Hidden layer to process combined batter and pitcher vectors
        self.hidden_layer = tf.keras.layers.Dense(hidden_size, activation='tanh')
        
        # Final fully connected layer for prediction
        self.final_layer = tf.keras.layers.Dense(output_size, activation='sigmoid')
    
    def call(self, inputs):
        """
        Forward pass for the CompeteNet model.
        :param inputs: List or tuple containing:
            - xhb: Home team batter features
            - xab: Away team batter features
            - xhp: Home team pitcher features
            - xap: Away team pitcher features
            - xhbr: Home batter heatmap features
            - xabr: Away batter heatmap features
            - xhpr: Home pitcher heatmap features
            - xapr: Away pitcher heatmap features
            - vht: Additional home team features
        """
        xhb, xab, xhp, xap, vht = inputs

        # Encode batter and pitcher stats
        vhb = self.batter_encoder(xhb)  # Home batter
        vab = self.batter_encoder(xab)  # Away batter


        vhp = self.pitcher_encoder(xhp)  # Home pitcher
        vap = self.pitcher_encoder(xap)  # Away pitcher


        # Concatenate and process batter-pitcher interactions
        vhs = self.hidden_layer(tf.concat([vhb, vap], axis=1))  # Home batter vs away pitcher
        vas = self.hidden_layer(tf.concat([vab, vhp], axis=1))  # Away batter vs home pitcher


        # Concatenate all the learned representations + home team features for final prediction
        combined_features = tf.concat([vhs, vas, vht], axis=1)


        # Final prediction using sigmoid for win probability
        y_hat = self.final_layer(combined_features)

        return y_hat



#%%
# About the model
# x_hb = home team batter statistics
# x_hp = home team pitcher statistics
# x_ab = away team batter statistics
# x_ap = away team pitcher statistics
# x_ht = home team features

# e_b = batter encoder
# e_p = pitches encoder

# v_hb = e_b(x_hb) = encoded home batter representation
# v_ab = e_b(x_ab) = encoded away batter representation
# v_hp = e_p(x_hp) = encoded home pitcher representation
# v_ap = e_p(x_ap) = encoded away pitcher representation

# conc(v_hb, v_ap) = concatenated preprocessed features
# conc(v_ab, v_hp) = concatenated preprocessed features

# h_m = fully connected layer

# v_hs = h_m(conc(v_hb, v_ap)) = home batter performance vs away pitchers
# v_as = h_m(conc(v_ab, v_hp)) = away batter performance vs home pitchers

# v_ht = home team features

# y = sigmoid(h_f(v_hs, v_as, v_ht))

# For the case of single game data with 
# team A and B, first encoder converts
# concat(x_hb, x_ap) into v_h-score, 
# which is the meaning of dominance of starting
# lineup batters over starting pitches
# The ultimate win-loss prediction
# is made by the model based on the level of dominance.


# Add somehow the pitchers hitmap...


#%%
# D


file_name = "../data/player_stats/player_info.pickle"
with open(file_name, 'rb') as f:
    player_stats = pickle.load(f)
    player_stats['match_date'] = pd.to_datetime(player_stats['match_date'])
    player_stats = update_pd_player_ids(player_stats)


def get_season_game_results(season):
    file_name = f"../data/games/game_results_{season}.pickle"
    with open(file_name, 'rb') as f:
        game_results = pickle.load(f)
        game_results_pd = pd.DataFrame(game_results, 
                                columns=['game_id', 'date', 'home_team',
                                'away_team', 'game_result'])
        game_results_pd['date'] = pd.to_datetime(game_results_pd['date']).dt.tz_localize(None)
    return game_results_pd

def get_season_made_run_data(season):
    file_name = f"../data/player_stats/made_runs_season_{season}.pickle"
    with open(file_name, 'rb') as f:
        made_runs = pickle.load(f)
        made_runs = pd.DataFrame(made_runs, 
                            columns=['team_id', 'player_id', 'game_id',
                                    "game_date", "made_runs", "position"])
        made_runs = update_pd_player_ids(made_runs)
        made_runs = update_pd_player_ids(made_runs)
    return made_runs


def get_pitcher_re24_season_data(season):
    file_name = f"../data/player_stats/re24_pitcher_stats_season_{season}.pickle"
    with open(file_name, 'rb') as f:
        pitcher_re24 = pickle.load(f)
        pitcher_re24 = pd.DataFrame(pitcher_re24, 
                                columns=['team_id', 'player_id','game_id','date',
                                         'base_situation','re24'])
        pitcher_re24['date'] = pd.to_datetime(pitcher_re24['date']).dt.tz_localize(None)
    return pitcher_re24


def get_batter_re24_season_data(season):
    file_name = f"../data/player_stats/re24_batter_stats_season_{season}.pickle"
    with open(file_name, 'rb') as f:
        batter_re24 = pickle.load(f)
        batter_re24 = pd.DataFrame(batter_re24, 
                                    columns=['team_id', 'player_id','game_id','date',
                                             'base_situation','re24'])
        batter_re24['date'] = pd.to_datetime(batter_re24['date']).dt.tz_localize(None)
    return batter_re24

def get_season_starting_squads(season):  
    file_name = f"../data/games/starting_squads_{season}.pickle"
    with open(file_name, 'rb') as f:
        starting_squads = pickle.load(f)
    return starting_squads

def get_season_game_positions(season):
    file_name = f"../data/games/game_positions_{season}.pickle"
    with open(file_name, 'rb') as f:
        game_positions = pickle.load(f)
    return game_positions

def get_season_games(season):
    file_path = f"../data/games/game_info_{season}.pickle"
    with open(file_path, 'rb') as f:
        game_stats = pickle.load(f)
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








    


# Since there is no certainty that the player_id's are up to date, we have to 
# check and uppgrade all data source player id's before training the network.
# Since we want to make as few request as possible, we first collect all unique
# player id's from all data sources and then uppgrade player
    
# %%
# DATA GATHERING
# Initialize data

# Initialize empty DataFrames for each type of data
all_game_stats = []
all_starting_squads = pd.DataFrame()
all_pitcher_re24 = pd.DataFrame()
all_batter_re24 = pd.DataFrame()
all_game_positions = pd.DataFrame()
all_game_results = pd.DataFrame()

season_ids = [347,208,324,193,182,174,165,156,147,136,127,119,111,105,94,87,78,71]

for season in season_ids:

    game_results = get_season_game_results(season)
    all_game_results = pd.concat([all_game_results, game_results], ignore_index=True)

    # Retrieve and append game stats
    game_stats = get_season_games(season)
    all_game_stats = all_game_stats + game_stats
    
    # Retrieve and append starting squads
    starting_squads = get_season_starting_squads(season)
    all_starting_squads = pd.concat([all_starting_squads, starting_squads], ignore_index=True)
    
    # Retrieve and append pitcher RE24 data
    pitcher_re24 = get_pitcher_re24_season_data(season)
    all_pitcher_re24 = pd.concat([all_pitcher_re24, pitcher_re24], ignore_index=True)
    
    # Retrieve and append batter RE24 data
    batter_re24 = get_batter_re24_season_data(season)
    all_batter_re24 = pd.concat([all_batter_re24, batter_re24], ignore_index=True)
    
    # Retrieve and append game positions
    game_positions = get_season_game_positions(season)
    all_game_positions = pd.concat([all_game_positions, game_positions], ignore_index=True)

# The result is five separate DataFrames, one for each data type, containing data across all seasons

#%%
# Update player_ids most comprehensive way
all_ids = np.concatenate([all_starting_squads['player_id'].unique(),
                   all_pitcher_re24['player_id'].unique(),
                   all_batter_re24['player_id'].unique()])
player_id_dict = {id: update_player_id(id) for id in tqdm(all_ids, desc="Processing Player IDs")}
all_starting_squads['player_id'] = all_starting_squads['player_id'].map(player_id_dict)
all_pitcher_re24['player_id'] = all_pitcher_re24['player_id'].map(player_id_dict)
all_batter_re24['player_id'] = all_batter_re24['player_id'].map(player_id_dict)

game_stats = all_game_stats
starting_squads = all_starting_squads
game_positions = all_game_positions
batter_re24 = all_batter_re24
pitcher_re24 = all_pitcher_re24
game_results = all_game_results


# Save all results to ml folder
#%%
save_to_pickle(game_stats, "ml", "game_stats.pickle")
save_to_pickle(starting_squads, "ml", "starting_squads.pickle")
save_to_pickle(batter_re24, "ml", "batter_re24.pickle")
save_to_pickle(pitcher_re24, "ml", "pitcher_re24.pickle")
save_to_pickle(game_results, "ml", "game_results.pickle" )
save_to_pickle(game_positions, "ml", "game_positions.pickle" )
#%%
###############################################################
# Start from here!
file_name = "../data/ml/game_stats.pickle"
with open(file_name, 'rb') as f:
    game_stats = pickle.load(f)

file_name = "../data/ml/starting_squads.pickle"
with open(file_name, 'rb') as f:
    starting_squads = pickle.load(f)

file_name = "../data/ml/batter_re24.pickle"
with open(file_name, 'rb') as f:
    batter_re24 = pickle.load(f)

file_name = "../data/ml/pitcher_re24.pickle"
with open(file_name, 'rb') as f:
    pitcher_re24 = pickle.load(f)

file_name = "../data/ml/game_results.pickle"
with open(file_name, 'rb') as f:
    game_results = pickle.load(f)
file_name = "../data/ml/game_positions.pickle"
with open(file_name, 'rb') as f:
    game_positions = pickle.load(f)

#%%

stat_names = ["player_id","homeruns", "homeruns_tries", "scorings", "scorings_tries", "runs", "runs_tries",
               "batpe_succeeded_0", "batpe_outs_0", "batpe_caughts_0", "batpe_tries_0", 
               "batpe_succeeded_1", "batpe_outs_1", "batpe_caughts_1", "batpe_tries_1",
                "batpe_succeeded_2", "batpe_outs_2", "batpe_caughts_2",
                "batpe_tries_2", "batpe_succeeded_3", "batpe_outs_3", "batpe_caughts_3",
                "batpe_tries_3", "batpe_total_succeeded", "batpe_total_outs", 
                "batpe_total_caughts", "batpe_total_tries", "batadv_succeeded",
                "batadv_caughts", "batadv_outs", "batadv_tries", "runpadv_succeeded",
                "runpadv_caughts", "runpadv_outs", "runpadv_tries", "runtadv_succeeded",
                "runtadv_caughts", "runtadv_out", "runtadv_tries", "turns_at_bat"]

player_stats['home_run_percentage'] = player_stats['homeruns'] / player_stats['homeruns_tries']
player_stats['scoring_percentage'] = player_stats['scorings'] / player_stats['scoring_tries']
player_stats['run_percentage'] = player_stats['runs'] / player_stats['runs_tries'] 
player_stats['batpe_succeeded_0_percentage'] = player_stats['batpe_tries_0']/ player_stats['batpe_tries_0'] 
player_stats['batpe_outs_0_percentage'] = player_stats['batpe_tries_0'] / player_stats['batpe_tries_0'] 
player_stats['batpe_caughts_0_percentage'] = player_stats['batpe_tries_0'] / player_stats['batpe_tries_0'] 
player_stats['batpe_succeeded_1_percentage'] = player_stats['batpe_tries_0'] / player_stats['batpe_tries_1']  
player_stats['batpe_outs_1_percentage'] = player_stats['batpe_tries_0'] / player_stats['batpe_tries_1'] 
player_stats['batpe_caughts_1_percentage'] = player_stats['batpe_tries_0'] / player_stats['batpe_tries_1'] 
player_stats['batpe_succeeded_2_percentage'] = player_stats['batpe_tries_0'] / player_stats['batpe_tries_2']
player_stats['batpe_outs_2_percentage'] = player_stats['batpe_tries_0'] / player_stats['batpe_tries_2']
player_stats['batpe_caughts_2_percentage'] = player_stats['batpe_tries_0'] / player_stats['batpe_tries_2']
player_stats['batpe_succeeded_3_percentage'] = player_stats['batpe_tries_0'] / player_stats['batpe_tries_3']
player_stats['batpe_outs_3_percentage'] = player_stats['batpe_tries_0'] / player_stats['batpe_tries_3']
player_stats['batpe_caughts_4_percentage'] = player_stats['batpe_tries_0'] / player_stats['batpe_tries_3']
player_stats['batadv_succeeded_precentage'] = player_stats['batadv_succeeded'] / player_stats['batadv_tries']
player_stats['batadv_caughts_percntage'] = player_stats['batadv_caughts'] / player_stats['batadv_tries']
player_stats['batadv_outs_percentage'] = player_stats['batadv_outs'] / player_stats['batadv_tries']
player_stats['runpadv_succeeded_percentage'] = player_stats['runpadv_succeeded'] / player_stats['runpadv_tries']
player_stats['runpadv_caughts_percentage'] = player_stats['runpadv_caughts'] / player_stats['runpadv_tries']
player_stats['runpadv_outs_percentage'] = player_stats['runpadv_outs'] / player_stats['runpadv_tries']
player_stats['runtadv_succeeded_percentage'] = player_stats['runtadv_succeeded'] / player_stats['runtadv_tries']
player_stats['runtadv_caughts_percentage'] = player_stats['runtadv_caughts'] / player_stats['runtadv_tries']
player_stats['runtadv_out_percentage'] = player_stats['runtadv_out'] / player_stats['runtadv_tries']
player_stats = player_stats.replace([np.inf, -np.inf], np.nan).fillna(0)


stat_names = [
    'player_id',
    'home_run_percentage',
    'scoring_percentage',
    'run_percentage',
    'batpe_succeeded_0_percentage',
    'batpe_outs_0_percentage',
    'batpe_caughts_0_percentage',
    'batpe_succeeded_1_percentage',
    'batpe_outs_1_percentage',
    'batpe_caughts_1_percentage',
    'batpe_succeeded_2_percentage',
    'batpe_outs_2_percentage',
    'batpe_caughts_2_percentage',
    'batpe_succeeded_3_percentage',
    'batpe_outs_3_percentage',
    'batpe_caughts_4_percentage',
    'batadv_succeeded_precentage',
    'batadv_caughts_percntage',
    'batadv_outs_percentage',
    'runpadv_succeeded_percentage',
    'runpadv_caughts_percentage',
    'runpadv_outs_percentage',
    'runtadv_succeeded_percentage',
    'runtadv_caughts_percentage',
    'runtadv_out_percentage'
]




all_home_batters = []
all_away_batters = []
all_home_pitchers = []
all_away_pitchers = []
all_home_batter_re24_heatmaps = []
all_away_pitcher_re24_heatmaps = []
all_home_pitcher_re24_heatmaps = []
all_away_batter_re24_heatmaps = []
season_results = []
all_game_trends = []
weather_obs = []

for game in tqdm(game_stats, desc = "Processing games"):
    home_team = game.home
    away_team = game.away
    home_squad = game.home_squad
    away_squad = game.away_squad
    home_team_pitcher_id = home_squad[home_squad['def_pos'] == "L"]['player_id'].values[0]
    away_team_pitcher_id = away_squad[away_squad['def_pos'] == "L"]['player_id'].values[0]
    game_id = game.id
    game_date = pd.to_datetime(game.date).to_datetime64()
    game_result = game.result
    season_results.append(game_result)

    wob = game.weather_obs
    if len(wob) > 1:
        wob = ["".join(wob)]
    weather_obs.append([wob])

    # Team trends
    home_team_trend = (game_results[
            ((game_results['home_team'] == home_team) |
            (game_results['away_team'] == home_team)) & 
            (game_results['date'] < game_date)])
    home_team_trend = (((home_team_trend['home_team'] == home_team) &
        (home_team_trend['game_result'] == 1)) |
        ((home_team_trend['away_team'] == home_team) &
        (home_team_trend['game_result'] == 0))).astype(int).mean()
    home_team_trend = np.nan_to_num(home_team_trend, nan=0, posinf=0, neginf=0)
    
    away_team_trend = (game_results[
            ((game_results['home_team'] == away_team) |
            (game_results['away_team'] == away_team)) & 
            (game_results['date'] < game_date)])
    away_team_trend = (((away_team_trend['home_team'] == away_team) &
        (away_team_trend['game_result'] == 1)) |
        ((away_team_trend['away_team'] == away_team) &
        (away_team_trend['game_result'] == 0))).astype(int).mean()
    away_team_trend = np.nan_to_num(away_team_trend, nan=0, posinf=0, neginf=0)

    all_game_trends.append([home_team_trend, away_team_trend])

    # home team batter id's
    home_team_player_ids = (starting_squads[
        (starting_squads['game_id'] == game_id) & 
        (starting_squads['team_role'] == "home")]
        .sort_values("att_pos"))['player_id'].values

    # away team batter id's
    away_team_player_ids = starting_squads[
        (starting_squads['game_id'] == game_id) & 
        (starting_squads['team_role'] == "away")]['player_id'].values
    
    home_team_pitcher_re24 = (pitcher_re24[
        (pitcher_re24['date'] <= game_date) &
        (pitcher_re24['player_id'] == home_team_pitcher_id)
        ])
    
    away_team_pitcher_re24 = (pitcher_re24[
        (pitcher_re24['date'] <= game_date) &
        (pitcher_re24['player_id'] == away_team_pitcher_id) 
        ])
    
    
    home_team_batter_re24 = (batter_re24[
        (batter_re24['date'] <= game_date) &
        (batter_re24['player_id'].isin(home_team_player_ids))
        ])
    sort_array = fix_nan_array(home_team_player_ids)
    home_team_batter_re24 = sort_pd_by_array(home_team_batter_re24, sort_array)

    away_team_batter_re24 = (batter_re24[
        (batter_re24['date'] <= game_date) &
        (batter_re24['player_id'].isin(away_team_player_ids))
        ])
    sort_array = fix_nan_array(away_team_player_ids)
    away_team_batter_re24 = sort_pd_by_array(away_team_batter_re24, sort_array)

    home_team_pitcher = (game_positions[
        (game_positions['team_id'] == home_team) &
        (game_positions['date'] <= game_date)
        ]
        .sort_values('date', ascending=False)
        .groupby('Position')
        .mean())
    
    # away team pitcher stats
    away_team_pitcher = (game_positions[
        (game_positions['team_id'] == away_team) &
        (game_positions['date'] <= game_date)
        ]
        .sort_values('date', ascending=False)
        .groupby('Position')
        .mean())

    home_team_batter_stats = (
        player_stats[
            (player_stats['player_id'].isin(home_team_player_ids)) &
            (player_stats['match_date'] <= game_date)
        ]
        .sort_values('match_date', ascending=False)
        .sort_values("offensive_position")
        .groupby('player_id')
        .head(20)[stat_names] # Last 20 games, this should be modified 
        .fillna(0)
    )

    away_team_batter_stats = (
        player_stats[
            (player_stats['player_id'].isin(away_team_player_ids)) &
            (player_stats['match_date'] <= game_date)
        ]
        .sort_values('match_date', ascending=False)
        .sort_values("offensive_position")
        .groupby('player_id')
        .head(20)[stat_names] # Last 20 games, this should be modified
        .fillna(0)
        .sort_values("player_id")
    )

    
    home_batter_flatten = (
        home_team_batter_stats
        .groupby('player_id', as_index=False)
        .mean()
        .drop(columns=['player_id'])
        .values
        .flatten()
    )

    away_batter_flatten = (
        away_team_batter_stats
        .groupby('player_id', as_index=False)
        .mean()
        .drop(columns=['player_id'])
        .values
        .flatten()
    )

    home_pitcher_re24_stats = get_re24_stats(home_team_pitcher_re24)
    away_pitcher_re24_stats = get_re24_stats(away_team_pitcher_re24)

    home_batter_re24_stats = get_re24_batter_stats(home_team_batter_re24)
    away_batter_re24_stats = get_re24_batter_stats(away_team_batter_re24)

    home_pitcher_flatten = home_team_pitcher['percentage'].values
    away_pitcher_flatten = away_team_pitcher['percentage'].values


    home_batter_flatten = np.concatenate((home_batter_flatten, home_batter_re24_stats), axis = 0)
    away_batter_flatten = np.concatenate((away_batter_flatten, away_batter_re24_stats), axis = 0)

    home_pitcher_flatten = np.concatenate((home_pitcher_flatten, home_pitcher_re24_stats), axis = 0)
    away_pitcher_flatten = np.concatenate((away_pitcher_flatten, away_pitcher_re24_stats), axis = 0)

    all_home_batters.append(home_batter_flatten)
    all_away_batters.append(away_batter_flatten)

    all_home_pitchers.append(home_pitcher_flatten)
    all_away_pitchers.append(home_pitcher_flatten)

# Target length for each array
target_length = 564

# Pad each array to the target length
all_home_batters = [
    np.concatenate([batter, np.zeros(max(0, target_length - len(batter)))]) for batter in all_home_batters
]

# Stack arrays vertically
all_home_batters = np.vstack(all_home_batters)

all_away_batters = [
    np.concatenate([batter, np.zeros(max(0, target_length - len(batter)))]) for batter in all_away_batters
]

weather_obs = np.array(weather_obs).reshape(-1,1)
encoder = OneHotEncoder(sparse=False)
weather_one_hot = encoder.fit_transform(weather_obs)

all_away_batters = np.vstack(all_away_batters)

all_home_pitchers = np.array(all_home_pitchers)
all_away_pitchers = np.array(all_away_pitchers)
season_results = np.array(season_results)
all_game_trends = np.array(all_game_trends)
all_game_trends = np.concatenate([all_game_trends, weather_one_hot], axis = 1)


# form hit squarer for batters
# %%
# Parameters
hidden_size = 10
output_size = 1

train_ind = np.random.choice(3144, 2200, replace=False)
test_ind = np.setdiff1d(np.arange(3144), train_ind)

# Generate training and testing data
xhb_train = all_home_batters[train_ind]
xab_train = all_away_batters[train_ind]
xhp_train = all_home_pitchers[train_ind]
xap_train = all_away_pitchers[train_ind]
vht_train = all_game_trends[train_ind]
y_train = season_results[train_ind]


xhb_test = all_home_batters[test_ind]
xab_test =  all_away_batters[test_ind]
xhp_test = all_home_pitchers[test_ind]
xap_test =  all_away_pitchers[test_ind]
vht_test =  all_game_trends[test_ind]
y_test = season_results[test_ind]

# Model instantiation
model = CompeteNet(hidden_size=hidden_size, output_size=output_size)

# Compile the model
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
              loss=tf.keras.losses.BinaryCrossentropy(),
              metrics=['accuracy'])

# Train the model
# Train the model
#  xhb, xab, xhp, xap, xhbr, xabr, xhpr, xapr, vht = inputs

history = model.fit(
    [xhb_train, xab_train, xhp_train, xap_train, vht_train],  # List of inputs
    y_train,  # Labels
    epochs=50,
    validation_split=0.3
)

plt.plot(history.history['loss'])

# Evaluate the model
test_loss, test_accuracy = model.evaluate(
    [xhb_test, xab_test, xhp_test, xap_test, vht_test],  # List of inputs
    y_test  # Labels
)
print(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.4f}")





# %%
#################
