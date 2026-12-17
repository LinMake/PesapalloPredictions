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
#%%
# Encoder class definition
class Encoder(Model):
    """Encoder for batters and pitchers with multiple layers, ReLU activation, Dropout, and Batch Normalization."""
    def __init__(self, output_size, hidden_units=[8,32,64, 128], dropout_rate=0.2):
        super(Encoder, self).__init__()
        
        # Hidden layers with Batch Normalization and ReLU activation
        self.hidden_layers = []
        for units in hidden_units:
            self.hidden_layers.append(layers.Dense(units))
            self.hidden_layers.append(layers.BatchNormalization())  # Batch Normalization
            self.hidden_layers.append(layers.ReLU())  # ReLU activation
            self.hidden_layers.append(layers.Dropout(dropout_rate))  # Dropout
        
        # Output layer with tanh activation
        self.output_layer = layers.Dense(output_size, activation='tanh')
    
    def call(self, x):
        # Pass through hidden layers
        for layer in self.hidden_layers:
            x = layer(x)
        
        # Output layer
        return self.output_layer(x)

# CompeteNet model definition
class CompeteNet(tf.keras.Model):
    def __init__(self, hidden_size, embedding_size):
        super(CompeteNet, self).__init__()

        # Batter and pitcher encoders — embedding_size controls representation dimensionality
        self.batter_encoder = Encoder(embedding_size)
        self.pitcher_encoder = Encoder(embedding_size)

        # Hidden layer to process combined batter and pitcher vectors
        self.hidden_layer = tf.keras.layers.Dense(hidden_size, activation='tanh')

        # Final fully connected layer for prediction — single win-probability output
        self.final_layer = tf.keras.layers.Dense(1, activation='sigmoid')

    def call(self, inputs):
        xhb, xab, xhp, xap, vht = inputs

        vhb = self.batter_encoder(xhb)
        vab = self.batter_encoder(xab)
        vhp = self.pitcher_encoder(xhp)
        vap = self.pitcher_encoder(xap)

        vhs = self.hidden_layer(tf.concat([vhb, vap], axis=1))
        vas = self.hidden_layer(tf.concat([vab, vhp], axis=1))

        combined_features = tf.concat([vhs, vas, vht], axis=1)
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
    return player_stats




def get_season_game_results(season, phase = None):
    file_name = f"../data/games/game_results_{season}_{phase}.pickle"
    with open(file_name, 'rb') as f:
        game_results = pickle.load(f)
        game_results_pd = pd.DataFrame(game_results, 
                                columns=['game_id', 'date', 'home_team',
                                'away_team', 'game_result'])
        game_results_pd['date'] = pd.to_datetime(game_results_pd['date']).dt.tz_localize(None)
    return game_results_pd

def get_season_made_run_data(season, phase = None):
    file_name = f"../data/player_stats/made_runs_season_{season}_{phase}.pickle"
    with open(file_name, 'rb') as f:
        made_runs = pickle.load(f)
        made_runs = pd.DataFrame(made_runs, 
                            columns=['team_id', 'player_id', 'game_id',
                                    "game_date", "made_runs", "position"])
    return made_runs


def get_pitcher_re24_season_data(season, phase = None):
    file_name = f"../data/player_stats/re24_pitcher_stats_season_{season}_{phase}.pickle"
    with open(file_name, 'rb') as f:
        pitcher_re24 = pickle.load(f)
        pitcher_re24 = pd.DataFrame(pitcher_re24, 
                                columns=['team_id', 'player_id','game_id','date',
                                         'base_situation','re24'])
        pitcher_re24['date'] = pd.to_datetime(pitcher_re24['date']).dt.tz_localize(None)
    return pitcher_re24


def get_batter_re24_season_data(season, phase = None):
    file_name = f"../data/player_stats/re24_batter_stats_season_{season}_{phase}.pickle"
    with open(file_name, 'rb') as f:
        batter_re24 = pickle.load(f)
        batter_re24 = pd.DataFrame(batter_re24, 
                                    columns=['team_id', 'player_id','game_id','date',
                                             'base_situation','re24'])
        batter_re24['date'] = pd.to_datetime(batter_re24['date']).dt.tz_localize(None)
    return batter_re24

def get_season_starting_squads(season, phase):  
    file_name = f"../data/games/starting_squads_{season}_{phase}.pickle"
    with open(file_name, 'rb') as f:
        starting_squads = pickle.load(f)
    return starting_squads

def get_season_game_positions(season, phase):
    file_name = f"../data/games/game_positions_{season}_{phase}.pickle"
    with open(file_name, 'rb') as f:
        game_positions = pickle.load(f)
    return game_positions

def get_season_games(season,phase):
    file_path = f"../data/games/game_info_{season}_{phase}.pickle"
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

def calculate_pwps(dt, team_id, sample_size=30):
    """
    Calculate Pythagorean winning percentage for a team, split by overall/home/away.

    Args:
        dt: DataFrame with columns ['home', 'away', 'date',
            'runs_home_first_period', 'runs_home_second_period',
            'runs_away_first_period', 'runs_away_second_period']
        team_id: the team to calculate for
        sample_size: max number of most recent games to include (per home/away split)

    Returns:
        dict with 'pwt', 'home_pwt', 'away_pwt'
    """
    if len(dt) < 5:
        return {'pwt': 0.5, 'home_pwt': 0.5, 'away_pwt': 0.5}

    dt = dt.sort_values('date', ascending=False)

    home_games = dt[dt['home'] == team_id].copy()
    home_games['runs_scored'] = (
        home_games['runs_home_first_period'] + home_games['runs_home_second_period']
    )
    home_games['runs_against'] = (
        home_games['runs_away_first_period'] + home_games['runs_away_second_period']
    )
    home_runs_dt = home_games.head(sample_size)

    away_games = dt[dt['away'] == team_id].copy()
    away_games['runs_scored'] = (
        away_games['runs_away_first_period'] + away_games['runs_away_second_period']
    )
    away_games['runs_against'] = (
        away_games['runs_home_first_period'] + away_games['runs_home_second_period']
    )
    away_runs_dt = away_games.head(sample_size)

    all_runs_dt = pd.concat([home_runs_dt, away_runs_dt], ignore_index=True)

    def pwt_from(df):
        runs_scored_sq = df['runs_scored'].sum() ** 2
        runs_against_sq = df['runs_against'].sum() ** 2
        denom = runs_scored_sq + runs_against_sq
        if denom == 0:
            return 0.5
        return runs_scored_sq / denom

    pwt = pwt_from(all_runs_dt)
    home_pwt = pwt_from(home_runs_dt)
    away_pwt = pwt_from(away_runs_dt)

    return {'pwt': pwt, 'home_pwt': home_pwt, 'away_pwt': away_pwt}

#%%
season_ids = [2945, 1955, 916, 347,208,324,193,182,174,165,147,136,127,119,111,105,94,87,78,71]
def compress_all_season_data(season_ids):
    all_game_stats = []
    all_starting_squads = pd.DataFrame()
    all_pitcher_re24 = pd.DataFrame()
    all_batter_re24 = pd.DataFrame()
    all_game_positions = pd.DataFrame()
    all_game_results = pd.DataFrame()
    all_made_runs = pd.DataFrame()

    for season in season_ids:
        print(season)
        for phase in [1,2]:
            season_run_data = get_season_made_run_data(season,phase)
            all_made_runs = pd.concat([all_made_runs, season_run_data], ignore_index=True)

            game_results = get_season_game_results(season,phase)
            game_results["phase"] = phase
            all_game_results = pd.concat([all_game_results, game_results], ignore_index=True)

            # Retrieve and append game stats
            game_stats = get_season_games(season,phase)
            all_game_stats = all_game_stats + game_stats
            
            # Retrieve and append starting squads
            starting_squads = get_season_starting_squads(season,phase)
            all_starting_squads = pd.concat([all_starting_squads, starting_squads], ignore_index=True)
            
            # Retrieve and append pitcher RE24 data
            pitcher_re24 = get_pitcher_re24_season_data(season,phase)
            all_pitcher_re24 = pd.concat([all_pitcher_re24, pitcher_re24], ignore_index=True)
            
            # Retrieve and append batter RE24 data
            batter_re24 = get_batter_re24_season_data(season,phase)
            all_batter_re24 = pd.concat([all_batter_re24, batter_re24], ignore_index=True)
            
            # Retrieve and append game positions
            game_positions = get_season_game_positions(season,phase)
            all_game_positions = pd.concat([all_game_positions, game_positions], ignore_index=True)

    # The result is five separate DataFrames, one for each data type, containing data across all seasons
    # Update player_ids most comprehensive way
    all_ids = np.unique(np.concatenate([
        all_starting_squads['player_id'],
        all_pitcher_re24['player_id'],
        all_batter_re24['player_id'],
        all_made_runs['player_id']
    ]))
    player_id_dict = {
        id: update_player_id(id) for id in tqdm(all_ids, desc="Processing Player IDs")
    }
    all_starting_squads['player_id'] = all_starting_squads['player_id'].map(player_id_dict)
    all_pitcher_re24['player_id'] = all_pitcher_re24['player_id'].map(player_id_dict)
    all_batter_re24['player_id'] = all_batter_re24['player_id'].map(player_id_dict)
    all_made_runs['player_id'] = all_made_runs['player_id'].map(player_id_dict)


    unique_teams = pd.concat([
        all_made_runs['team_id'], 
        all_game_positions['team_id'], 
        all_batter_re24['team_id'],
        all_pitcher_re24['team_id']
    ]).unique()

    team_id_dict = {}
    for team_id in tqdm(unique_teams, desc="Processing Team IDs"):
        team_name = get_team_name(team_id)
        if not team_name in team_id_dict:
            team_id_dict[team_name] = [team_id]
        elif not team_id in team_id_dict[team_name]:
            team_id_dict[team_name].append(team_id)
        else:
            pass
    # AFTER ANALYSING, combine some of the results
    team_id_dict['Seinäjoen JymyJussit'] = team_id_dict['Seinäjoen JymyJussit'] +  team_id_dict['Seinäjoen Maila-Jussit']
    team_id_dict['Kiteen Pallo'] = team_id_dict['Kiteen Pallo'] + team_id_dict['Kiteen Pallo -90']
    del team_id_dict['Seinäjoen Maila-Jussit']
    del team_id_dict['Kiteen Pallo -90']

    team_id_info = {}
    for values in team_id_dict.values():
        for value in values:
            team_id_info[value] = values[-1]

    all_pitcher_re24['team_id'] = all_pitcher_re24['team_id'].map(team_id_info)
    all_batter_re24['team_id'] = all_batter_re24['team_id'].map(team_id_info)
    all_made_runs['team_id'] = all_made_runs['team_id'].map(team_id_info)
    all_game_positions['team_id'] = all_game_positions['team_id'].map(team_id_info)

    # Save all results to ml folder
    save_to_pickle(all_game_stats, "ml", "game_stats.pickle")
    save_to_pickle(all_starting_squads, "ml", "starting_squads.pickle")
    save_to_pickle(all_batter_re24, "ml", "batter_re24.pickle")
    save_to_pickle(all_pitcher_re24, "ml", "pitcher_re24.pickle")
    save_to_pickle(all_game_results, "ml", "game_results.pickle" )
    save_to_pickle(all_game_positions, "ml", "game_positions.pickle" )
    save_to_pickle(all_made_runs, "ml", "made_runs.pickle")
    save_to_pickle(player_id_dict, "ml", "player_id_dict.pickle")
    save_to_pickle(team_id_info, "ml", "team_id_info.pickle")



# Initialize empty DataFrames for each type of data
#compress_all_season_data(season_ids)

#%%
###############################################################
# Start from here!

file_name = "../data/ml/player_id_dict.pickle"
with open(file_name, 'rb') as f:
    player_id_dict = pickle.load(f)

file_name = "../data/ml/team_id_info.pickle"
with open(file_name, 'rb') as f:
    team_id_info = pickle.load(f)

file_name = "../data/ml/game_stats.pickle"
with open(file_name, 'rb') as f:
    game_stats = pickle.load(f)
    for game in game_stats:
        game.home = team_id_info[game.home]
        game.away = team_id_info[game.away]


file_name = "../data/ml/starting_squads.pickle"
with open(file_name, 'rb') as f:
    starting_squads = pickle.load(f)

file_name = "../data/ml/batter_re24.pickle"
with open(file_name, 'rb') as f:
    batter_re24 = pickle.load(f)
    batter_re24 = batter_re24.sort_values('date', ascending=False)
    batter_re24['team_id'] = batter_re24['team_id'].map(team_id_info)
    batter_re24['player_id'] = batter_re24['player_id'].map(player_id_dict) 


file_name = "../data/ml/pitcher_re24.pickle"
with open(file_name, 'rb') as f:
    pitcher_re24 = pickle.load(f)
    pitcher_re24 = pitcher_re24.sort_values('date', ascending=False)
    pitcher_re24['team_id'] = pitcher_re24['team_id'].map(team_id_info)
    pitcher_re24['player_id'] = pitcher_re24['player_id'].map(player_id_dict) 

file_name = "../data/ml/game_results.pickle"
with open(file_name, 'rb') as f:
    game_results = pickle.load(f)
    game_results = game_results.sort_values('date', ascending=False)
    game_results['home_team'] = game_results['home_team'].map(team_id_info)
    game_results['away_team'] = game_results['away_team'].map(team_id_info)


file_name = "../data/ml/game_positions.pickle"
with open(file_name, 'rb') as f:
    game_positions = pickle.load(f)
    game_positions = game_positions.sort_values('date', ascending=False)
    game_positions['team_id'] = game_positions['team_id'].map(team_id_info)

file_name = "../data/ml/made_runs.pickle"
with open(file_name, 'rb') as f:
    made_runs = pickle.load(f)
    made_runs['game_date'] = pd.to_datetime(made_runs['game_date']).dt.tz_localize(None) 
    made_runs = made_runs.sort_values('game_date', ascending=False)
    made_runs['team_id'] = made_runs['team_id'].map(team_id_info)
    made_runs['player_id'] = made_runs['player_id'].map(player_id_dict) 

file_path = "../data/player_stats/player_info.pickle"
with open(file_path, 'rb') as f:
    player_stats = pickle.load(f)
    player_stats['team_id'] = player_stats['team_id'].map(team_id_info)
    player_stats['player_id'] = player_stats['player_id'].map(player_id_dict) 
#%%
game_stats_df = pd.DataFrame([
    {
        'id': game.id,
        'home': game.home,
        'away': game.away,
        'date': game.date,
        'result': game.result,
        'runs_home_first_period': game.runs_home_first_period,
        'runs_home_second_period': game.runs_home_second_period,
        'runs_home_super_inning': game.runs_home_super_inning,
        'runs_home_scoring_contest': game.runs_home_scoring_contest,
        'runs_away_first_period': game.runs_away_first_period,
        'runs_away_second_period': game.runs_away_second_period,
        'runs_away_super_inning': game.runs_away_super_inning,
        'runs_away_scoring_contest': game.runs_away_scoring_contes,
    }
    for game in game_stats
])

game_stats_df['date'] = pd.to_datetime(game_stats_df['date']).dt.tz_localize(None)


#%%
stat_names = [
    "player_id","homeruns", "homeruns_tries", "scorings", "scorings_tries", "runs", "runs_tries",
    "batpe_succeeded_0", "batpe_outs_0", "batpe_caughts_0", "batpe_tries_0", 
    "batpe_succeeded_1", "batpe_outs_1", "batpe_caughts_1", "batpe_tries_1",
    "batpe_succeeded_2", "batpe_outs_2", "batpe_caughts_2",
    "batpe_tries_2", "batpe_succeeded_3", "batpe_outs_3", "batpe_caughts_3",
    "batpe_tries_3", "batpe_total_succeeded", "batpe_total_outs", 
    "batpe_total_caughts", "batpe_total_tries", "batadv_succeeded",
    "batadv_caughts", "batadv_outs", "batadv_tries", "runpadv_succeeded",
    "runpadv_caughts", "runpadv_outs", "runpadv_tries", "runtadv_succeeded",
    "runtadv_caughts", "runtadv_out", "runtadv_tries", "turns_at_bat"
]

# Complete mapping: rate stat name -> (numerator column, denominator column)
rate_to_raw = {
    'home_run_percentage':          ('homeruns', 'homeruns_tries'),
    'scoring_percentage':           ('scorings', 'scorings_tries'),
    'run_percentage':               ('runs', 'runs_tries'),

    'batpe_succeeded_0_percentage': ('batpe_succeeded_0', 'batpe_tries_0'),
    'batpe_outs_0_percentage':      ('batpe_outs_0', 'batpe_tries_0'),
    'batpe_caughts_0_percentage':   ('batpe_caughts_0', 'batpe_tries_0'),

    'batpe_succeeded_1_percentage': ('batpe_succeeded_1', 'batpe_tries_1'),
    'batpe_outs_1_percentage':      ('batpe_outs_1', 'batpe_tries_1'),
    'batpe_caughts_1_percentage':   ('batpe_caughts_1', 'batpe_tries_1'),

    'batpe_succeeded_2_percentage': ('batpe_succeeded_2', 'batpe_tries_2'),
    'batpe_outs_2_percentage':      ('batpe_outs_2', 'batpe_tries_2'),
    'batpe_caughts_2_percentage':   ('batpe_caughts_2', 'batpe_tries_2'),

    'batpe_succeeded_3_percentage': ('batpe_succeeded_3', 'batpe_tries_3'),
    'batpe_outs_3_percentage':      ('batpe_outs_3', 'batpe_tries_3'),
    'batpe_caughts_3_percentage':   ('batpe_caughts_3', 'batpe_tries_3'),

    'batadv_succeeded_precentage':  ('batadv_succeeded', 'batadv_tries'),
    'batadv_caughts_percntage':     ('batadv_caughts', 'batadv_tries'),
    'batadv_outs_percentage':       ('batadv_outs', 'batadv_tries'),

    'runpadv_succeeded_percentage': ('runpadv_succeeded', 'runpadv_tries'),
    'runpadv_caughts_percentage':   ('runpadv_caughts', 'runpadv_tries'),
    'runpadv_outs_percentage':      ('runpadv_outs', 'runpadv_tries'),

    'runtadv_succeeded_percentage': ('runtadv_succeeded', 'runtadv_tries'),
    'runtadv_caughts_percentage':   ('runtadv_caughts', 'runtadv_tries'),
    'runtadv_out_percentage':       ('runtadv_out', 'runtadv_tries'),
}

# Step 1: compute league-wide prior for every rate stat
league_priors = {}
for rate_name, (num_col, denom_col) in rate_to_raw.items():
    total_num = player_stats[num_col].sum()
    total_denom = player_stats[denom_col].sum()
    league_priors[rate_name] = total_num / total_denom if total_denom > 0 else 0.0


# Step 2: shrinkage function
def shrink_rate(successes, tries, prior, prior_weight=20):
    """Shrink observed rate toward league prior, weighted by attempt count."""
    return (successes + prior_weight * prior) / (tries + prior_weight)

# Step 3: apply shrinkage to every rate stat, replacing the raw division
for rate_name, (num_col, denom_col) in rate_to_raw.items():
    player_stats[rate_name] = shrink_rate(
        player_stats[num_col],
        player_stats[denom_col],
        league_priors[rate_name],
        prior_weight=20
    )




#%%
# Infer what games to analyze. Drop all games that are first games for the team
#
stat_sample_size = 15
game_ml = []
for game in game_stats:
    home_team = team_id_info[game.home]
    away_team = team_id_info[game.away]
    game_id = game.id
    game_date = pd.to_datetime(game.date).to_datetime64()
    home_squad = starting_squads[
        (starting_squads["game_id"] == game_id) &
        (starting_squads["team_role"] == "home")
    ]

    away_squad = starting_squads[
        (starting_squads["game_id"] == game_id) &
        (starting_squads["team_role"] == "away")
    ]

    home_team_pitcher_id = home_squad[home_squad['def_pos'] == "L"]['player_id'].values[0]
    away_team_pitcher_id = away_squad[away_squad['def_pos'] == "L"]['player_id'].values[0]

    home_last_game_ids = (game_results[
        (game_results['date'] < game_date) & 
        ((game_results['home_team'] == home_team) |
         (game_results['away_team'] == home_team))
    ]).head(stat_sample_size)['game_id'].values

    away_last_game_ids = (game_results[
        (game_results['date'] < game_date) & 
        ((game_results['home_team'] == away_team) |
         (game_results['away_team'] == away_team))
    ]).head(stat_sample_size)['game_id'].values

    if(len(home_last_game_ids) != 0 or len(away_last_game_ids) != 0):
        home_team_pitcher_re24 = (pitcher_re24[
            (pitcher_re24['date'] < game_date) &
            (pitcher_re24['player_id'] == home_team_pitcher_id)
            ])
        
        away_team_pitcher_re24 = (pitcher_re24[
            (pitcher_re24['date'] < game_date) &
            (pitcher_re24['player_id'] == away_team_pitcher_id) 
            ])
        if(len(home_team_pitcher_re24) != 0 or len(away_team_pitcher_re24) != 0):
            game_ml.append(game)
    


#%%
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


stat_sample_size = 30
short_trend_sample_size = 10
long_trend_sample_size = 30
for game in tqdm(game_ml, desc = "Processing games"):
    game_id = game.id
    home_team = team_id_info[game.home]
    away_team = team_id_info[game.away]
    game_date = pd.to_datetime(game.date).to_datetime64()

    home_squad = starting_squads[
        (starting_squads["game_id"] == game_id) &
        (starting_squads["team_role"] == "home")
    ]

    away_squad = starting_squads[
        (starting_squads["game_id"] == game_id) &
        (starting_squads["team_role"] == "away")
    ]
    home_team_pitcher_id = home_squad[home_squad['def_pos'] == "L"]['player_id'].values[0]
    away_team_pitcher_id = away_squad[away_squad['def_pos'] == "L"]['player_id'].values[0]
    

    home_last_game_ids = (game_results[
        (game_results['date'] < game_date) & 
        ((game_results['home_team'] == home_team) |
         (game_results['away_team'] == home_team))
    ]).head(stat_sample_size)['game_id'].values
    
    away_last_game_ids = (game_results[
        (game_results['date'] < game_date) & 
        ((game_results['home_team'] == away_team) |
         (game_results['away_team'] == away_team))
    ]).head(stat_sample_size)['game_id'].values

    season_games = game_stats_df[game_stats_df['date'] < game_date]

    season_games_home = season_games[
        (season_games['home'] == home_team) | (season_games['away'] == home_team)
    ]

    season_games_away = season_games[
        (season_games['home'] == away_team) | (season_games['away'] == away_team)
    ]

    home_pwt = calculate_pwps(game_stats_df, home_team, stat_sample_size)
    away_pwt = calculate_pwps(game_stats_df, away_team, stat_sample_size)

    

    game_result = game.result
    season_results.append(game_result)

    wob = game.weather_obs
    if len(wob) > 1:
        wob = ["".join(wob)]
    weather_obs.append([wob])

    # Team trends
    home_team_trend = (game_results[
            (game_results['date'] < game_date) &
            ((game_results['home_team'] == home_team) |
            (game_results['away_team'] == home_team)) ])
    
    home_team_trend = (((home_team_trend['home_team'] == home_team) &
        (home_team_trend['game_result'] == 1)) |
        ((home_team_trend['away_team'] == home_team) &
        (home_team_trend['game_result'] == 0))).astype(int)
    
    home_team_home_trend = (game_results[
            (game_results['home_team'] == home_team) &
            (game_results['date'] < game_date)])
    
    home_team_home_trend = (home_team_home_trend['game_result'] == 1).astype(int)
    
    home_team_trend = [home_team_trend[0:short_trend_sample_size].mean(),
                       home_team_trend[0:long_trend_sample_size].mean(),
                       home_team_home_trend[0:short_trend_sample_size].mean(),
                       home_team_home_trend[0:long_trend_sample_size].mean()]
    home_team_trend = [home_pwt['pwt']]
    
    home_team_trend = np.nan_to_num(home_team_trend, nan=0, posinf=0, neginf=0)
    
    away_team_trend = (game_results[
            ((game_results['home_team'] == away_team) |
            (game_results['away_team'] == away_team)) & 
            (game_results['date'] < game_date)])
    
    away_team_trend = (((away_team_trend['home_team'] == away_team) &
        (away_team_trend['game_result'] == 1)) |
        ((away_team_trend['away_team'] == away_team) &
        (away_team_trend['game_result'] == 0))).astype(int)

    away_team_away_trend = (game_results[
            (game_results['away_team'] == away_team) &
            (game_results['date'] < game_date)])
    
    away_team_away_trend = (away_team_away_trend['game_result'] == 0).astype(int)
    
    away_team_trend = [
        away_team_trend[0:short_trend_sample_size].mean(),
        away_team_trend[0:long_trend_sample_size].mean(),
        away_team_away_trend[0:short_trend_sample_size].mean(),
        away_team_away_trend[0:long_trend_sample_size].mean()
    ]

    away_team_trend = np.nan_to_num(away_team_trend, nan=0, posinf=0, neginf=0)
    away_team_trend = [away_pwt['pwt']]

    is_playoff = int(
        game_results.loc[
            game_results["game_id"] == game_id, "phase"
        ].iloc[0] == 2
    )
    series_game_number = 0
    home_team_series_win = 0
    away_team_series_win = 0
    if(is_playoff == 1):
        game_date2 = game_results.loc[
            game_results["game_id"] == game_id, "date"
        ].iloc[0]

        game_year = game_date2.year
        recent_head_to_head = game_results[(
            ((game_results["home_team"] == home_team) &
            (game_results["away_team"] == away_team)
            ) |
            ((game_results["home_team"] == away_team) &
            (game_results["away_team"] == home_team)
            )
        )]
        recent_head_to_head = recent_head_to_head[
            recent_head_to_head["date"] < game_date
        ]
        recent_playoff = recent_head_to_head[
            (recent_head_to_head["date"].dt.year == game_year) &
            (recent_head_to_head["phase"] == 2)  
        ]
        # when no existing rows, the game is first
        series_game_number = recent_playoff.shape[0] + 1
        home_team_series_win = recent_playoff[
            (
                (recent_playoff["home_team"] == home_team) &
                (recent_playoff["game_result"] == 1)
            ) |
            (
                (recent_playoff["away_team"] == home_team) &
                (recent_playoff["game_result"] == 0)
            )
        ].shape[0]
        away_team_series_win = recent_playoff[
            (
                (recent_playoff["home_team"] == away_team) &
                (recent_playoff["game_result"] == 1)
            ) |
            (
                (recent_playoff["away_team"] == away_team) &
                (recent_playoff["game_result"] == 0)
            )
        ].shape[0]

    all_game_trends.append(
        np.concatenate([
            [series_game_number],
            [home_team_series_win],
            [away_team_series_win],
            home_team_trend,
            away_team_trend
        ]
    ))

    # home team batter id's
    home_team_player_ids = (starting_squads[
        (starting_squads['game_id'] == game_id) & 
        (starting_squads['team_role'] == "home")]
        .sort_values("att_pos"))['player_id'].values

    # away team batter id's
    away_team_player_ids = starting_squads[
        (starting_squads['game_id'] == game_id) & 
        (starting_squads['team_role'] == "away")]['player_id'].values
    
    home_team_positions_against = (game_positions[
    (game_positions['game_id'].isin(home_last_game_ids)) &
    (game_positions['team_id'] != home_team)] # Want to check positions AGAINST
        .groupby('Position')
        .mean()
        .reset_index())['percentage'].values
    
    away_team_positions_against = (game_positions[
    (game_positions['game_id'].isin(away_last_game_ids)) &
    (game_positions['team_id'] != away_team)]
        .groupby('Position')
        .mean()
        .reset_index())['percentage'].values
    
    home_team_runs_against = (made_runs[
        made_runs['game_id'].isin(home_last_game_ids) &
        made_runs['team_id'] != home_team]
        .groupby('position')
        .mean()
        .reset_index()['made_runs']).values
    
    away_team_runs_against = (made_runs[
        made_runs['game_id'].isin(away_last_game_ids) &
        made_runs['team_id'] != away_team] 
        .groupby('position')
        .mean()
        .reset_index()['made_runs']).values

    home_team_made_runs = (made_runs[
        (made_runs['game_date'] < game_date) &
        (made_runs['player_id'].isin(home_team_player_ids))
    ])

    home_team_made_runs = (home_team_made_runs.sort_values('game_date', ascending=False)
        .head(stat_sample_size)
        .groupby('position')
        .mean()
        .reset_index()['made_runs']).values

    away_team_made_runs = (made_runs[
        (made_runs['game_date'] < game_date) &
        (made_runs['player_id'].isin(away_team_player_ids))
    ])

    away_team_made_runs = (away_team_made_runs.sort_values('game_date', ascending=False)
        .head(stat_sample_size)
        .groupby('position')
        .mean()
        .reset_index()['made_runs']).values
    
    home_team_pitcher_re24 = (pitcher_re24[
        (pitcher_re24['date'] < game_date) &
        (pitcher_re24['player_id'] == home_team_pitcher_id)
        ])
    
    away_team_pitcher_re24 = (pitcher_re24[
        (pitcher_re24['date'] < game_date) &
        (pitcher_re24['player_id'] == away_team_pitcher_id) 
        ])
    
    home_team_batter_re24 = (batter_re24[
        (batter_re24['date'] < game_date) &
        (batter_re24['player_id'].isin(home_team_player_ids))
        ])
    
    sort_array = fix_nan_array(home_team_player_ids)
    home_team_batter_re24 = sort_pd_by_array(home_team_batter_re24, sort_array)

    away_team_batter_re24 = (batter_re24[
        (batter_re24['date'] < game_date) &
        (batter_re24['player_id'].isin(away_team_player_ids))
        ])
    sort_array = fix_nan_array(away_team_player_ids)
    away_team_batter_re24 = sort_pd_by_array(away_team_batter_re24, sort_array)

    home_team_pitcher = (game_positions[
        (game_positions['team_id'] == home_team) &
        (game_positions['date'] < game_date)
        ]
        .sort_values('date', ascending=False)
        .groupby('Position')
        .mean())
    
    # away team pitcher stats
    away_team_pitcher = (game_positions[
        (game_positions['team_id'] == away_team) &
        (game_positions['date'] < game_date)
        ]
        .sort_values('date', ascending=False)
        .groupby('Position')
        .mean())

    home_team_batter_stats = (
        player_stats[
            (player_stats['player_id'].isin(home_team_player_ids)) &
            (player_stats['match_date'] < game_date)
        ]
        .sort_values('match_date', ascending=False)
        # TODO fix this
        #.sort_values("offensive_position")
        .groupby('player_id')
        .head(stat_sample_size)[stat_names] 
        .fillna(0)
    )

    away_team_batter_stats = (
        player_stats[
            (player_stats['player_id'].isin(away_team_player_ids)) &
            (player_stats['match_date'] < game_date)
        ]
        .sort_values('match_date', ascending=False)
        #.sort_values("offensive_position")
        .groupby('player_id')
        .head(stat_sample_size)[stat_names] 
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


    home_batter_flatten = np.concatenate(
        (home_batter_flatten, home_batter_re24_stats, home_team_made_runs), axis = 0
    )
    away_batter_flatten = np.concatenate(
        (away_batter_flatten, away_batter_re24_stats, away_team_made_runs), axis = 0
    )

    home_pitcher_flatten = np.concatenate(
        (home_pitcher_flatten, home_pitcher_re24_stats,
         home_team_runs_against, home_team_positions_against
        ), axis = 0
    )
    away_pitcher_flatten = np.concatenate((away_pitcher_flatten, away_pitcher_re24_stats,
                                           away_team_runs_against, away_team_positions_against),
                                           axis = 0)

    all_home_batters.append(home_batter_flatten)
    all_away_batters.append(away_batter_flatten)

    all_home_pitchers.append(home_pitcher_flatten)
    all_away_pitchers.append(away_pitcher_flatten)


#%%

# Target length for each array
target_length = max(len(x) for x in all_home_batters + all_away_batters)

# Pad each array to the target length
all_home_batters = [
    np.concatenate([batter, np.zeros(max(0, target_length - len(batter)))]) for batter in all_home_batters
]

# Stack arrays vertically
all_home_batters = np.vstack(all_home_batters)

all_away_batters = [
    np.concatenate([batter, np.zeros(max(0, target_length - len(batter)))]) for batter in all_away_batters
]
all_away_batters = np.vstack(all_away_batters)

weather_obs = np.array(weather_obs).reshape(-1,1)
encoder = OneHotEncoder(sparse=False)
weather_one_hot = encoder.fit_transform(weather_obs)

pitcher_target_length = max(len(x) for x in all_home_pitchers + all_away_pitchers)  # should be 32

all_home_pitchers = [
    np.concatenate([p, np.zeros(max(0, pitcher_target_length - len(p)))]) for p in all_home_pitchers
]
all_home_pitchers = np.vstack(all_home_pitchers)

all_away_pitchers = [
    np.concatenate([p, np.zeros(max(0, pitcher_target_length - len(p)))]) for p in all_away_pitchers
]
all_away_pitchers = np.vstack(all_away_pitchers)


season_results = np.array(season_results)
all_game_trends = np.vstack(all_game_trends)
all_game_trends = np.concatenate([all_game_trends, weather_one_hot], axis = 1)


# form hit squarer for batters
# %%
np.random.seed(42)
# Parameters
hidden_size = 64      # was 1 — this was collapsing all batter/pitcher interaction info to a scalar
embedding_size = 10    # was output_size — this now only controls the encoder embedding dimension

n = len(season_results)
train_n = int(n * 0.8)

train_ind = np.arange(train_n)
test_ind = np.arange(train_n, n)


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
model = CompeteNet(hidden_size=hidden_size, embedding_size=embedding_size)

model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.005),
              loss=tf.keras.losses.BinaryCrossentropy(),
              metrics=['accuracy'])

# Train the model
# Train the model
#  xhb, xab, xhp, xap, xhbr, xabr, xhpr, xapr, vht = inputs

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True
)

history = model.fit(
    [xhb_train, xab_train, xhp_train, xap_train, vht_train],
    y_train,
    epochs=100,  # let it run longer — early stopping will cut it off
    validation_split=0.3,
    callbacks=[early_stop]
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
from sklearn.metrics import classification_report, confusion_matrix
y_pred = (model.predict([xhb_test, xab_test, xhp_test, xap_test, vht_test]) > 0.5).astype(int)
print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
# %%

# validation
made_runs[(made_runs.team_id == 1529) & (made_runs.game_id == 42600)][["made_runs"]].sum()
made_runs_2022 = made_runs[made_runs["game_date"].dt.year == 2022].copy()
# %%
