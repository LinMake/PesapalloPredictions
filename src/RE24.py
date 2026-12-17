#%%
import os
current_file_directory = os.path.dirname(os.path.abspath(__file__))

# Change the working directory to the script's location
# os.chdir(current_file_directory)
import pickle
import numpy as np
import pandas as pd
from event_handler import flatten, convert_to_binary
import pandas as pd
from help_functions import save_to_pickle
from player_datagathering import update_player_id
from game import Game
from player_datagathering import update_pd_player_ids, update_player_id


# %%
#file_path = "../data/games/game_info_347.pickle"
#with open(file_path, 'rb') as f:
#    game_stats = pickle.load(f)

#file_name = "player_stats.pickle"
#with open(file_name, 'rb') as f:
#    player_stats = pickle.load(f)

#file_name = "player_ids.pickle"
#with open(file_name, 'rb') as f:
#    player_ids = pickle.load(f)
#player_ids = np.array(player_ids) # From stats
#player_ids_pd = pd.DataFrame(player_ids, columns=["player_id","team"])

#file_name = 'hit_evaluation.pickle'
#with open(file_name, 'rb') as f:
#    hits = pickle.load(f)

#file_path = "../data/meta/meta_stats_347.pickle"
#with open(file_path, 'rb') as f:
#    meta_stats = pickle.load(f)

#file_name = "../data/games/starting_squads_347.pickle"
#with open(file_name, 'rb') as f:
#    starting_squads = pickle.load(f)
#    starting_squads = update_pd_player_ids(starting_squads)

#file_name = "../data/player_stats/re24_pitcher_stats_season_347.pickle"
#with open(file_name, 'rb') as f:
#    pitcher_re24 = pickle.load(f)
#    pitcher_re24 = pd.DataFrame(pitcher_re24, 
#                                columns=['team_id', 'player_id','game_id','date','x','y','re24'])
#    pitcher_re24['date'] = pd.to_datetime(pitcher_re24['date']).dt.tz_localize(None)
#    pitcher_re24['x'] = pd.to_numeric(pitcher_re24['x']).astype(int)
#    pitcher_re24['y'] = pd.to_numeric(pitcher_re24['y']).astype(int)
#    pitcher_re24 = update_pd_player_ids(pitcher_re24)


#file_name = "../data/player_stats/re24_batter_stats_season_347.pickle"
#with open(file_name, 'rb') as f:
#    batter_re24 = pickle.load(f)
#    batter_re24 = pd.DataFrame(batter_re24, 
#                                columns=['team_id', 'player_id','game_id','date','x','y','re24'])
#    batter_re24['date'] = pd.to_datetime(batter_re24['date']).dt.tz_localize(None)
#    batter_re24['x'] = pd.to_numeric(batter_re24['x']).astype(int)
#    batter_re24['y'] = pd.to_numeric(batter_re24['y']).astype(int)
#    batter_re24 = update_pd_player_ids(batter_re24)


#%%
def convert_base_placement(situation):
    '''
        Figure out the baseball base situation
    Args:
        situation ([int]): Base situation in list format 

    Returns:
        string: Base situation in string format

    Exmple:
        convert_base_situation([8521,None,None])
        output : "one"

        convert_base_situation([1259,None,2342])
        output : "one-three"
    
    '''
    
    if situation[0] == situation[1] == situation[2] == None:
        return '000'
    elif situation[1] == situation[2] == None:
        return '100'
    elif situation[0] == situation[2] == None:
        return '010'
    elif situation[0] == situation[1] == None:
        return '001'
    elif situation[2] == None:
        return '110'
    elif situation[1] == None:
        return '101'
    elif situation[0] == None:
        return '011'
    else:
        return '111' 

def get_re24_stats(df, sample_size = 30):
    empty = {'base_situation': ['000', '100', '010', '001',
                                '110', '101', '011', '111'],
            're24': [0, 0, 0, 0, 0, 0, 0, 0]}

    empty_df = pd.DataFrame(empty)

    stats_df = (df.sort_values('date', ascending=False)
              .head(sample_size) # include last sample_size games
              .groupby('base_situation')
              .mean()
              .reset_index()[['base_situation', 're24']])
    
    result_df = pd.merge(empty_df, stats_df, on='base_situation',
                          how='left', suffixes=('_empty', '_stats'))
    result_df['re24_stats'] = result_df['re24_stats'].fillna(0)
    stats = result_df['re24_stats'].values
    return stats

def get_re24_batter_stats(df):
    batter_stats = np.stack(
        df.groupby('player_id').apply(get_re24_stats).values
    ).flatten() # type: ignore
    # what the fuck is this number..
    if len(batter_stats) != 96:
        batter_stats = (np.concatenate((batter_stats,
                                        np.zeros(96 - len(batter_stats))),
                                        axis = 0))

    return batter_stats


def get_re24_heatmap(df):
    heatmap = np.histogram2d(df['x'], df['y'], 
                                    bins=[20, 20], weights=df['re24'])[0]
    counts = np.histogram2d(
        df['x'], df['y'],
        bins=[20, 20] )[0]
    
    heatmap = np.where(counts > 0, heatmap / counts, 0)
    #heatmap = np.divide(heatmap, counts, out=np.zeros_like(heatmap), where=counts > 0)
    return(heatmap)

def get_batter_re24_heatmap(df):

    home_batter_re24_heatmap = np.stack(
        df.groupby('player_id').apply(get_re24_heatmap).values
    )
    # No data for 12 players 
    if len(home_batter_re24_heatmap) != 12:
        additiona_heatmaps = np.zeros([12 - len(home_batter_re24_heatmap),20,20])
        home_batter_re24_heatmap = np.concatenate([home_batter_re24_heatmap, additiona_heatmaps],
                                                  axis = 0)
    return home_batter_re24_heatmap


# Helper function to construct descriptive key names
def get_key(game, team, period, inning):
    team_str = "home" if team == game.home else "away"
    period_str = ["first", "second", "third","fourth"][period]
    inning_str = ["first", "second", "third", "fourth"][inning]
    return f"{team_str}_{period_str}_period_{inning_str}_inning"

def get_game_inning_res(game):
    # Initialize inning_dict with descriptive string keys
    home_team = game.home
    away_team = game.away

    # Initialize the inning_dict with descriptive keys
    inning_dict = {
        get_key(game, home_team, 0, 0): 0,
        get_key(game, away_team, 0, 0): 0,
        get_key(game, home_team, 0, 1): 0,
        get_key(game, away_team, 0, 1): 0,
        get_key(game, home_team, 0, 2): 0,
        get_key(game, away_team, 0, 2): 0,
        get_key(game, home_team, 0, 3): 0,
        get_key(game, away_team, 0, 3): 0,
        get_key(game, home_team, 1, 0): 0,
        get_key(game, away_team, 1, 0): 0,
        get_key(game, home_team, 1, 1): 0,
        get_key(game, away_team, 1, 1): 0,
        get_key(game, home_team, 1, 2): 0,
        get_key(game, away_team, 1, 2): 0,
        get_key(game, home_team, 1, 3): 0,
        get_key(game, away_team, 1, 3): 0,
        get_key(game, home_team, 2, 0): 0, # super
        get_key(game, away_team, 2, 0): 0, # super
        get_key(game, away_team, 3, 0): 0, # kot
        get_key(game, away_team, 3, 0): 0, # kot
    }

    # Loop through game events
    for event in game.meta_stats:
        # Check if the event is of interest
        if event['groupType'] == 'o':
            team = event['team']
            period = event['period']
            inning = event['inning']
            
            # Loop through sub-events
            for ev in event['events']:
                if is_run_pitcher(ev['texts']):
                    # Get the descriptive key
                    key = get_key(game, team, period, inning)
                    # Increment the count for the corresponding team, period, and inning
                    inning_dict[key] += 1
    
    return inning_dict


def is_run_batter(texts):
    '''check in run has happened by batter'''
    advance = False
    home_base = False
    for t in texts:
        if isinstance(t, dict):  # Check if t is a dictionary
            # Check if 'eteni' is in the dictionary values
            if "eteni" in t.values():
                advance = True
            if any('sai vapaataipaleen väärien syöttöjen johdosta' in str(e) for e in t.values()):
                advance = True
            # Check if 'löi kunnarin!' is a value associated with a key
            if 'löi kunnarin!' in t.values():  # Corrected to check values of dict
                home_base = advance = True
        elif isinstance(t, str):  # Check if t is a string
            # Check if 'kotipesään' is in the string or equals the string
            if 'kotipesään' in t or 'kotipesään' == t:
                home_base = True
    return(advance and home_base)

def is_run_pitcher(texts):
    '''check in run has caused by pitcher'''
    advance = False
    home_base = False
    for t in texts:
        if isinstance(t, dict):  # Check if t is a dictionary
            # Check if 'eteni' is in the dictionary values
            if any('eteni' in str(e) for e in t.values()):
                advance = True
            if any('karkasi' in str(e) for e in t.values()):
                advance = True
            if any('sai vapaataipaleen väärien syöttöjen johdosta' in str(e) for e in t.values()):
                advance = True
            # Check if 'löi kunnarin!' is a value associated with a key
            if 'löi kunnarin!' in t.values():  # Corrected to check values of dict
                home_base = advance = True
        elif isinstance(t, str):  # Check if t is a string
            # Check if 'kotipesään' is in the string or equals the string
            if 'kotipesään' == t:
                home_base = True
            
    return(advance and home_base)

def is_runner_at_3(base_situation):
    if(len(base_situation) != 3):
        return False
    if base_situation[2] is not None:
        return True
    else:
        return False

def is_out_batter(texts):
    '''check if out has happened by batter'''
    is_out = False
    for t in texts:
        if isinstance(t, dict):  # Check if t is a dictionary
            if "paloi" in t.values():
                is_out = True
    return is_out

def is_out_pitcher(texts):
    '''check if out has happened by pitcher'''
    is_out = False
    for t in texts:
        if isinstance(t, dict):  # Check if t is a dictionary
            if any('paloi' in str(e) for e in t.values()):
                is_out = True
    return is_out

def collect_re24_data(game, pitcher = False):
    '''This function collects the data for RE24 matrix of batters or pitchers'''

    current_team = 0
    all_outbreaks = []
    home_team = game.home
    away_team = game.away
    inning_res = get_game_inning_res(game)
    scoreboard = {home_team : 0,
                away_team : 0}
    outboard = {home_team : 0,
                away_team : 0}
    for event in game.meta_stats:

        # interesting event
        if event['groupType'] == 'o':
            team = event['team']
            # Inning change every time the team changes
            if team != current_team:
                current_team = team
                outboard[home_team] = 0
                outboard[away_team] = 0
                scoreboard[home_team] = 0
                scoreboard[away_team] = 0
            runners_at_bases_start = event['events'][0]['runnersAtBases'][1:4]
            period = event['period']
            inning = event['inning']

            for ev in event['events']: 
                if pitcher:
                    if is_run_pitcher(ev['texts']):
                        scoreboard[team] = scoreboard[team] + 1
                    if is_out_pitcher(ev['texts']):
                        outboard[team] = outboard[team] + 1
                else:    
                    if is_run_batter(ev['texts']):
                        scoreboard[team] = scoreboard[team] + 1 
                    if is_out_batter(ev['texts']):
                        outboard[team] = outboard[team] + 1
                    
                for text in ev['texts']:
                    if type(text) is dict:
                        if text['type'] == "player":
                            team = text['team']

            # infer the score related to inning
            if team == home_team:
                if period == 0:
                    if inning == 0:
                        result = inning_res['home_first_period_first_inning'] - scoreboard[home_team]
                    elif inning == 1:
                        result = inning_res['home_first_period_second_inning'] - scoreboard[home_team]
                    elif inning == 2:
                        result = inning_res['home_first_period_third_inning'] - scoreboard[home_team]
                    else:
                        result = inning_res['home_first_period_fourth_inning'] - scoreboard[home_team]
                elif period == 1:
                    if inning == 0:
                        result = inning_res['home_second_period_first_inning'] - scoreboard[home_team]
                    elif inning == 1:
                        result = inning_res['home_second_period_second_inning'] - scoreboard[home_team]
                    elif inning == 2:
                        result = inning_res['home_second_period_third_inning'] - scoreboard[home_team]
                    else:
                        result = inning_res['home_second_period_fourth_inning'] - scoreboard[home_team]
                # add super inning later..
                else:
                    pass
            else:
                if period == 0:
                    if inning == 0:
                        result = inning_res['away_first_period_first_inning'] - scoreboard[away_team]
                    elif inning == 1:
                        result = inning_res['away_first_period_second_inning'] - scoreboard[away_team]
                    elif inning == 2:
                        result = inning_res['away_first_period_third_inning'] - scoreboard[away_team]
                    else:
                        result = inning_res['away_first_period_fourth_inning'] - scoreboard[away_team]
                elif period == 1:
                    if inning == 0:
                        result = inning_res['away_second_period_first_inning'] - scoreboard[away_team]
                    elif inning == 1:
                        result = inning_res['away_second_period_second_inning'] - scoreboard[away_team]
                    elif inning == 2:
                        result = inning_res['away_second_period_third_inning'] - scoreboard[away_team]
                    else:
                        result = inning_res['away_second_period_fourth_inning'] - scoreboard[away_team]
                else:
                    pass

            if period in [0,1] and outboard[team] < 3:
                outbreaks = {
                    'bases_beginning':[],
                    'strike_out': outboard[team],
                    'result' : result
                }
                bases_beginning = [convert_to_binary(x) for x in runners_at_bases_start]
                outbreaks['bases_beginning'] = bases_beginning
                all_outbreaks.append(flatten(list(outbreaks.values())))
    return all_outbreaks

def get_pitcher_id(squad):
    '''return pitcher id from game.homesquad or game.away_squad'''
    res = [pl for pl in squad if pl[3] == 'L'][0]
    id = res[0] if res else None
    return id


def calculate_RE24_simple(game, pitcher = False ):
    '''Switched to more simpler one'''
    if pitcher:
        file_path = "../data/player_stats/re24_pitcher.pickle"
        with open(os.path.join(current_file_directory, file_path), 'rb') as f:
            re24 = pickle.load(f)
    else:
        file_path = "../data/player_stats/re24_batter.pickle"
        with open(os.path.join(current_file_directory, file_path), 'rb') as f:
            re24 = pickle.load(f)
    home_squad = game.home_squad
    away_squad = game.away_squad
    home_pitcher = home_squad[home_squad['def_pos'] == 'L']['player_id'].values[0]
    away_pitcher = away_squad[away_squad['def_pos'] == 'L']['player_id'].values[0]

    hit_evaluation = []
    current_team = 0
    home_team = game.home
    away_team = game.away
    game_id = game.id
    game_date = game.date
    outboard = {home_team : 0,
                away_team : 0}

    for event in game.meta_stats:
        if event['groupType'] == 'o':
            boring_event = event['events'][0]['texts'][0] == "Lyöntivuorossa"
            team = event['team']
            period = event['period']
            # Inning change!
            if team != current_team:
                current_team = team
                outboard[home_team] = 0
                outboard[away_team] = 0
            if boring_event:
                base_situation_start = convert_base_placement(event['events'][0]['runnersAtBases'][1:4])
            else:
                player_runs = 0
                re24_value = 0
                batter = event['batter']
                # Currently want to inlucde stats only related to normal game periods 
                if period in [0,1]:
                    events_length = len(event['events'])
                    base_situation_end = convert_base_placement(event['events'][events_length-1]['runnersAtBases'][1:4])
                    batter = event['batter']
                    # calculate possible runs and outs
                    for ev in event['events']:
                        if is_run_pitcher(ev['texts']):
                            player_runs +=1 
                        if is_out_batter(ev['texts']):
                            outboard[team] = outboard[team] + 1

                    # if third out, position is negative
                    if outboard[team] > 2:
                        re24_value_raw = float(re24.loc[(re24['base_situation'] == base_situation_end) & (re24['outs'] == 2), 
                                                                        'run_expectancy'
                                                    ].values)
                        re24_value = (re24_value_raw * -1) + player_runs
                        
                    else:
                        re24_start = re24.loc[(re24['base_situation'] == base_situation_start) & (re24['outs'] == outboard[team]), 
                                                                        'run_expectancy'
                                                    ].values + player_runs 

                        re24_end = re24.loc[
                            (re24['base_situation'] == base_situation_end) & (re24['outs'] == outboard[team]), 
                                                'run_expectancy'
                            ].values + player_runs 
                        re24_value = float(re24_end - re24_start)

                    # if pitcher, use complement of calculated re24
                    if pitcher:
                        if team == home_team:
                            hit_evaluation.append([team, home_pitcher, game_id,
                                                   game_date,base_situation_start, -re24_value])
                        else:
                            hit_evaluation.append([team, away_pitcher, game_id,
                                                   game_date,base_situation_start, -re24_value])

                    else:
                        hit_evaluation.append([team, batter, game_id,
                                               game_date, base_situation_start, re24_value])
    return hit_evaluation

def calculate_RE24(game, pitcher = False):
    '''calculate re24 for every batter hit or pitcher throw of the game
    Args:
        id (int): The player id  

    Returns:
        int: player id (updated or not)
    '''

    # Should these be over season?
    if pitcher:
        file_path = "../data/player_stats/re24_pitcher.pickle"
        with open(os.path.join(current_file_directory, file_path), 'rb') as f:
            re24 = pickle.load(f)
    else:
        file_path = "../data/player_stats/re24_batter.pickle"
        with open(os.path.join(current_file_directory, file_path), 'rb') as f:
            re24 = pickle.load(f)

    home_squad = game.home_squad
    away_squad = game.away_squad
    home_pitcher = home_squad[home_squad['def_pos'] == 'L']['player_id'].values[0]
    away_pitcher = away_squad[away_squad['def_pos'] == 'L']['player_id'].values[0]

    hit_evaluation = []
    current_team = 0
    home_team = game.home
    away_team = game.away
    game_id = game.id
    game_date = game.date
    outboard = {home_team : 0,
                away_team : 0}
    
    for event in game.meta_stats:
        if event['groupType'] == 'o':
            team = event['team']
            # Inning change!
            if team != current_team:
                current_team = team
                outboard[home_team] = 0
                outboard[away_team] = 0
            if event['hit'] is not None:
                period = event['period']
                player_runs = 0
                re24_value = 0
                batter = event['batter']
                x = event['hit']['x']
                y = event['hit']['y']
                # Currently want to inlucde stats only related to normal game periods 
                if period in [0,1]:
                    base_situation_start = convert_base_placement(event['events'][0]['runnersAtBases'][1:4])
                    events_length = len(event['events'])
                    base_situation_end = convert_base_placement(event['events'][events_length-1]['runnersAtBases'][1:4])
                    batter = event['batter']
                    # calculate possible runs and outs
                    for ev in event['events']:
                        if is_run_pitcher(ev['texts']):
                            player_runs +=1 
                        if is_out_batter(ev['texts']):
                            outboard[team] = outboard[team] + 1
                    # if third out, position is negative
                    if outboard[team] > 2:
                        re24_value_raw = float(re24.loc[(re24['base_situation'] == base_situation_end) & (re24['outs'] == 2), 
                                                                        'run_expectancy'
                                                    ].values)
                        re24_value = (re24_value_raw * -1) + player_runs
                        
                    else:
                        re24_start = re24.loc[(re24['base_situation'] == base_situation_start) & (re24['outs'] == outboard[team]), 
                                                                        'run_expectancy'
                                                    ].values + player_runs 

                        re24_end = re24.loc[
                            (re24['base_situation'] == base_situation_end) & (re24['outs'] == outboard[team]), 
                                                'run_expectancy'
                            ].values + player_runs 
                        re24_value = float(re24_end - re24_start)
                    # if pitcher, use complement of calculated re24
                    if pitcher:
                        if team == home_team:
                            hit_evaluation.append([team, home_pitcher, game_id,
                                                game_date, x, y, -re24_value])
                        else:
                            hit_evaluation.append([team, away_pitcher, game_id,
                                                game_date, x, y, -re24_value])

                    else:
                        hit_evaluation.append([team, batter, game_id,
                                            game_date, x, y, re24_value])
    return(hit_evaluation)

def calculate_season_re24_matrix(season, phase, pitcher = False):
    '''Calculate season re24 matrix
    Args:
        season (int): The season id
        pitcher (bool): True if pitcher stats, False if batter stats
        save (bool): Are the results save to player stats folder  

    Returns:
        pd: pandas dataframe for calculating re24 for hit
    ''' 
    file_path = f"../data/games/game_info_{season}_{phase}.pickle"
    with open(os.path.join(current_file_directory, file_path), 'rb') as f:
        game_stats = pickle.load(f)
    season_hits = []
    if pitcher:
        for game in game_stats:
            season_hits.append(collect_re24_data(game, pitcher = True))
    else:
        for game in game_stats:
            season_hits.append(collect_re24_data(game, pitcher = False))

    season_hits_np = np.array(flatten(season_hits))
    unique_rows, counts = np.unique(season_hits_np, axis=0, return_counts=True)
    np_counts = np.column_stack((unique_rows, counts))
    df = pd.DataFrame(np_counts, columns=['1st', '2nd', '3rd', 'outs', 'runs_remaining', 'count'])

    # Create a 'base_situation' column that encodes the base situation (e.g., '010' for a runner on 2nd base)
    df['base_situation'] = df[['1st', '2nd', '3rd']].astype(int).astype(str).agg(''.join, axis=1)

    # Group by base_situation and outs, and compute the weighted average of runs_remaining using counts as weights
    re24 = df.groupby(['base_situation', 'outs']).apply(
           lambda g: np.average(g['runs_remaining'], weights=g['count'])
            ).reset_index(name='run_expectancy')
    
    if pitcher:
        file_name = f're24_pitcher_season_{season}_{phase}.pickle'
    else:
        file_name = f're24_batter_season_{season}_{phase}.pickle'
    save_to_pickle(re24, "player_stats", file_name)


def calculate_season_player_re24(season, phase, pitcher = False):
    '''Calculate all player re24 stats during sesason'''

    # season games
    file_path = f"../data/games/game_info_{season}_{phase}.pickle"
    with open(os.path.join(current_file_directory, file_path), 'rb') as f:
        game_stats = pickle.load(f)

    re24_stats = []

    for game in game_stats:
        if pitcher:
            re24_stats = re24_stats + calculate_RE24_simple(game, pitcher=True)
        else:
            re24_stats = re24_stats + calculate_RE24_simple(game, pitcher=False)

    
    if pitcher:
        file_name = f're24_pitcher_stats_season_{season}_{phase}.pickle'
    else:
        file_name = f're24_batter_stats_season_{season}_{phase}.pickle'
    save_to_pickle(re24_stats, "player_stats", file_name)
    
def collect_made_runs(game):
    '''calculate batter or pitcher RE24 of the game
    Args:
        id (int): The player id  

    Returns:
        int: player id (updated or not)
    '''
    hit_evaluation = []
    made_runs = 0
    game_id = game.id
    game_date = game.date

    for event in game.meta_stats:
        made_runs = 0
        if event['groupType'] == 'o':
            team = event['team']
            period = event['period']
            boring_event = event['events'][0]['texts'][0] == "Lyöntivuorossa"
            if boring_event:
                base_situation_start = convert_base_placement(event['events'][0]['runnersAtBases'][1:4])
            else:
                team = event['team']
                period = event['period']
                if period in [0,1]:
                    made_runs = 0
                    batter = event['batter']
                    if event['groupType'] == 'o':
                        # calculate possible runs and outs
                        for ev in event['events']:
                            if is_run_pitcher(ev['texts']):
                                made_runs +=1 

                    hit_evaluation.append([team, batter, game_id, game_date,
                                            made_runs, base_situation_start])

    return(hit_evaluation)

def calculate_season_made_runs(season, phase):
    file_path = f"../data/games/game_info_{season}_{phase}.pickle"
    with open(os.path.join(current_file_directory, file_path), 'rb') as f:
        game_stats = pickle.load(f)

    season_hits = []
    for game in game_stats:
        game_made_runs = collect_made_runs(game)
        season_hits += game_made_runs
    file_name = f'made_runs_season_{season}_{phase}.pickle'
    save_to_pickle(season_hits, "player_stats", file_name)

def calculate_season_game_results(season, phase):
    file_path = f"../data/games/game_info_{season}_{phase}.pickle"
    with open(os.path.join(current_file_directory, file_path), 'rb') as f:
        game_stats = pickle.load(f)
    game_info = []
    for game in game_stats:
        game_id = game.id
        game_date = game.date
        home_team = game.home
        away_team = game.away
        game_result = game.result
        game_info.append([game_id, game_date, home_team, away_team, game_result])
    file_name = f'game_results_{season}_{phase}.pickle'
    save_to_pickle(game_info, "games", file_name)

        
def calculate_season_re24(seasonseries, phase):
    calculate_season_re24_matrix(season = seasonseries, phase = phase, pitcher = False)
    calculate_season_re24_matrix(season = seasonseries, phase = phase, pitcher = True)
    calculate_season_player_re24(season = seasonseries, phase = phase, pitcher = False)
    calculate_season_player_re24(season = seasonseries, phase = phase, pitcher = True)




# Calculate team's position counts
def get_game_base_position_counts(game: Game) -> pd.DataFrame:
    game_meta = game.meta_stats or []
    home_positions = {
        "000" : 0,
        "100" : 0,
        "010" : 0,
        "001" : 0,
        "110" : 0,
        "101" : 0,
        "011" : 0,
        "111" : 0
    }
    away_positions = {
        "000" : 0,
        "100" : 0,
        "010" : 0,
        "001" : 0,
        "110" : 0,
        "101" : 0,
        "011" : 0,
        "111" : 0
    }
    home_team = game.home
    away_team = game.away
    initial_base_situation = []
    for event in game_meta:
        if not isinstance(event, dict) or event.get("groupType") != "o" or event.get("period") not in (0, 1):
            continue
        team = event.get("team")
        events = event.get("events")
        if team not in (home_team, away_team) or not isinstance(events, list) or not events:
            continue
        first = events[0]
        runners = first.get("runnersAtBases") if isinstance(first, dict) else None
        if not isinstance(runners, list) or len(runners) < 4:
            continue
        base_situation_start = convert_base_placement(runners[1:4])
        if initial_base_situation != base_situation_start:
            positions = home_positions if team == home_team else away_positions
            positions[base_situation_start] += 1
            initial_base_situation = base_situation_start
    home_positions_df = pd.DataFrame(list(home_positions.items()), columns=['Position', 'Count'])
    home_positions_df['team_id'] = home_team
    away_positions_df = pd.DataFrame(list(away_positions.items()), columns=['Position', 'Count'])
    away_positions_df['team_id'] = away_team
    game_base_positions = pd.concat([home_positions_df, away_positions_df], ignore_index=True)

    game_base_positions['game_id'] = game.id
    game_base_positions['percentage'] = (
        game_base_positions['Count'] / 
        game_base_positions.groupby(['team_id', 'game_id'])['Count'].transform('sum'))
    game_base_positions['date'] = pd.to_datetime(game.date).to_datetime64()

    return game_base_positions

def calculate_season_base_positions(season, phase):
    file_path = f"../data/games/game_info_{season}_{phase}.pickle"
    with open(os.path.join(current_file_directory, file_path), 'rb') as f:
        game_stats = pickle.load(f)

    game_positions = pd.DataFrame()
    for game in game_stats:
        game_base_positions = get_game_base_position_counts(game)
        game_positions = pd.concat([game_positions, game_base_positions], ignore_index=True)
    file_name = f'game_positions_{season}_{phase}.pickle'
    save_to_pickle(game_positions, "games", file_name)


def get_match_home_runner_at_3(game):
    home = game.home
    away = game.away
    home_runner_at_3 = 0
    away_runner_at_3 = 0
    for event in game.meta_stats:
        if event['groupType'] == 'o':
            team = event['team']
            period = event['period']
            if period in [0,1]:
                boring_event = event['events'][0]['texts'][0] == "Lyöntivuorossa"
                if not boring_event:
                    for ev in event['events']:
                        texts = ev['texts']
                        for text in texts:
                            if isinstance(text, dict):
                                if text['type'] == "stat":
                                    if 'runner-at-3' in text:
                                        if team == home:
                                            home_runner_at_3 += 1
                                        elif team == away:
                                            away_runner_at_3 += 1
                                        else:
                                            print("error happen")
    runner_at_3_df = {
        "home" : home_runner_at_3,
        "away" : away_runner_at_3
    }
    return(runner_at_3_df)

def is_progression(start_position, end_position):
    for start_base, player in enumerate(start_position):
        if player is not None:
            if player in end_position:
                end_base = end_position.index(player)
                if end_base > start_base:
                    return True

    return False


# %%


# Legacy interactive analysis disabled to keep imports and script startup idle.
# file_name = "../data/ml/team_id_info.pickle"
# with open(file_name, 'rb') as f:
#     team_id_info = pickle.load(f)

# file_name = "../data/ml/game_positions.pickle"
# with open(file_name, 'rb') as f:
#     game_positions = pickle.load(f)
#     game_positions = game_positions.sort_values('date', ascending=False)
#     game_positions['team_id'] = game_positions['team_id'].map(team_id_info)


# file_name = "../data/ml/game_stats.pickle"
# with open(file_name, 'rb') as f:
#     game_stats = pickle.load(f)

# file_name = "../data/ml/player_id_dict.pickle"
# with open(file_name, 'rb') as f:
#     player_id_dict = pickle.load(f)    


#%%
# all_home_runner_at_3 = []

# for game in game_stats:
#     game_id = game.id
#     home = game.home
#     away = game.away
#     date = game.date
#     result = game.result

#     runs_home_first_period = game.runs_home_first_period
#     runs_home_second_period = game.runs_home_second_period
#     runs_home_super_inning = game.runs_home_super_inning
#     runs_home_scoring_contest = game.runs_home_scoring_contest

#     runs_away_first_period = game.runs_away_first_period
#     runs_away_second_period = game.runs_away_second_period
#     runs_away_super_inning = game.runs_away_super_inning
#     runs_away_scoring_contest = game.runs_away_scoring_contes

#     runner_at_3_df = get_match_home_runner_at_3(game)
#     home_runner_at_3 = runner_at_3_df["home"]
#     away_runner_at_3 = runner_at_3_df["away"]

#     all_home_runner_at_3.append({
#         "game_id": game_id,
#         "home": home,
#         "away": away,
#         "date": date,
#         "result": result,
#         "runs_home_first_period": runs_home_first_period,
#         "runs_home_second_period": runs_home_second_period,
#         "runs_home_super_inning": runs_home_super_inning,
#         "runs_home_scoring_contes": runs_home_scoring_contest,
#         "runs_away_first_period": runs_away_first_period,
#         "runs_away_second_period": runs_away_second_period,
#         "runs_away_super_inning": runs_away_super_inning,
#         "runs_away_scoring_contes": runs_away_scoring_contest,
#         "home_runner_at_3": home_runner_at_3,
#         "away_runner_at_3": away_runner_at_3
#     })

# all_home_runner_at_3_df = pd.DataFrame(all_home_runner_at_3)
# all_home_runner_at_3_df['home'] = all_home_runner_at_3_df['home'] .map(team_id_info)
# all_home_runner_at_3_df['away'] = all_home_runner_at_3_df['away'] .map(team_id_info)



#all_home_runner_at_3_df.to_csv("../data/all_home_runner_at_3.csv", index=False)
#%%
# game = game_stats[25]

#%%
def get_game_positions(game):
    game_meta = game.meta_stats
    home_positions = {
        "000" : 0,
        "100" : 0,
        "010" : 0,
        "001" : 0,
        "110" : 0,
        "101" : 0,
        "011" : 0,
        "111" : 0
    }
    away_positions = {
        "000" : 0,
        "100" : 0,
        "010" : 0,
        "001" : 0,
        "110" : 0,
        "101" : 0,
        "011" : 0,
        "111" : 0
    }
    home_team = game.home
    away_team = game.away
    for event in game_meta:
        if event['team'] is not None:
            team = event['team']
        # interesting event
        if event['groupType'] == "o" and event['events'][0]['texts'][0] != "Lyöntivuorossa":
            base_situation_start = event['events'][0]['runnersAtBases'][1:4]
            base_situation_end = event['events'][-1]['runnersAtBases'][1:4]
            
            # we want to see if there has been PROGRESSION in base situation
            # at least one player must have advanced
            #if base_situation_start != base_situation_end:
            if is_progression(base_situation_start, base_situation_end):
                if team == home_team:
                    home_positions[convert_base_placement(base_situation_end)] +=1
                elif team == away_team:
                    away_positions[convert_base_placement(base_situation_end)] +=1
                else:
                    print("weird error")

    positions_df = pd.DataFrame({
        "base_situation": list(home_positions.keys()),
        "home": list(home_positions.values()),
        "away": list(away_positions.values())
    })

    return positions_df


        


#%%
# game = game_stats[1]
# game_meta = game.meta_stats

# home_team = game.home
# away_team = game.away
# game_id = game.id

# kärkieteneminen
# pointhits_to_key = {
#     0: "kärkilyöntiykköselle",
#     1: "kärkilyöntikakkoselle",
#     2: "kärkilyöntikolmoselle",
#     3: "kärkilyöntikotia"
# }

# takaeteneminen
# tailhits_to_key = {
#     0: "takaeteneminenykköselle",
#     1: "saattokakkoselle",
#     2: "saattokolmoselle",
# }

# pointhitf_to_key = {
#     0: "epäonnistuminenykköselle",
#     1: "epäonnistuminenkakkoselle",
#     2: "epäonnistuminenkolmoselle",
#     3: "epäonnistuminenkotia"
# }

# pointout_to_key = {
#     1: "palo",
# }

# score_to_key = {
#     3: "juoksu",
# }
# walkscore_to_key = {
#     3: "juoksu",
# }

# wtscore_to_key = {
#     3: "harhaheittojuoksu",
# }

# karpanen_to_key = {
#     "paloi kärpäsenä": "karpanen",
# }

# vapaataival_to_key = {
#     "sai vapaataipaleen väärien syöttöjen johdosta": "vapaataival",
# }

# estaminen_to_key = {
#     "sai vapaataipaleen ulkopelaajan estäessä": "estäminen",
# }

# homerun_to_key = {
#     2: "kunnari",
# }

# data_json = []

# for i in game_meta:
#     row = {}
#     row['id'] = i.get('id')
#     batter = i["batter"]
#     if i['groupType'] == "o" and i['events'][0]['texts'][0] != "Lyöntivuorossa":

#         for j in i["events"]:
        # Interesting event
#             for k in j["texts"]:
#                 if isinstance(k, dict):
#                     pointhits = k.get("pointhits")
#                     out = k.get("out")
#                     pointhitf = k.get("pointhitf")
#                     score = k.get("score")
#                     walkscore = k.get("walkscore")
#                     homerun = k.get("homerun")
#                     wtscore = k.get("wtscore")
#                     tailhits = k.get("tailhits")
#                     text = k.get("text")
#                     row["lyoja"] = batter

#                     if pointhits in pointhits_to_key:
#                         row[pointhits_to_key[pointhits]] = 1
#                     if out in pointout_to_key:
#                         row[pointout_to_key[out]] = 1
#                     if pointhitf in pointhitf_to_key:
#                         row[pointhitf_to_key[pointhitf]] = 1
#                     if score in score_to_key:
#                         row[score_to_key[score]] = 1
#                     if walkscore in walkscore_to_key:
#                         row[walkscore_to_key[walkscore]] = 1
#                     if wtscore in wtscore_to_key:
#                         row[wtscore_to_key[wtscore]] = 1
#                     if tailhits in tailhits_to_key:
#                         row[tailhits_to_key[tailhits]] = 1
#                     if text in karpanen_to_key:
#                         row[karpanen_to_key[text]] = 1
#                     if text in vapaataival_to_key:
#                         row[vapaataival_to_key[text]] = 1
#                     if text in estaminen_to_key:
#                         row[estaminen_to_key[text]] = 1
#                     if homerun in homerun_to_key:
#                         row[homerun_to_key[homerun]] = 1

#                     if "hit" in k:
#                         row["hit"] = k.get("hit")
#                         row["first_base"] = j.get("runnersAtBases")[1]
#                         row["second_base"] = j.get("runnersAtBases")[2]
#                         row["third_base"] = j.get("runnersAtBases")[3]
#                         row["home_base"] = j.get("runnersAtBases")[4]

#             runners = j.get("runnersAtBases")

#             if runners is not None:
#                 row["hitter_after"] = runners[0]
#                 row["first_base_after"] = runners[1]
#                 row["second_base_after"] = runners[2]
#                 row["third_base_after"] = runners[3]
#                 row["home_base_after"] = runners[4]
#         data_json.append(row)

# norm_data = pd.json_normalize(data_json)

# df_norm_data = pd.DataFrame(norm_data)                    
            


                    
            

# %%
# hit_stats = []
# for game in game_stats:
#     game_meta = game.meta_stats
#     game_id = game.id
#     game_date = game.date

#     for i in game_meta:

#         stat_table = {
#             "score": 0,
#             "out": 0,
#             "tailhits_1": 0,
#             "tailhits_2": 0,
#             "tailhits_3": 0,
#             "tailhits_4": 0,
#             "pointhits_1": 0,
#             "pointhits_2": 0,
#             "pointhits_3": 0,
#             "pointhits_4": 0,
#             "wound_1": 0,
#             "wound_2": 0,
#             "wound_3": 0,
#             "wound_4": 0,
#             "out_1": 0,
#             "out_2": 0,
#             "out_3": 0,
#             "out_4": 0,
#             "out_catch_a_thiefs": 0,
#             "out_snake": 0
#         }

#         if i['groupType'] == "o" and i['events'][0]['texts'][0] != "Lyöntivuorossa":

#             batter_id = i["batter"]
#             x_coord = None
#             y_coord = None
#             hit_id = None
#             team = i['team']

#             if i["hit"] is not None:
#                 x_coord = i["hit"]["x"]
#                 y_coord = i["hit"]["y"]
#                 hit_id = i["hit"]["id"]

            # One hit measurement
#             for j in i["events"]:
#                 for k in j["texts"]:

#                     if isinstance(k, dict):

#                         pointhits = k.get("pointhits")
#                         pointhitf = k.get("pointhitf")
#                         tailhits = k.get("tailhits")

#                         out = 0 if k.get("out") is None else 1
#                         stat_table["out"] += out

#                         score = 0 if k.get("score") is None else 1
#                         stat_table["score"] += score

#                         text = k.get("text")

#                         if tailhits is not None:
#                             if tailhits == 0:
#                                 stat_table["tailhits_1"] += 1
#                             elif tailhits == 1:
#                                 stat_table["tailhits_2"] += 1
#                             elif tailhits == 2:
#                                 stat_table["tailhits_3"] += 1
#                             else:
#                                 stat_table["tailhits_4"] += 1

#                         if pointhits is not None:
#                             if pointhits == 0:
#                                 stat_table["pointhits_1"] += 1
#                             elif pointhits == 1:
#                                 stat_table["pointhits_2"] += 1
#                             elif pointhits == 2:
#                                 stat_table["pointhits_3"] += 1
#                             elif pointhits == 3:
#                                 stat_table["pointhits_4"] += 1
#                             else:
#                                 print("prlltt")

#                         if pointhitf is not None:

#                             text = next(
#                                 (item["text"] for item in j["texts"]
#                                  if isinstance(item, dict) and "text" in item),
#                                 None
#                             )

#                             if text == "haavoittui":
#                                 if pointhitf == 0:
#                                     stat_table["wound_1"] += 1
#                                 elif pointhitf == 1:
#                                     stat_table["wound_2"] += 1
#                                 elif pointhitf == 2:
#                                     stat_table["wound_3"] += 1
#                                 elif pointhitf == 3:
#                                     stat_table["wound_4"] += 1

#                             elif text == "paloi":
#                                 if pointhitf == 0:
#                                     stat_table["out_1"] += 1
#                                 elif pointhitf == 1:
#                                     stat_table["out_2"] += 1
#                                 elif pointhitf == 2:
#                                     stat_table["out_3"] += 1
#                                 elif pointhitf == 3:
#                                     stat_table["out_4"] += 1

#                             elif text == "paloi edetessään harhaheitolla":
#                                 stat_table["out_catch_a_thiefs"] += 1

#                             elif text in (
#                                 "paloi kärpäsenä",
#                                 "paloi kärpäsenä lukkarin toimesta",
#                                 "paloi kärpäsenä ulkopelaajan toimesta",
#                                 "paloi yrittäessään karata"
#                             ):
#                                 stat_table["out_snake"] += 1

#                             else:
#                                 print(text)

            # Save one row per hit
#             hit_stats.append({
#                 "game_id": game_id,
#                 "game_date" : game_date,
#                 "team_id" : team,
#                 "hit_id": hit_id,
#                 "batter_id": batter_id,
#                 "x_coord": x_coord,
#                 "y_coord": y_coord,
#                 **stat_table
#             })

#%%
# Create DataFrame
# hit_stats_df = pd.DataFrame(hit_stats)
# hit_stats_df['team_id'] = hit_stats_df['team_id'].map(team_id_info)
# hit_stats_df['player_id'] = hit_stats_df['player_id'].map(player_id_dict)
# hit_stats_df.to_csv("hit_stats.csv", index=False)



            
                                                   
                    
        
        
                        


                    
                
    
# %%
# 'hide' c
# 'homerun' c
# 'match-ended' c
# 'match-started' c
# 'oscscore' : scoring contest
# 'osctype': scoring contest
# 'out' c
# 'periodend' c 
# 'pointhitf' c 
# 'pointhits' c 
# 'runner-at-3' c 
# 'score' c 
# 'tailhits' c 
# 'type' c 
# 'walkscore' : sai vapaataipaleen väärien syöttöjen johdosta kotipesään
# 'wtscore', : eteni harhaheitolla kotipesään

# %%
# 'Ensimmäinen jakso alkoi'
# 'Ensimmäinen jakso päättyi'
# 'Ensimmäinen jakso alkoi'
# 'Ensimmäinen jakso päättyi'
# 'Kotiutuslyöntikilpailu alkoi'
# 'Kotiutuslyöntikilpailu päättyi'
# 'Ottelu alkoi'
# 'Ottelu päättyi'
# 'Supervuoro alkoi'
# 'Supervuoro päättyi'
# 'Toinen jakso alkoi'
# 'Toinen jakso päättyi'
# 'ei tapahtumaa'
# 'eteni'
# 'eteni harhaheitolla'
# 'haava'
# 'haavoittui'
# 'harhaheitto'
# 'juoksu'
# 'karkasi'
# 'koppi'
# 'kunnari ja juoksu'
# 'laiton'
# 'löi kunnarin!'
# 'palo'
# 'paloi'
# 'paloi edetessään harhaheitolla'
# 'paloi kärpäsenä'
# 'paloi kärpäsenä lukkarin toimesta'
# 'paloi kärpäsenä ulkopelaajan toimesta'
# 'paloi yrittäessään karata'
# 'sai vapaataipaleen ulkopelaajan estäessä'
# 'sai vapaataipaleen väärien syöttöjen johdosta'
# 'vapaa'

