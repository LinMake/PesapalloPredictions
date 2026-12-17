#%%
import pickle
import numpy as np
import pandas as pd
import sys
from event_handler import flatten, convert_to_binary
from field_plot import display_pesapallo_field
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

np.set_printoptions(threshold=sys.maxsize)

# %%
file_path = "../data/games/game_info_347.pickle"
with open(file_path, 'rb') as f:
    game_stats = pickle.load(f)

file_name = "player_stats.pickle"
with open(file_name, 'rb') as f:
    player_stats = pickle.load(f)

file_name = "player_ids.pickle"
with open(file_name, 'rb') as f:
    player_ids = pickle.load(f)
player_ids = np.array(player_ids) # From stats
player_ids_pd = pd.DataFrame(player_ids, columns=["player_id","team"])

file_name = 'hit_evaluation.pickle'
with open(file_name, 'rb') as f:
    hits = pickle.load(f)

file_path = "../data/meta/meta_stats_347.pickle"
with open(file_path, 'rb') as f:
    meta_stats = pickle.load(f)

    


#%%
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
                # Check if the event is related to a run by the pitcher (assuming is_run_pitcher is defined elsewhere)
                if is_run_pitcher(ev['texts']):
                    # Get the descriptive key
                    key = get_key(game, team, period, inning)
                    # Increment the count for the corresponding team, period, and inning
                    inning_dict[key] += 1
    
    return inning_dict



def is_run(texts):
    '''check in run has happened BY batter'''
    advance = False
    home_base = False
    for t in texts:
        if isinstance(t, dict):  # Check if t is a dictionary
            # Check if 'eteni' is in the dictionary values
            if "eteni" in t.values():
                advance = True
            # Check if 'löi kunnarin!' is a value associated with a key
            if 'löi kunnarin!' in t.values():  # Corrected to check values of dict
                home_base = advance = True
        elif isinstance(t, str):  # Check if t is a string
            # Check if 'kotipesään' is in the string or equals the string
            if 'kotipesään' in t or 'kotipesään' == t:
                home_base = True
    return(advance and home_base)

def is_out(texts):
    '''check if out has happened'''
    is_out = False
    for t in texts:
        if isinstance(t, dict):  # Check if t is a dictionary
            # Check if 'eteni' is in the dictionary values
            if any('paloi' in str(e) for e in t.values()):
                is_out = True

    return is_out


def is_run_pitcher(texts):
    '''check if any run has happened'''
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
            if 'kotipesään' in t or 'kotipesään' == t:
                home_base = True
            # Check if 'löi kunnarin!' is the exact string
            if t == 'löi kunnarin!':
                home_base = advance = True
    return(advance and home_base)
    

#%%
def game_hit_evaluation(game):
    all_outbreaks = []
    all_actions = []
    bases = ['ykköspesälle','kakkospesälle','kolmospesälle']
    significant_events = ['Ensimmäinen jakso päättyi', 'Toinen jakso päättyi', 'Supervuoro päättyi', 'Kotiutuslyöntikilpailu päättyi']
    home_team = game.home
    away_team = game.away
    scoreboard = {home_team : 0,
                away_team : 0}
    for event in game.meta_stats:
        event_action = []
        if event['groupType'] == 'm':
            event_change = event['events'][0]['texts'][0]['text']
            if event_change in significant_events:
                scoreboard[home_team] = 0
                scoreboard[away_team] = 0
        if event['groupType'] == 'o':
            team = event['team']
            if team not in [home_team, away_team]:
                print("something terrible has happened...")
            runners_at_bases_start = event['events'][0]['runnersAtBases'][1:4]
            events_length = len(event['events'])
            runners_at_bases_end = event['events'][events_length-1]['runnersAtBases'][1:4]
            hit_number = event['events'][0]['texts'][0]
            period = event['period']

            for ev in event['events']:
                action = []
                if is_run(ev['texts']):
                    scoreboard[team] = scoreboard[team] + 1 
                for text in ev['texts']:
                    if type(text) is dict:
                        if text['type'] == "player":
                            team = text['team']
                            id = text['id']
                        elif text['type'] == "hit":
                            x = text['hit']['x'] # Need to scale this...
                            y = text['hit']['y']
                            batter = text['hit']['batter_player_id']
                            hit_number = text['hit']['hit_number']
                            action = action + [batter,"hit",hit_number, (x,y)]
                        elif text['type'] == "event":
                            status = text['text'] # Home run here..
                            #print(ev['texts'])
                            #print("Vali")

                        # stats and hit-caughts
                        else:
                            pass
                    else:
                        if 'lyönti' not in text.lower():
                            action = action + [id,status,text] 
                        
                action = [x for x in action if x != None]
                event_action.append(action)
        # Caughts and outs
        elif event['groupType'] == 'he':
            hit_number = event['hitNumber']
            batter = event['batter']
            x = event['hit']['x']
            y = event['hit']['y']
            if event['hit']['caught']:
                status = "caught"
            elif event['hit']['out']:  
                status = "out"
            else:
                status = "in"
        # newLineUp 
        elif event['groupType'] == 'is':
            pass
        # time out
        elif event['groupType'] == 't':
            pass
        # Starts 
        else:
            pass
        
        if any(event_action):
            event_info = ([runners_at_bases_start] 
                                + event_action
                                + [runners_at_bases_end]
                                + [[team]])
            
            all_actions.append([runners_at_bases_start] 
                                + event_action
                                + [runners_at_bases_end]
                                + [[team]] )
            # infer the score
            if event_change in ['Ensimmäinen jakso alkoi','Ensimmäinen jakso päättyi']:
                result = 1 if game.runs_home_first_period > game.runs_away_first_period else 0
            elif event_change in ['Toinen jakso alkoi', 'Toinen jakso päättyi']:
                result = 1 if game.runs_home_second_period > game.runs_away_second_period else 0
            else:
                result = game.result
            outbreaks = {
                'bases_beginning':[],
                'advance': 0,
                'strike_out': 0,
                'wound' : 0,
                'run': 0,
                'diff' : scoreboard[home_team] - scoreboard[away_team],
                'period' : period,
                'result' : result
            }
            
            bases_beginning = event_info[0]
            bases_beginning = [convert_to_binary(x) for x in bases_beginning]
            outbreaks['bases_beginning'] = bases_beginning
            for ev in event_info:
                if "eteni" in ev:
                    if 'kotipesään' in ev:
                        outbreaks['run'] = outbreaks['run'] + 1
                    elif any(base in bases for base in ev):
                        outbreaks['advance'] = outbreaks['advance'] + 1  
                    else:
                        # These are "jätettiin välistä"
                        #print(f'Mystique even happened when eteni: {event_info}')
                        pass
                elif "paloi" in ev:
                    outbreaks['strike_out'] = outbreaks['strike_out'] + 1
                elif "haavoittui" in ev:
                    outbreaks['wound'] = outbreaks['wound'] + 1
                else:
                    pass
            all_outbreaks.append(flatten(list(outbreaks.values())))
    return all_outbreaks
#%%       
def collect_re24_batter_stats(game):
    '''This function is used to calculate RE24 matrix for batters'''
    # set current team to zero and then keep count of changes
    current_team = 0
    all_outbreaks = []
    all_actions = []
    significant_events = ['Ensimmäinen jakso päättyi', 'Toinen jakso päättyi', 'Supervuoro päättyi', 'Kotiutuslyöntikilpailu päättyi']
    home_team = game.home
    away_team = game.away
    inning_res = get_game_inning_res(game)
    scoreboard = {home_team : 0,
                away_team : 0}
    outboard = {home_team : 0,
                away_team : 0}
    for event in game.meta_stats:
        event_action = []
        # event change
        if event['groupType'] == 'm':
            event_change = event['events'][0]['texts'][0]['text']
            if event_change in significant_events:
                scoreboard[home_team] = 0
                scoreboard[away_team] = 0
                outboard[home_team] = 0
                outboard[away_team] = 0

        # interesting event
        elif event['groupType'] == 'o':
            team = event['team']
            # Inning change!
            if team != current_team:
                current_team = team
                outboard[home_team] = 0
                outboard[away_team] = 0
                scoreboard[home_team] = 0
                scoreboard[away_team] = 0
            runners_at_bases_start = event['events'][0]['runnersAtBases'][1:4]
            events_length = len(event['events'])
            runners_at_bases_end = event['events'][events_length-1]['runnersAtBases'][1:4]
            hit_number = event['events'][0]['texts'][0]
            period = event['period']
            inning = event['inning']

            for ev in event['events']: 
                action = []
                if is_run_pitcher(ev['texts']):
                    scoreboard[team] = scoreboard[team] + 1 
                if is_out(ev['texts']):
                    outboard[team] = outboard[team] + 1
                    
                for text in ev['texts']:
                    if type(text) is dict:
                        if text['type'] == "player":
                            team = text['team']
                            id = text['id']
                        elif text['type'] == "hit":
                            x = text['hit']['x'] # Need to scale this...
                            y = text['hit']['y']
                            batter = text['hit']['batter_player_id']
                            hit_number = text['hit']['hit_number']
                            action = action + [batter,"hit",hit_number, (x,y)]
                        elif text['type'] == "event":
                            status = text['text'] 
                        else:
                            pass
                    else:
                        if 'lyönti' not in text.lower():
                            action = action + [id,status,text] 
                        
                action = [x for x in action if x != None]
                event_action.append(action)
        # Caughts and outs
        elif event['groupType'] == 'he':
            hit_number = event['hitNumber']
            batter = event['batter']
            x = event['hit']['x']
            y = event['hit']['y']
            if event['hit']['caught']:
                status = "caught"
            elif event['hit']['out']:  
                status = "out"
            else:
                status = "in"
        else:
            pass
        
        if any(event_action):
            event_info = ([runners_at_bases_start] 
                                + event_action
                                + [runners_at_bases_end]
                                + [[team]])
            
            all_actions.append([runners_at_bases_start] 
                                + event_action
                                + [runners_at_bases_end]
                                + [[team]] )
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

            # This information shoul be updates somehow 
            if event_change not in ['Kotiutuslyöntikilpailu alkoi', 'Kotiutuslyöntikilpailu päättyi','Supervuoro alkoi', 'Supervuoro päättyi'] and outboard[team] < 3:                # had to infer number of outs
                outbreaks = {
                    'bases_beginning':[],
                    'strike_out': outboard[team],
                    'result' : result
                }
                bases_beginning = event_info[0]
                bases_beginning = [convert_to_binary(x) for x in bases_beginning]
                outbreaks['bases_beginning'] = bases_beginning
                all_outbreaks.append(flatten(list(outbreaks.values())))
    return all_outbreaks


# %%
first_period_win = []
first_period_loss = []
second_period_win = []
second_period_loss = []
for game in game_stats:

    if game.runs_home_first_period > game.runs_away_first_period:
        first_period_win.append(game.runs_home_first_period)
        first_period_loss.append(game.runs_away_first_period)

    if game.runs_home_first_period < game.runs_away_first_period:
        first_period_win.append(game.runs_away_first_period)
        first_period_loss.append(game.runs_home_first_period)

    if game.runs_home_second_period > game.runs_away_second_period:
        second_period_win.append(game.runs_home_second_period)
        second_period_loss.append(game.runs_away_second_period)

    if game.runs_home_second_period < game.runs_away_second_period:
        second_period_win.append(game.runs_away_second_period)
        second_period_loss.append(game.runs_home_second_period)

# %%

plt.hist(first_period_win)
plt.hist(first_period_loss)
plt.hist(second_period_win)
plt.hist(second_period_loss)
print(* np.quantile(first_period_win, [0.5,0.9,0.95]))
print(* np.quantile(first_period_loss, [0.5,0.9,0.95]))
print(* np.quantile(second_period_win, [0.5,0.9,0.95]))
print(* np.quantile(second_period_loss, [0.5,0.9,0.95]))

#%%
first_period_win_runs,first_period_win_counts = np.unique(first_period_win, return_counts=True)
first_period_loss_runs,first_period_loss_counts = np.unique(first_period_loss, return_counts=True)
second_period_win_runs, second_period_win_counts = np.unique(second_period_win, return_counts=True)
second_period_loss_runs, second_period_loss_counts  = np.unique(second_period_loss, return_counts=True)

for e in range(1,9):

    counts_win_1 = np.sum(first_period_win_counts[0:e]) 
    counts_loss_1 = np.sum(first_period_loss_counts[(e-1):len(first_period_loss_counts)])
    odds_1 = counts_win_1 / (counts_win_1 + counts_loss_1)
    print(f'Probability to win first period w/ {e} runs is {round(odds_1,2)}')

    counts_win_2 = np.sum(second_period_win_counts[0:e]) 
    counts_loss_2 = np.sum(second_period_loss_counts[(e-1):len(second_period_loss_counts)])
    odds_2 = counts_win_2 / (counts_win_2 + counts_loss_2)
    print(f'Probability to win second period w/ {e} runs is {round(odds_2,2)}')

# We would say that the team is focused to get ~6.5 runs in average/period 
# Each period has total 12 outs so penalty to out is 6.5/12~0.54
out_penalty = - 6.5 / 12

# %%
file_name = "meta_stats.pickle"
with open(file_name, 'rb') as f:
    meta_stats = pickle.load(f)

advance_first_base = 0
not_advance_first_base = 0
advance_second_base = 0
not_advance_second_base = 0
advance_third_base = 0
not_advance_third_base = 0
advance_home = 0
not_advance_home = 0
not_advance_names = []
advance_names = []
not_advance_actions = ['paloi', 'haavoittui', 'paloi edetessään harhaheitolla','paloi kärpäsenä', \
                       'paloi kärpäsenä lukkarin toimesta','paloi kärpäsenä ulkopelaajan toimesta', \
                        'paloi yrittäessään karata' ]
for events in meta_stats:
    for event in events:
        for ev in event:
            if 'ykköspesälle' in ev:
                if any(e in not_advance_actions for e in ev):
                    not_advance_first_base +=1
                    not_advance_names.append(ev[1])
                else:
                    advance_first_base +=1
                    advance_names.append(ev[1])
            if 'kakkospesälle' in ev:
                if any(e in not_advance_actions for e in ev):
                    not_advance_second_base +=1
                    not_advance_names.append(ev[1])
                else:
                    advance_second_base +=1
                    advance_names.append(ev[1])
            if 'kolmospesälle' in ev:
                if any(e in not_advance_actions for e in ev):
                    not_advance_third_base +=1
                    not_advance_names.append(ev[1])
                else:
                    advance_third_base +=1
                    advance_names.append(ev[1])
            if 'kotipesään' in ev:
                if any(e in not_advance_actions for e in ev):
                    not_advance_home +=1
                    not_advance_names.append(ev[1])
                else:
                    advance_home +=1
                    advance_names.append(ev[1])

#%%

first_base_prob = advance_first_base / (advance_first_base + not_advance_first_base)
second_base_prob = advance_second_base / (advance_second_base + not_advance_second_base)
third_base_prob = advance_third_base / (advance_third_base + not_advance_second_base)
home_base_prob = advance_home / (advance_home + not_advance_home)
print(f'Probability to get from home base to first base {first_base_prob}')
print(f'Probability to get from first base to second base {second_base_prob}')
print(f'Probability to get from second base to third base {third_base_prob}')
print(f'Probability to get from third base to home base {home_base_prob}')

home_base_evaluation = first_base_prob * second_base_prob * third_base_prob * home_base_prob
first_base_evaluation = second_base_prob * third_base_prob * home_base_prob
second_base_evaluation = third_base_prob * home_base_prob
third_base_evaluation = home_base_prob

print(f'Home base evaluation {round(home_base_evaluation,2)}')
print(f'First base evaluation {round(first_base_evaluation,2)}')
print(f'Second base evaluation {round(second_base_evaluation,2)}')
print(f'Third base evaluation {round(third_base_evaluation,2)}')
# %%
'''
'haavoittui','paloi', 'paloi edetessään harhaheitolla',
       'paloi kärpäsenä', 'paloi kärpäsenä lukkarin toimesta',
       'paloi kärpäsenä ulkopelaajan toimesta',
       'paloi yrittäessään karata','eteni', 'eteni harhaheitolla', 'karkasi',
       'sai vapaataipaleen ulkopelaajan estäessä',
       'sai vapaataipaleen väärien syöttöjen johdosta'

'''

#%%

file_name = 'hit_evaluation.pickle'
with open(file_name, 'rb') as f:
    hits = pickle.load(f)

hits = pd.DataFrame(hits, columns=['player','id','home','away','base','turn','x','y','evaluation'])
hits['x'] =  hits['x'].astype(float)
hits['y'] =  hits['y'].astype(float)
hits['x'] = (hits['x'] - min(hits['x'])) / (max(hits['x']) - min(hits['x'])) * (42) 
hits['y_round5'] = (np.round(pd.to_numeric(hits['y']) / 5) * 5).astype(int)
hits['x_round5'] =  (np.round(pd.to_numeric(hits['x']) / 5) * 5).astype(int)
hits['x'] = hits['x'].astype(int)
hits['y'] = hits['y'].astype(int)


#%%
# RE24 Batter evaluation

season_hits = []
ind = 0
for game in game_stats:
    season_hits.append(collect_re24_batter_stats(game))
season_hits_np = np.array(flatten(season_hits))
unique_rows, counts = np.unique(season_hits_np, axis=0, return_counts=True)
counts_dict = {tuple(row): count for row, count in zip(unique_rows, counts)}
np_counts = np.column_stack((unique_rows, counts))
#%%

df = pd.DataFrame(np_counts, columns=['1st', '2nd', '3rd', 'outs', 'runs_remaining', 'count'])

# Create a 'base_state' column that encodes the base situation (e.g., '010' for a runner on 2nd base)
df['base_state'] = df[['1st', '2nd', '3rd']].astype(int).astype(str).agg(''.join, axis=1)

# Group by base_state and outs, and compute the weighted average of runs_remaining using counts as weights
grouped = df.groupby(['base_state', 'outs']).apply(
    lambda g: np.average(g['runs_remaining'], weights=g['count'])
).reset_index(name='run_expectancy')

# Pivot the result to create a matrix-like structure where rows are base_states and columns are outs
re_matrix = grouped.pivot_table(index='base_state', columns='outs', values='run_expectancy')

# Display the run expectancy matrix
print(re_matrix)



# %%
