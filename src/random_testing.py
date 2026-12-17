import pickle
import numpy as np
import pandas as pd
import sys
from event_handler import*
from field_plot import display_pesapallo_field
from player import Player
import matplotlib.pyplot as plt
from player_datagathering import player_data_search, update_player_id
from help_functions import PESISTULOKSET_HEADERS, get_with_retry

np.set_printoptions(threshold=sys.maxsize)

# BUG HomeRuns are not collected
def player_data_search(season, season_series, phase, group):
    ''' Collect player data from spesific season
    '''

    req = f'https://www.pesistulokset.fi/api/v1/stats/pelaajat/lyodyt?\
            season={season}&seasonSeries={season_series}&phase={phase}&\
            group={group}'
    players = [] # ALL players are here, is this best data format?

    response = get_with_retry(req, headers=PESISTULOKSET_HEADERS)
    response.encoding = 'utf-8-sig' 
    response = json.loads(response.text)

    # Little annoying that we dont get players full name, id and team id 
    # from the same place So create temporaly dictionary for players id
    # and full name (Needed for data scraping)
    player_id_and_full_name = {}

    player_information = response['maps']['players']
    [player_id_and_full_name.update({p['id'] : p['name']})
     for p in player_information]

    for inf in response['data']:
        player_id = inf['player_id']
        team_id = inf["team_id"]
        stats = inf['stats']
        matches = stats['matches']
        homeRuns = stats['homeRuns']
        scorings = stats['scorings']
        scoringPercent = stats['scoringPercent']
        homeRunsAndScoringsTotal = stats["homeRunsAndScoringsTotal"]
        players.append(Player(player_id,player_id_and_full_name[player_id],team_id ))
        [p.add_hit_stats(matches,homeRuns,scorings,scoringPercent,homeRunsAndScoringsTotal) 
        for p in players if p.id == player_id]


    req = f'https://www.pesistulokset.fi/api/v1/stats/pelaajat/tuodut?\
            season={season}&seasonSeries={season_series}&phase={phase}&\
            group={group}'
    response = get_with_retry(req, headers=PESISTULOKSET_HEADERS)
    response.encoding = 'utf-8-sig' # Encode the data
    response = json.loads(response.text)


    for inf in response['data']:
        player_id = inf['player_id']
        stats = inf['stats']
        matches = stats['matches']
        runs = stats['runs']
        runTries = stats['runTries']
        runPercent = stats['runPercent']
        [p.add_bring_stats(matches, runs, runTries, runPercent) 
        for p in players if p.id == player_id]
        

    req = f'https://www.pesistulokset.fi/api/v1/stats/pelaajat/karkilyonnit-pesavaleittain?\
            season={season}&seasonSeries={season_series}&phase={phase}&group={group}'
    response = get_with_retry(req, headers=PESISTULOKSET_HEADERS)
    response.encoding = 'utf-8-sig' # Encode the data
    response = json.loads(response.text)

    for inf in response['data']:
        player_id = inf['player_id']
        stats = inf['stats']
        bpest = stats['batterPointEventSucceededTotal']
        bpestp = stats['batterPointEventSucceededTotalPercent']
        bpett = stats['batterPointEventTriesTotal']
        bpestb0 = stats['batterPointEventSucceededToBase0']
        bpestb1 = stats['batterPointEventSucceededToBase1']
        bpestb2 = stats['batterPointEventSucceededToBase2']
        bpestb3 = stats['batterPointEventSucceededToBase3']
        bpettb0 = stats['batterPointEventTriesToBase0']
        bpettb1 = stats['batterPointEventTriesToBase1']
        bpettb2 = stats['batterPointEventTriesToBase2']
        bpettb3 = stats['batterPointEventTriesToBase3']
        bpesptb0 = stats['batterPointEventSucceededPercentToBase0']
        bpesptb1 = stats['batterPointEventSucceededPercentToBase1']
        bpesptb2 = stats['batterPointEventSucceededPercentToBase2']
        bpesptb3 = stats['batterPointEventSucceededPercentToBase3']
        [p.add_edge_stats(bpest,bpestp,bpett,bpestb0,bpestb1,bpestb2,bpestb3,bpettb0,bpettb1,
        bpettb2,bpettb3,bpesptb0,bpesptb1,bpesptb2,bpesptb3)
         for p in players if p.id == player_id]
        

    req = f"https://www.pesistulokset.fi/api/v1/stats/pelaajat/saatot?season={season}& \
           seasonSeries={season_series}&phase={phase}&group={group}"
    response = get_with_retry(req, headers=PESISTULOKSET_HEADERS)
    response.encoding = 'utf-8-sig' # Encode the data
    response = json.loads(response.text)

    for inf in response['data']:
        stats = inf['stats']
        player_id = inf['player_id']
        bast = stats['batterAdvancingsSucceededTotal']
        bact = stats['batterAdvancingCaughtTotal']
        bacot = stats['batterAdvancingOutTotal']
        batt = stats['batterAdvancingTriesTotal']
        [p.add_brings_stat(bast,bact,bacot,batt)
         for p in players if p.id == player_id]
        
    req = f"https://www.pesistulokset.fi/api/v1/stats/pelaajat/etenemiset?season={season}& \
           seasonSeries={season_series}&phase={phase}&group={group}"
    response = get_with_retry(req, headers=PESISTULOKSET_HEADERS)
    response.encoding = 'utf-8-sig' # Encode the data
    response = json.loads(response.text)

    for inf in response['data']:
        stats = inf['stats']
        player_id = inf['player_id']
        rast = stats['runnerAdvancingsSucceededTotal']
        rpest = stats['runnerPointEventSucceededTotal']
        rpect = stats['runnerPointEventCaughtTotal']
        rpeot = stats['runnerPointEventOutTotal']
        rpett = stats['runnerPointEventTriesTotal']
        rwt = stats['runnerWalksTotal']
        raowtt = stats['runnerAdvancingsOnWildThrowTotal']
        rtest = stats['runnerTailEventSucceededTotal']
        rtect = stats['runnerTailEventCaughtTotal']
        rteot = stats['runnerTailEventOutTotal']
        rtett = stats['runnerTailEventTriesTotal']

        [p.add_progress_stat(rast,rpest, rpect, rpeot, rpett,rwt, raowtt, rtest, rtect,
                              rteot, rtett) for p in players if p.id == player_id]

    return players
#%%
def return_hit_dist(events, counts,position = None):

    column_names = ['advance','wound','strike_out','run','percentage']
    if position:
        counts = counts[np.all(events[:,0:3] == position, axis = 1)]
        events = events[np.all(events[:,0:3] == position, axis = 1),:]
       
    base_combs = events[:,3:7]


    import_base_comb = base_combs[np.any(base_combs != 0,axis = 1)]
    import_base_counts = counts[np.any(base_combs != 0,axis = 1)]
    import_base_perc = np.around(import_base_counts / np.sum(import_base_counts), decimals=2)
    empty_base_df = pd.DataFrame(np.column_stack((import_base_comb,import_base_counts)),
                             columns = column_names)
    empty_base_df = empty_base_df.sort_values(by = "percentage", ascending=False)
    
    return empty_base_df.to_numpy()
#%%


'''
        'bases_beginning':[],
        'bases_end' : [],
        'advance':0,
        'wound':0,
        'strike_out':0,
        'run':0,
        'free_advance':0,
        'strike_out_fly':0,
        'advance_miss_thrown':0,
        'advance_block':0,
        'strike_out_advancing_stray_throw':0,
        'flee':0,
        'skip': 0,
        'others':0,
        'hit':0,
'''


file_name = "event_stats_narrow.pickle"
with open(file_name, 'rb') as f:
    event_stats = pickle.load(f)

event_stats_counts = np.array(list(event_stats.values()))

file_name = "unique_events_narrow.pickle"
with open(file_name, 'rb') as f:
    unique_events = pickle.load(f)
column_names = ['advance','wound','strike_out','run','percentage']

# %%
empty_base_df = return_hit_dist(unique_events, event_stats_counts, [0,0,0])
file_name = "game_info.pickle"

with open(file_name, 'rb') as f:
    season_games = pickle.load(f)
    
empty_base_win = unique_events
empty_base_win = np.c_[ empty_base_win, np.zeros(len(empty_base_win))]
empty_base_loss = unique_events
empty_base_loss = np.c_[ empty_base_loss, np.zeros(len(empty_base_loss))]

# %%

for game in season_games:

    game_events = game.events
    home = game.home
    away = game.away
    home_events = []
    away_events = []

    for event in game_events:

        if event[len(event)-1][0] == home:
            home_events.append(event)
        elif event[len(event)-1][0] == away:
            away_events.append(event)
        else:
            print("Error, wrong team information")

        
    home_stats = event_converter_narrow(home_events)
    away_stats = event_converter_narrow(away_events)

    home_events_unique,home_stats_counts = get_unique_events_and_counts(home_stats)
    away_events_unique,away_stats_counts = get_unique_events_and_counts(away_stats)

    '''
    empty_base_home = return_hit_dist(home_events_unique, home_stats_counts,[0,0,0])
    empty_base_away = return_hit_dist(away_events_unique, away_stats_counts,[0,0,0])
    '''

    if game.result == 1:
        rows_to_update_win = [np.where(np.equal(a,empty_base_win[:,0:7]).all(1))[0].item() for a in home_events_unique]
        rows_to_update_loss= [np.where(np.equal(a,empty_base_loss[:,0:7]).all(1))[0].item() for a in away_events_unique]
        empty_base_win[rows_to_update_win,7] =  empty_base_win[rows_to_update_win,7] + home_stats_counts
        empty_base_loss[rows_to_update_loss,7] = empty_base_loss[rows_to_update_loss,7] + away_stats_counts
    else:
        rows_to_update_win = [np.where(np.equal(a,empty_base_win[:,0:7]).all(1))[0].item() for a in away_events_unique]
        rows_to_update_loss= [np.where(np.equal(a,empty_base_loss[:,0:7]).all(1))[0].item() for a in home_events_unique]
        empty_base_win[rows_to_update_win,7] = empty_base_win[rows_to_update_win,7] + away_stats_counts
        empty_base_loss[rows_to_update_loss,7] = empty_base_loss[rows_to_update_loss,7] + home_stats_counts
    
    
#%%
column_names = ['advance','wound','strike_out','run','counts']

empty_base_win_pd = pd.DataFrame(empty_base_win[np.array(empty_base_win[:,0:3] == [0,0,0]).all(1)][:,3:8], columns = column_names)
empty_base_loss_pd = pd.DataFrame(empty_base_loss[np.array(empty_base_win[:,0:3] == [0,0,0]).all(1)][:,3:8], columns = column_names)


full_base_win_pd = pd.DataFrame(empty_base_win[np.array(empty_base_win[:,0:3] == [1,1,1]).all(1)][:,3:8], columns = column_names)
full_base_win_pd = full_base_win_pd.sort_values(by = "counts", ascending=False)

full_base_loss_pd = pd.DataFrame(empty_base_loss[np.array(empty_base_win[:,0:3] == [1,1,1]).all(1)][:,3:8], columns = column_names)
full_base_loss_pd = full_base_loss_pd.sort_values(by = "counts", ascending=False)

#%%
file_name = "hit_stats.pickle"
with open(file_name, 'rb') as f:
    all_season_events = pickle.load(f)

unique_events = np.zeros((1,7))-1
for event in all_season_events:
    unique_events = np.concatenate((event, unique_events), axis = 0)

unique_events = np.unique(unique_events,axis = 0)
unique_events = unique_events.astype(int)
unique_events = np.delete(unique_events,0,0)
unique_events_counts =  {key: 0 for key in range(0,len(unique_events))}

for event in all_season_events:
    temp_uniq, temp_counts = np.unique(event,axis = 0,return_counts=True)
    matches = [x in temp_uniq.tolist() for x in unique_events.tolist()]

    temp_array = np.zeros(len(unique_events))
    temp_array[matches] = temp_counts
    updated_counts = temp_array + list(unique_events_counts.values())

    temp_dict = {key: value for key,value in enumerate(updated_counts)}
    unique_events_counts.update(temp_dict)

ind_2 = np.sum(list(unique_events_counts.values()), axis = 0) 


# Save 
file_name = "event_stats_narrow.pickle"
out_file = open(file_name, 'wb')
pickle.dump(unique_events_counts,out_file)
out_file.close()

file_name = "unique_events_narrow.pickle"
out_file = open(file_name, 'wb')
pickle.dump(unique_events, out_file)
out_file.close()


#%%
file_name = "game_info.pickle"
with open(file_name, 'rb') as f:
    season_games = pickle.load(f)

file_name = "player_stats.pickle"
with open(file_name, 'rb') as f:
    player_stats = pickle.load(f)

file_name = 'player_ids_season_series_347.pickle'
with open(file_name, 'rb') as f:
    player_ids = np.array(pickle.load(f)).astype(int)

file_name = 'hit_evaluation.pickle'
with open(file_name, 'rb') as f:
    hits = pickle.load(f)

file_name = "teams_info.pickle"
with open(file_name, 'rb') as f:
    teams = pickle.load(f)
hits = pd.DataFrame(hits, columns=['player','home','away','base','turn','x','y','evaluation'])


#%%
# Read data from different sources
# season 2022
# For meta_stats apply update_player_id for player ids!!
file_name = "meta_stats.pickle"
with open(file_name, 'rb') as f:
    meta_stats = pickle.load(f)

season = 33
season_series = 347
season_stats = player_data_search(season, season_series, 1, 1, 1)


#%%
team_ids = np.unique(flatten(season_stats['team_ids']))
team_ids = team_ids.astype(int)# collect player id's and matches

season_stats['matches'] = season_stats['matches'].astype(int)
# Initialize an empty dictionary
player_dict = {}
for all_events in meta_stats:
    events = flatten(flatten(all_events))
    player_ids = list({x for x in events if isinstance(x, (int, float)) and x > 100})
    player_ids = [item for item in player_ids if item not in team_ids]
    # Iterate over the player IDs and update the dictionary
    for player_id in player_ids:
        if player_id in player_dict:
            player_dict[player_id]  = player_dict[player_id] +  1  # If exists, set value to 1
        else:
            player_dict[player_id] = 1  # If not exists, add key with value 1

#%%
player_team_pairs = []
# Collect also player-team pairs
for all_events in meta_stats:
    for event in all_events:
        player = event[1][0]
        team = event[len(event) - 1][0]
        player_team_pairs.append([player,team])
unique_pairs = np.unique(player_team_pairs, axis=0)

player_teams_dict = {}
for player_id, team_id in unique_pairs:
    if player_id in player_teams_dict:
        # Append team_id if player_id already exists in the dictionary
        player_teams_dict[player_id].append(team_id)
    else:
        # Create a new entry with team_id as the first team in the list
        player_teams_dict[player_id] = [team_id]

player_teams_df = pd.DataFrame.from_dict(player_teams_dict, orient='index')
player_teams_df['combined'] = player_teams_df.apply(lambda row: [int(x) for x in row if pd.notna(x)], axis=1)
player_teams_df = player_teams_df.drop(columns=[0, 1])
player_teams_df = player_teams_df.reset_index()
player_teams_df = player_teams_df.rename(columns={'index': 'player_id',
                                                  "combined" : 'meta_team_ids'})

#%%
# investigate gathered data from two different sources,
# why meta stats are wrong?
meta_pd = pd.DataFrame(list(player_dict.items()), columns=['key', 'value'])
meta_pd = meta_pd.rename(columns={meta_pd.columns[0]: 'player_id',
                         meta_pd.columns[1]: 'meta_matches'})
# add teams info
meta_pd = meta_pd.merge(player_teams_df, how = "outer", on = "player_id")
# update player_ids
meta_pd['player_id'] = meta_pd['player_id'].apply(update_player_id)
# sum possible dublicates
meta_pd = meta_pd.groupby('player_id').agg({'meta_matches': 'sum', 'meta_team_ids': 'first'}).reset_index()

#%%

season_pd = season_stats[['player_id','matches','team_ids']]
season_pd = season_pd.rename(columns={'matches': 'season_matches',
                                      'team_ids': 'season_team_ids',
                                      'player_id' : 'player_id'})

#%%
# merged stats
merge_pd = meta_pd.merge(season_pd, how='outer', on = 'player_id')
merge_pd = merge_pd.sort_values(by='player_id')
merge_pd['where'] = np.where(
    merge_pd['meta_matches'].notna() & merge_pd['season_matches'].notna(), 'both', 
    np.where(merge_pd['meta_matches'].isna(), 'season_stats', 'meta_stats')
)
#%%
merge_pd.sort_values(by=['season_team_ids'], inplace=True)
# 3462, 7909, 10915, 19016, 10952

# %%
temp = merge_pd[merge_pd["where"] != 'both']
temp.groupby('where').size().reset_index(name='counts')
# %%
