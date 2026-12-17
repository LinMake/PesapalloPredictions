#%%
import os
current_file_path = os.path.abspath(__file__)
# Set the working directory to the directory containing the script
# os.chdir(os.path.dirname(current_file_path))
from operator import concat
import json
import pandas as pd
import numpy as np
import pickle as pickle
from help_functions import save_to_pickle, PESISTULOKSET_HEADERS, get_with_retry
from typing import List
import time



#%%
def update_player_id(id: int) -> int:
    '''Try to update player id
    Args:
        id (int): The player id  

    Returns:
        int: player id (updated or not)
    '''
    # request to player stats page
    req = f'https://api.pesistulokset.fi/api/v1/public/player/{id}?apikey=wRX0tTke3DZ8RLKAMntjZ81LwgNQuSN9'
    response = get_with_retry(req,allow_redirects=True, headers=PESISTULOKSET_HEADERS)
    response.encoding = 'utf-8-sig'  # Encode the data
    text = json.loads(response.text)
    main_id = text['main_id']
    return main_id

def update_pd_player_ids(player_stat_df: pd.DataFrame) -> pd.DataFrame:
    '''Uppdate all player ids of pandas dataframe with column "player_id" '''
    unique_player_ids = player_stat_df['player_id'].unique()   
    player_id_dict = {id: update_player_id(id) for id in unique_player_ids} 
    player_stat_df['player_id'] = player_stat_df['player_id'].map(player_id_dict)
    return player_stat_df


def get_season_ids(seasonSeries: int, phace: int) -> List[int]:
    '''Get all player ids of the season '''
    url = 'https://v1.pesistulokset.fi/api/v1/stats/pelaajat/lyodyt?' 
    params = {
        'seasonSeries' : seasonSeries,
        'phase' : phace   
    }
    response = get_with_retry(url, params=params, headers=PESISTULOKSET_HEADERS)
    response.encoding = 'utf-8-sig' 
    response.raise_for_status()
    payload = json.loads(response.text)
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list):
        print(f"No player list for season {seasonSeries}, phase {phace}.")
        return []
    return [row["player_id"] for row in data if isinstance(row, dict) and row.get("player_id") is not None]



# %%
# Update player database
def update_player_database(player_id: int) -> None:
    '''Update the "../data/player_stats/player_info.pickle" file 
       with stats for the given player ID.
       
    Args:
        player_id (int): The player ID to update in the database.
        
    Raises:
        Exception: If the request fails.
    '''
    
    # API endpoint URL
    url = "https://www.pesistulokset.fi/api/v1/stats-tool/players"

    # Parameters to be sent with the request
    params = {'player': player_id}

    # Send the GET request
    response = get_with_retry(url, params=params, headers=PESISTULOKSET_HEADERS)
    response.encoding = 'utf-8-sig'  # Encode the data

    if response.status_code != 200:
        raise Exception(f"API request failed with status code {response.status_code}")

    payload = json.loads(response.text)
    records = payload.get("data") if isinstance(payload, dict) else None
    rows = [row for row in records if isinstance(row, dict)] if isinstance(records, list) else []
    player_stats = pd.DataFrame(rows)
    if not {"player_id", "match_date"}.issubset(player_stats.columns):
        print(f"No usable match stats returned for player {player_id}.")
        return
    player_stats["match_date"] = pd.to_datetime(player_stats["match_date"], errors="coerce")
    player_stats = player_stats.dropna(subset=["player_id", "match_date"])
    if player_stats.empty:
        print(f"No usable match stats returned for player {player_id}.")
        return

    file_path = "../data/player_stats/player_info.pickle"
    with open(os.path.join(os.path.dirname(current_file_path), file_path), 'rb') as f:
        all_player_stats = pickle.load(f)

    # Check if player exists in the database
    if player_id in all_player_stats['player_id'].values:
        # earliers record in database
        latest_record = all_player_stats[all_player_stats['player_id'] == player_id]['match_date'].max()
        earliest_record = all_player_stats[all_player_stats['player_id'] == player_id]['match_date'].min()
        # Check if there are new events to include
        if latest_record < player_stats['match_date'].max() :
            new_stats = player_stats[player_stats['match_date'] > latest_record]
            all_player_stats = pd.concat([all_player_stats, new_stats])
        if earliest_record > player_stats['match_date'].min():
            new_stats = player_stats[player_stats['match_date'] < earliest_record]
            all_player_stats = pd.concat([all_player_stats, new_stats])
    else:
        # Add all collected player data to the database if the player exists
        all_player_stats = pd.concat([all_player_stats, player_stats])

    all_player_stats["temperature"] = (
    pd.to_numeric(all_player_stats["temperature"], errors="coerce")
    .fillna(20)
)

    all_player_stats["windy"] = (
        pd.to_numeric(all_player_stats["windy"], errors="coerce")
        .fillna(0)
    )

    all_player_stats["rainy"] = (
        pd.to_numeric(all_player_stats["rainy"], errors="coerce")
        .fillna(0)
    )

    # Save the updated player stats
    save_to_pickle(all_player_stats, "player_stats", "player_info.pickle")
#%%
def get_player_awards(player_id:int):
    url = f"https://api.pesistulokset.fi/api/v1/public/player/{player_id}?"

    # Parameters to be sent with the request
    params = {'apikey' : 'wRX0tTke3DZ8RLKAMntjZ81LwgNQuSN9'}
    # Send the GET request
    response = get_with_retry(url, params=params, headers=PESISTULOKSET_HEADERS)
    response.encoding = 'utf-8-sig'  # Encode the da
    text = json.loads(response.text)
    trophies = text['trophies']

    player_trophies = []
    for trophy_data in trophies:
        trophy_id = trophy_data['trophy']['id']
        trophy_name = trophy_data['trophy']['name']
        seriesSeasonSeries = trophy_data['seriesSeasonSeries']['id']
        seriesSeason = trophy_data['seriesSeason']['season']
        player_trophies.append([player_id, seriesSeasonSeries,seriesSeason, trophy_id, trophy_name])
    return player_trophies


def collect_season_trohies(player_list):
    all_player_trophies = []
    for player in player_list:
        all_player_trophies += get_player_awards(player)
    all_player_trophies_pd = pd.DataFrame(all_player_trophies, 
                                columns=['player_id', 'seriesSeasonSeries','seriesSeason',
                                         'trophy_id','trophy_name'])
    return all_player_trophies_pd
    
    
