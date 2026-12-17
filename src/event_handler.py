#%%

import matplotlib.pyplot as plt
from multiprocessing.sharedctypes import Value
from operator import concat
import json
import numpy as np
from functools import reduce
from operator import concat
import pandas as pd
from typing import List
from game import Game
from help_functions import PESISTULOKSET_HEADERS, get_with_retry


def convert_base_situation(situation: List[int]) -> str:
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
        return 'empty'
    elif situation[1] == situation[2] == None:
        return 'one'
    elif situation[0] == situation[2] == None:
        return 'two'
    elif situation[0] == situation[1] == None:
        return 'three'
    elif situation[2] == None:
        return 'one-two'
    elif situation[1] == None:
        return 'one-three'
    elif situation[0] == None:
        return 'two-three'
    else:
        return 'full'    

def rank_hits(games: List[Game]):
    '''
    Rates each hit during the season.

    Args:
        games (List[game]): List of all season games. Each game is an instance
            of the `game` class. SEE ALSO: `game.py` for the implementation details.

    Returns:
        pandas.DataFrame: Rated hits in a pandas DataFrame format.

    Example:
        rank_hits(season_2022_games)
    '''

    # We would say that the team is focused to get ~6.5 runs in average/period 
    # Each period has total 12 outs so penalty for out is 6.5/12~0.54 ?? 

    # TODO improve penalty, game situation affects
    out_penalty = - 6.5 / 12
    home_base_evaluation = 0.1
    first_base_evaluation = 0.16
    second_base_evaluation = 0.24
    third_base_evaluation = 0.46

    out_event = 'paloi'
    wound_event = 'haavoittui'
    advance_event = 'eteni'
    number_of_outs_first_base = 0
    number_of_wounds_first_base = 0
    number_of_advances_first_base = 0

    number_of_outs_second_base = 0
    number_of_wounds_second_base = 0
    number_of_advances_second_base = 0

    number_of_outs_third_base = 0
    number_of_wounds_third_base = 0
    number_of_advances_third_base = 0

    number_of_outs_home_base = 0
    number_of_wounds_home_base = 0
    number_of_advances_home_base = 0
    hit_stats = []

    for game in games:
        for event in game.events:
            number_of_outs_first_base = 0
            number_of_wounds_first_base = 0
            number_of_advances_first_base = 0

            number_of_outs_second_base = 0
            number_of_wounds_second_base = 0
            number_of_advances_second_base = 0

            number_of_outs_third_base = 0
            number_of_wounds_third_base = 0
            number_of_advances_third_base = 0

            number_of_outs_home_base = 0
            number_of_wounds_home_base = 0
            number_of_advances_home_base = 0
            start_position = convert_base_situation(event[0])
            for ev in event:

                if 'hit' in ev:
                    player = ev[0]
                    hit_number = ev[2]
                    hit_coordinates = ev[3]
                elif 'ykköspesälle' in ev:
                    if out_event in ev:
                        number_of_outs_first_base +=1
                    if wound_event in ev:
                        number_of_wounds_first_base +=1
                    if advance_event in ev:
                        number_of_advances_first_base +=1
                elif 'kakkospesälle' in ev:
                    if out_event in ev:
                        number_of_outs_second_base +=1
                    if wound_event in ev:
                        number_of_wounds_second_base +=1
                    if advance_event in ev:
                        number_of_advances_second_base +=1
                elif 'kolmospesälle' in ev:
                    if out_event in ev:
                        number_of_outs_third_base +=1
                    if wound_event in ev:
                        number_of_wounds_third_base +=1
                    if advance_event in ev:
                        number_of_advances_third_base +=1

                elif 'kotipesään' in ev:
                    if out_event in ev:
                        number_of_outs_home_base +=1
                    if wound_event in ev:
                        number_of_wounds_home_base +=1
                    if advance_event in ev:
                        number_of_advances_home_base +=1
                else:
                    pass

            advance_evaluation = np.sum(np.array([number_of_advances_first_base, 
                                    number_of_advances_second_base, 
                                    number_of_advances_third_base, 
                                    number_of_advances_home_base]) \
                                * np.array([first_base_evaluation, 
                                        second_base_evaluation,
                                        third_base_evaluation,1])) 
            wound_evaluation = np.sum(np.array([number_of_wounds_first_base,
                                        number_of_wounds_second_base,
                                        number_of_wounds_third_base,
                                        number_of_wounds_home_base]) \
                                * np.array([-home_base_evaluation,
                                        -first_base_evaluation, 
                                        -second_base_evaluation,
                                        -third_base_evaluation]))
            out_evaluation = np.sum(np.array([number_of_outs_first_base,
                                            number_of_outs_second_base,
                                            number_of_outs_third_base,
                                            number_of_outs_home_base])
                                * out_penalty)
            hit_evaluation = advance_evaluation + wound_evaluation + out_evaluation
            
            hit_stats.append([player, game.id, game.home, game.away,start_position, hit_number, hit_coordinates[0],hit_coordinates[1], hit_evaluation])
    hit_stats_pd = pd.DataFrame(hit_stats, columns=['player', 'id', 'home','away','base','turn','x','y','evaluation'])
    return(hit_stats_pd)

#%%
# TODO Maybe move to somewhere else these stats need much more information

def get_all_events(match_id, *, match_events=None):
    """Parse playable event groups, keeping the raw records separate."""
    if match_events is None:
        match_events = get_meta_stats(match_id)

    all_actions = []
    for group in match_events:
        if not isinstance(group, dict) or group.get("groupType") != "o":
            continue
        events = group.get("events")
        if not isinstance(events, list) or not events:
            continue
        team = group.get("team")
        start = events[0].get("runnersAtBases") if isinstance(events[0], dict) else None
        end = events[-1].get("runnersAtBases") if isinstance(events[-1], dict) else None
        if team is None or any(not isinstance(bases, list) or len(bases) < 4 for bases in (start, end)):
            continue

        event_actions = []
        player_id = None
        status = None
        for event in events:
            action = []
            texts = event.get("texts") if isinstance(event, dict) else None
            if isinstance(texts, list):
                for text in texts:
                    if isinstance(text, dict):
                        kind = text.get("type")
                        if kind == "player":
                            team = text.get("team") or team
                            player_id = text.get("id")
                        elif kind == "hit":
                            hit = text.get("hit")
                            if isinstance(hit, dict):
                                x, y = hit.get("x"), hit.get("y")
                                if x is not None and y is not None:
                                    action.extend([hit.get("batter_player_id"), "hit", hit.get("hit_number"), (x, y)])
                        elif kind == "event":
                            status = text.get("text")
                    elif isinstance(text, str) and "lyönti" not in text.lower():
                        action.extend([player_id, status, text])
            event_actions.append([entry for entry in action if entry is not None])

        if any(event_actions):
            all_actions.append([start[1:4], *event_actions, end[1:4], [team]])

    return all_actions


def get_meta_stats(match_id):
    req = f"https://www.pesistulokset.fi/api/v1/online/{match_id}/events"
    response = get_with_retry(req, headers=PESISTULOKSET_HEADERS)
    response.raise_for_status()
    response.encoding = "utf-8-sig"
    data = json.loads(response.text)
    events = data.get("events") if isinstance(data, dict) else None
    return [entry for entry in events if isinstance(entry, dict)] if isinstance(events, list) else []


#%%
#temp = get_all_events(42468)
#%%
def convert_to_binary(x):
    if x is not None:
        return 1
    else:
        return 0
    
# Flat array with items or lists to one dimensional list
def flatten(x):
    ret_array = []
    for item in x:
        if type(item) is int:
            ret_array.append(item)
        else:
            ret_array = ret_array + item
    return ret_array

def event_converter_wide(events):
    bases = ['ykköspesälle','kakkospesälle','kolmospesälle']
    all_outbreaks = []
    for event in events:
        outbreaks = {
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
        }
        bases_beginning = event[0]
        bases_beginning = [convert_to_binary(x) for x in bases_beginning]
        bases_finally = event[len(event) - 2]
        team = event[len(event) - 1]
        bases_finally = [convert_to_binary(x) for x in bases_finally]
        outbreaks['bases_beginning'] = bases_beginning
        outbreaks['bases_end'] = bases_finally
        outbreaks['team'] = team
        for ev in event:
            if "eteni" in ev:
                if 'kotipesään' in ev:
                    outbreaks['run'] = outbreaks['run'] + 1
                elif any(base in bases for base in ev):
                    outbreaks['advance'] = outbreaks['advance'] + 1  
                else:
                    print(f'Mystique even happened when eteni: {event}')
            elif "paloi" in ev:
                outbreaks['strike_out'] = outbreaks['strike_out'] + 1
            elif "haavoittui" in ev:
                outbreaks['wound'] = outbreaks['wound'] + 1
            elif "paloi edetessään harhaheitolla" in ev:
                outbreaks['strike_out_advancing_stray_throw'] = outbreaks['strike_out_advancing_stray_throw'] + 1
            elif "karkasi" in ev:
                outbreaks['flee'] = outbreaks['flee'] + 1
            elif "hit" in ev:
                outbreaks['hit'] = outbreaks['hit'] + 1
            elif "jätettiin välistä" in ev:
                outbreaks['skip'] = outbreaks['skip'] + 1
            elif "sai vapaataipaleen väärien syöttöjen johdosta" in ev:
                outbreaks['free_advance'] = outbreaks['free_advance'] + 1 
            elif "eteni harhaheitolla" in ev:
                outbreaks['advance_miss_thrown'] = outbreaks['advance_miss_thrown'] + 1
            elif "paloi kärpäsenä" in ev:
                outbreaks['strike_out_fly'] = outbreaks['strike_out_fly']
            elif "paloi kärpäsenä ulkopelaajan toimesta" in ev:
                outbreaks['strike_out_fly'] = outbreaks['strike_out_fly']
            elif "paloi kärpäsenä lukkarin toimesta" in ev:
                outbreaks['strike_out_fly'] = outbreaks['strike_out_fly']
            elif 'sai vapaataipaleen ulkopelaajan estäessä' in ev:
                outbreaks['advance_block'] = outbreaks['advance_block'] + 1
            else:
                if len(ev) != 5 and len(ev) != 1 and len(ev) != 0:
                    print(f'Undefined event occurred: {ev}')
                    outbreaks['others'] = outbreaks['others'] + 1
        all_outbreaks.append(flatten(list(outbreaks.values())))
    return all_outbreaks
            
def event_converter_narrow(events):
    if len(events) == 0:
        return []
    bases = ['ykköspesälle','kakkospesälle','kolmospesälle']
    all_outbreaks = []
    for event in events:
        outbreaks = {
        'bases_beginning':[],
        'advance':0,
        'wound':0,
        'strike_out':0,
        'run':0,
        }
        bases_beginning = event[0]
        bases_beginning = [convert_to_binary(x) for x in bases_beginning]
        outbreaks['bases_beginning'] = bases_beginning
        for ev in event:
            if "eteni" in ev:
                if 'kotipesään' in ev:
                    outbreaks['run'] = outbreaks['run'] + 1
                elif any(base in bases for base in ev):
                    outbreaks['advance'] = outbreaks['advance'] + 1  
                else:
                    print(f'Mystique even happened when eteni: {event}')
            elif "paloi" in ev:
                outbreaks['strike_out'] = outbreaks['strike_out'] + 1
            elif "haavoittui" in ev:
                outbreaks['wound'] = outbreaks['wound'] + 1
            else:
                pass
        all_outbreaks.append(flatten(list(outbreaks.values())))
    return all_outbreaks

def get_unique_events_and_counts(events):
    unique_events, unique_counts = np.unique(events,axis = 0,return_counts=True)
    return unique_events,unique_counts
 

