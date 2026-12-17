#%%
# TODO include hitstats somehow
class Game:
    """
    Pesapallo match details
    """

    def __init__(self,id,home,away,
                 runs_home_first_period,runs_away_first_period,
                 runs_home_second_period, runs_away_second_period,
                 runs_home_super_inning,runs_away_super_inning,
                 runs_home_scoring_contest, runs_away_scoring_contes,
                 result, home_squad, away_squad, stadium, town, date,
                 weather_obs, events, meta_stats):
        self.id = id
        self.home = home
        self.away = away
        self.result = result
        self.runs_home_first_period = runs_home_first_period
        self.runs_away_first_period = runs_away_first_period
        self.runs_home_second_period = runs_home_second_period
        self.runs_away_second_period = runs_away_second_period
        self.runs_home_super_inning = runs_home_super_inning
        self.runs_away_super_inning = runs_away_super_inning
        self.runs_home_scoring_contest = runs_home_scoring_contest
        self.runs_away_scoring_contes = runs_away_scoring_contes
        self.home_squad = home_squad
        self.away_squad = away_squad
        self.stadium = stadium
        self.town = town
        self.date = date
        self.weather_obs = weather_obs
        self.events = events
        self.meta_stats = meta_stats
    
    def __str__(self):
        return str(self.result)

    

# %%
