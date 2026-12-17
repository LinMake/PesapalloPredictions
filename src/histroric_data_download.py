#%%
import os
import pandas as pd
import pickle

# --------------------------------------------------
# Paths
# --------------------------------------------------

BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ODDS_PATH = os.path.join(BASE_PATH, "data", "historic_odds")

# --------------------------------------------------
# Load historical odds
# --------------------------------------------------

odds_df = pd.read_csv(
    os.path.join(ODDS_PATH, "pesapallo_matches_2026.csv")
)

# --------------------------------------------------
# Inspect data
# --------------------------------------------------

print(odds_df.head())
print(odds_df.shape)
print(odds_df.columns.tolist())
# %%
matches_df = pd.read_csv(os.path.join(BASE_PATH, "data", "all_home_runner_at_3.csv"))

# %%
file_name = "../data/ml/team_id_info.pickle"
with open(file_name, 'rb') as f:
    team_id_info = pickle.load(f)

file_name = "../data/ml/game_stats.pickle"
with open(file_name, 'rb') as f:
    game_stats = pickle.load(f)
    for game in game_stats:
        game.home = team_id_info[game.home]
        game.away = team_id_info[game.away]
# %%
file_name = "../data/teams/teams_info_2945_1.pickle"
with open(file_name, 'rb') as f:
    teams = pickle.load(f)
# %%
# --------------------------------------------------
# Team ID mapping
# --------------------------------------------------

TEAM_ID_MAP = {
    "Vimpeli": 1050,
    "Sotkamo": 1056,
    "Kouvola": 1059,
    "Tampere": 5028,
    "Hyvinkaa": 1054,
    "Kitee": 1529,
    "Joensuu": 1057,
    "Raahe": 1052,
    "Kempele": 2946,
    "Imatra": 1223,
    "Koskenkorva": 1049,
    "Alajarvi": 2173,
}

# Create team ID columns
odds_df["home_team_id"] = odds_df["home_team"].map(TEAM_ID_MAP)
odds_df["away_team_id"] = odds_df["away_team"].map(TEAM_ID_MAP)

# Remove matches involving unknown teams
odds_df = odds_df.dropna(
    subset=["home_team_id", "away_team_id"]
).copy()

# Convert team IDs to integers
odds_df["home_team_id"] = odds_df["home_team_id"].astype(int)
odds_df["away_team_id"] = odds_df["away_team_id"].astype(int)

# Reset index
odds_df = odds_df.reset_index(drop=True)
# %%
# Original implied probabilities
odds_df["prob_1"] = 1 / odds_df["odds_1"]
odds_df["prob_x"] = 1 / odds_df["odds_x"]
odds_df["prob_2"] = 1 / odds_df["odds_2"]

# Original payout
odds_df["payout"] = 1 / (
    odds_df["prob_1"] +
    odds_df["prob_x"] +
    odds_df["prob_2"]
)

# Normalized two-way probabilities
odds_df["prob_home"] = odds_df["prob_1"] / (
    odds_df["prob_1"] + odds_df["prob_2"]
)

odds_df["prob_away"] = odds_df["prob_2"] / (
    odds_df["prob_1"] + odds_df["prob_2"]
)

# Two-way odds preserving the original payout
odds_df["odds_home"] = odds_df["payout"] / odds_df["prob_home"]
odds_df["odds_away"] = odds_df["payout"] / odds_df["prob_away"]
# %%
