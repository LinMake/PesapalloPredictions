#%%
import os
import numpy as np
import pandas as pd
from bisect import bisect_left
from tqdm.auto import tqdm


#%%
# ==================================================
# 1. Read datasets
# ==================================================



base_path = (
    r"C:\Users\Marku\Documents\Yliopisto"
    r"\Ohjelmointi\OmatProjektit\Pesapallo\data\analysis"
)
positions_df = pd.read_csv(
    os.path.join(base_path, "all_positions.csv"),
    dtype={"base_situation": str}
)

game_runs_df = pd.read_csv(
    os.path.join(base_path, "game_runs_df.csv")
)

starting_squads_df = pd.read_csv(
    os.path.join(base_path, "starting_squads.csv")
)

matches_df = pd.read_csv(
    os.path.join(base_path, "all_home_runner_at_3.csv")
)

hit_stats_df = pd.read_csv(
    os.path.join(base_path, "hit_stats.csv")
)
player_info_df = pd.read_csv(
    os.path.join(base_path, "player_info.csv")
)


#%%
# ==================================================
# 2. Prepare datasets
# ==================================================

positions_df["date"] = pd.to_datetime(
    positions_df["date"]
)

matches_df["date"] = pd.to_datetime(matches_df["date"])

hit_stats_df = hit_stats_df.rename(
    columns={"game_date": "date"}
)
hit_stats_df["batter_id"] = (
    hit_stats_df["batter_id"].astype("string")
)

hit_stats_df["date"] = pd.to_datetime(hit_stats_df["date"])

# Add dates to starting squads
date_lookup = (
    matches_df[["game_id", "date"]]
    .drop_duplicates("game_id")
)

starting_squads_df = starting_squads_df.merge(
    date_lookup,
    on="game_id",
    how="left",
    validate="many_to_one"
)
# Player statistics
player_info_df["match_date"] = pd.to_datetime(
    player_info_df["match_date"]
)

# Use consistent player ID types
starting_squads_df["player_id"] = (
    starting_squads_df["player_id"].astype("string")
)

player_info_df["player_id"] = (
    player_info_df["player_id"].astype("string")
)

if starting_squads_df["date"].isna().any():
    raise ValueError("Some lineup game IDs have no matching date.")

# Field coordinates
hit_stats_df["x_coord"] = hit_stats_df["x_coord"] / 2.5
hit_stats_df["y_coord"] = abs(
    hit_stats_df["y_coord"] - 100
)

# Classify hits into eight sectors
conditions = [
    (hit_stats_df["y_coord"] > 65) &
    (hit_stats_df["x_coord"] < 14),

    (hit_stats_df["y_coord"] > 65) &
    (hit_stats_df["x_coord"] < 26),

    hit_stats_df["y_coord"] > 65,

    (hit_stats_df["y_coord"] > 30) &
    (hit_stats_df["x_coord"] < 14),

    (hit_stats_df["y_coord"] > 30) &
    (hit_stats_df["x_coord"] < 26),

    hit_stats_df["y_coord"] > 30,

    (hit_stats_df["y_coord"] <= 30) &
    (hit_stats_df["x_coord"] < 21),

    hit_stats_df["y_coord"] <= 30
]

area_levels = [
    "upper_left",
    "upper_middle",
    "upper_right",
    "middle_left",
    "middle_middle",
    "middle_right",
    "bottom_left",
    "bottom_right"
]

area_cols = [
    "area_" + area for area in area_levels
]

hit_stats_df["area"] = np.select(
    conditions,
    area_levels,
    default="unclassified"
)

# Convert hit statistics to numeric
for col in ["pointhits_4", "pointhits_3"]:
    hit_stats_df[col] = pd.to_numeric(
        hit_stats_df[col],
        errors="coerce"
    ).fillna(0)


# History window
batter_history_n = 15
pitcher_history_n = 10

# Team history windows
team_position_history_n = 60
team_runner_history_n = 30
team_pwt_history_n = 30

PLAYER_SAMPLE_SIZE = 20
N_PLAYERS = 12

PLAYER_FEATURE_CONFIG = {
    "batadv_succeeded_percentage": True,
    "batadv_caughts_percentage": True,
    "batadv_outs_percentage": True,

    "runpadv_succeeded_percentage": True,
    "runpadv_caughts_percentage": True,
    "runpadv_outs_percentage": True,

    "runtadv_succeeded_percentage": True,
    "runtadv_caughts_percentage": True,
    "runtadv_out_percentage": True,
}

player_feature_cols = [
    col
    for col, enabled in PLAYER_FEATURE_CONFIG.items()
    if enabled
]

home_player_cols = [
    f"home_{col}_{i}"
    for col in player_feature_cols
    for i in range(1, N_PLAYERS + 1)
]

away_player_cols = [
    f"away_{col}_{i}"
    for col in player_feature_cols
    for i in range(1, N_PLAYERS + 1)
]

# Select feature groups
FEATURE_CONFIG = {
    "pointhits_4": True,
    "pointhits_3": True,
    "pointhits_2": True,
    "pointhits_1": True,
    "tailhits_4": True,
    "tailhits_3": True,
    "tailhits_2": True,
    "tailhits_1": True,
    "out_1": True,
    "out_2": True,
    "out_3": True,
    "out_4": True,
    "log_n_hits": True
}


# Active hit-statistic variables
# Active hit-statistic variables
point_vars = [
    col for col in [
        "pointhits_4",
        "pointhits_3",
        "pointhits_2",
        "pointhits_1",
        "tailhits_4",
        "tailhits_3",
        "tailhits_2",
        "tailhits_1",
        "out_1",
        "out_2",
        "out_3",
        "out_4"
    ]
    if FEATURE_CONFIG[col]
]


if not point_vars:
    raise ValueError("At least one hit-statistic feature must be enabled.")


print(f"Batter history size: {batter_history_n}")
print(f"Pitcher history size: {pitcher_history_n}")
print("Active feature groups:", point_vars)



# ==================================================
# 3. Precompute hit statistics
# ==================================================

# Sum points by match, batter, statistic and sector
hit_aggregated = (
    hit_stats_df.loc[
        hit_stats_df["area"].isin(area_levels)
    ]
    .groupby(
        ["game_id", "batter_id", "area"]
    )[point_vars]
    .sum()
    .unstack("area", fill_value=0)
)


# Ensure all eight sectors exist for each statistic
expected_cols = pd.MultiIndex.from_product(
    [point_vars, area_levels]
)

hit_aggregated = hit_aggregated.reindex(
    columns=expected_cols,
    fill_value=0
)


# Create unique feature names
hit_aggregated.columns = [
    f"{stat}_{area}"
    for stat, area in hit_aggregated.columns
]


# Feature column names
point_feature_cols = [
    f"{stat}_{area}"
    for stat in point_vars
    for area in area_levels
]


# Number of hit observations per match and batter
hit_counts = (
    hit_stats_df.groupby(
        ["game_id", "batter_id"]
    )
    .size()
    .rename("n_hits")
)


hit_aggregated = hit_aggregated.join(hit_counts)

hit_aggregated = hit_aggregated.fillna(0)


# All accumulated feature columns
feature_cols = point_feature_cols + ["n_hits"]


# Dictionary: (game_id, player_id) -> feature vector
player_game_features = {
    key: row
    for key, row in zip(
        hit_aggregated.index,
        hit_aggregated[feature_cols].to_numpy(dtype=float)
    )
}


zero_features = np.zeros(
    len(feature_cols),
    dtype=float
)

#%%
# ==================================================
# 4. Precompute team statistics per match
# ==================================================

# Unique starting players per team and match
lineup_players = (
    starting_squads_df[
        ["game_id", "team_role", "player_id"]
    ]
    .dropna(subset=["player_id"])
    .drop_duplicates()
    .copy()
)

# Attach each player's hit statistics
lineup_players["features"] = [
    player_game_features.get(
        (game_id, player_id),
        zero_features
    )
    for game_id, player_id in zip(
        lineup_players["game_id"],
        lineup_players["player_id"]
    )
]

# Sum opposing team players' features
team_features_df = pd.DataFrame(
    np.vstack(lineup_players["features"].values),
    columns=feature_cols
)

team_features_df[["game_id", "team_role"]] = (
    lineup_players[["game_id", "team_role"]].reset_index(drop=True)
)

team_features_df = (
    team_features_df.groupby(
        ["game_id", "team_role"],
        as_index=False
    )[feature_cols]
    .sum()
)

# Dictionary: (game_id, team_role) -> feature vector
team_game_features = {
    (row.game_id, row.team_role):
        row[feature_cols].to_numpy(dtype=float)
    for _, row in team_features_df.iterrows()
}

#%%
# ==================================================
# 5. Precompute player appearance histories
# ==================================================

# Unique player appearances
appearances_df = (
    starting_squads_df[
        ["player_id", "game_id", "date"]
    ]
    .drop_duplicates(
        ["player_id", "game_id"]
    )
    .sort_values("date")
)

# Dictionary: player_id -> list of (date, game_id)
batter_histories = {}

for player_id, group in appearances_df.groupby("player_id"):

    batter_histories[player_id] = list(
        zip(
            group["date"].tolist(),
            group["game_id"].tolist()
        )
    )


# Pitcher appearances only
pitcher_appearances_df = (
    starting_squads_df.loc[
        starting_squads_df["def_pos"] == "L",
        ["player_id", "game_id", "date", "team_role"]
    ]
    .drop_duplicates(["player_id", "game_id"])
    .sort_values("date")
)

# Dictionary: pitcher_id -> list of appearances
pitcher_histories = {}

for player_id, group in pitcher_appearances_df.groupby("player_id"):

    pitcher_histories[player_id] = list(
        zip(
            group["date"].tolist(),
            group["game_id"].tolist(),
            group["team_role"].tolist()
        )
    )

# ==================================================
# 6. Precompute team histories
# ==================================================

# --------------------------------------------------
# Match histories
# --------------------------------------------------

team_match_histories = {}

for game in matches_df.itertuples(index=False):

    # Home team history
    home_record = {
        "date": game.date,
        "runner_at_3": game.home_runner_at_3,
        "runs_scored": (
            game.runs_home_first_period +
            game.runs_home_second_period
        ),
        "runs_against": (
            game.runs_away_first_period +
            game.runs_away_second_period
        )
    }

    team_match_histories.setdefault(
        game.home, []
    ).append(home_record)

    # Away team history
    away_record = {
        "date": game.date,
        "runner_at_3": game.away_runner_at_3,
        "runs_scored": (
            game.runs_away_first_period +
            game.runs_away_second_period
        ),
        "runs_against": (
            game.runs_home_first_period +
            game.runs_home_second_period
        )
    }

    team_match_histories.setdefault(
        game.away, []
    ).append(away_record)


# Sort histories chronologically
for team_id in team_match_histories:

    team_match_histories[team_id].sort(
        key=lambda x: x["date"]
    )


# --------------------------------------------------
# Position histories
# --------------------------------------------------

position_levels = [
    "000", "001", "010", "100",
    "101", "011", "110", "111"
]

team_position_histories = {}

for team_id, group in positions_df.groupby("team_id"):

    group = group.sort_values("date")

    team_position_histories[team_id] = {
        "dates": group["date"].tolist(),
        "base_situation": group["base_situation"].tolist(),
        "positions": group["positions"].tolist()
    }

# ==================================================
# 6.1. Precompute player advancement statistics
# ==================================================

# Raw numerator and denominator columns
player_percentage_sources = {
    "batadv_succeeded_percentage": (
        "batadv_succeeded", "batadv_tries"
    ),
    "batadv_caughts_percentage": (
        "batadv_caughts", "batadv_tries"
    ),
    "batadv_outs_percentage": (
        "batadv_outs", "batadv_tries"
    ),

    "runpadv_succeeded_percentage": (
        "runpadv_succeeded", "runpadv_tries"
    ),
    "runpadv_caughts_percentage": (
        "runpadv_caughts", "runpadv_tries"
    ),
    "runpadv_outs_percentage": (
        "runpadv_outs", "runpadv_tries"
    ),

    "runtadv_succeeded_percentage": (
        "runtadv_succeeded", "runtadv_tries"
    ),
    "runtadv_caughts_percentage": (
        "runtadv_caughts", "runtadv_tries"
    ),
    "runtadv_out_percentage": (
        "runtadv_out", "runtadv_tries"
    )
}

# Only calculate enabled features
active_player_sources = {
    feature: source
    for feature, source in player_percentage_sources.items()
    if PLAYER_FEATURE_CONFIG[feature]
}

# Convert source columns to numeric
source_cols = sorted({
    col
    for source in active_player_sources.values()
    for col in source
})

for col in source_cols:
    player_info_df[col] = pd.to_numeric(
        player_info_df[col],
        errors="coerce"
    )

# Calculate match-specific percentages
for feature, (numerator, denominator) in (
    active_player_sources.items()
):
    player_info_df[feature] = (
        player_info_df[numerator] /
        player_info_df[denominator].replace(0, np.nan)
    )

    player_info_df[feature] = (
        player_info_df[feature].replace(
            [np.inf, -np.inf],
            np.nan
        )
    )

# Sort chronologically
player_info_df = player_info_df.sort_values(
    ["player_id", "match_date"]
)

# Dictionary: player_id -> historical dates and feature values
player_histories = {}

for player_id, group in player_info_df.groupby("player_id"):

    player_histories[player_id] = {
        "dates": group["match_date"].tolist(),
        "values": group[player_feature_cols].to_numpy(
            dtype=float
        )
    }


def get_player_features(player_id, match_date):

    history = player_histories.get(player_id)

    # No historical information
    if history is None:
        return np.full(len(player_feature_cols), np.nan)

    dates = history["dates"]
    values = history["values"]

    # Exclude current match and all matches on the same date
    end_idx = bisect_left(dates, match_date)

    start_idx = max(
        0,
        end_idx - PLAYER_SAMPLE_SIZE
    )

    previous_values = values[start_idx:end_idx]

    if len(previous_values) == 0:
        return np.full(len(player_feature_cols), np.nan)

    # Mean of the latest match-specific percentages
    return np.array([
        np.nanmean(previous_values[:, i])
        if np.isfinite(previous_values[:, i]).any()
        else np.nan
        for i in range(len(player_feature_cols))
    ])


# ==================================================
# 7. Team feature functions
# ==================================================

def get_team_features(team_id, match_date):

    # --------------------------------------------------
    # Historical matches
    # --------------------------------------------------

    history = team_match_histories.get(
        team_id, []
    )

    dates = [
        x["date"] for x in history
    ]

    # Exclude current match and all matches on same date
    end_idx = bisect_left(dates, match_date)

    previous_matches = history[
        max(0, end_idx - max(
            team_runner_history_n,
            team_pwt_history_n
        )):end_idx
    ]

    # --------------------------------------------------
    # Runner at third
    # --------------------------------------------------

    runner_history = previous_matches[
        -team_runner_history_n:
    ]

    runner_values = [
        x["runner_at_3"]
        for x in runner_history
        if pd.notna(x["runner_at_3"])
    ]

    runner_at_3 = (
        np.mean(runner_values)
        if runner_values else np.nan
    )

    # --------------------------------------------------
    # Pythagorean winning percentage
    # --------------------------------------------------

    pwt_history = previous_matches[
        -team_pwt_history_n:
    ]

    if len(previous_matches) < 5:

        pwt = 0.5

    else:

        runs_scored = sum(
            x["runs_scored"]
            for x in pwt_history
        )

        runs_against = sum(
            x["runs_against"]
            for x in pwt_history
        )

        denominator = (
            runs_scored ** 2 +
            runs_against ** 2
        )

        pwt = (
            runs_scored ** 2 / denominator
            if denominator > 0 else 0.5
        )

    # --------------------------------------------------
    # Position statistics
    # --------------------------------------------------

    position_history = team_position_histories.get(
        team_id
    )

    position_features = {
        level: 0.0
        for level in position_levels
    }

    if position_history is not None:

        dates = position_history["dates"]

        end_idx = bisect_left(
            dates, match_date
        )

        start_idx = max(
            0,
            end_idx - team_position_history_n
        )

        previous_positions = pd.DataFrame({
            "base_situation":
                position_history["base_situation"][
                    start_idx:end_idx
                ],
            "positions":
                position_history["positions"][
                    start_idx:end_idx
                ]
        })

        if not previous_positions.empty:

            position_means = (
                previous_positions
                .groupby("base_situation")["positions"]
                .mean()
            )

            for level in position_levels:

                if level in position_means.index:

                    position_features[level] = (
                        position_means[level]
                    )

    # --------------------------------------------------
    # Return features
    # --------------------------------------------------

    features = {
        "runner_at_3": runner_at_3,
        "pwt": pwt
    }

    features.update(position_features)

    return features

#%%
# ==================================================
# 6. Feature functions using precomputed data
# ==================================================

def get_batter_features(player_id, match_date):

    history = batter_histories.get(player_id, [])

    dates = [x[0] for x in history]

    # Only appearances strictly before current match
    end_idx = bisect_left(dates, match_date)

    previous_appearances = history[
        max(0, end_idx - batter_history_n):end_idx
    ]

    features = zero_features.copy()

    for _, game_id in previous_appearances:

        features += player_game_features.get(
            (game_id, player_id),
            zero_features
        )

    return features


def get_pitcher_features(player_id, match_date):

    history = pitcher_histories.get(player_id, [])

    dates = [x[0] for x in history]

    end_idx = bisect_left(dates, match_date)

    previous_appearances = history[
        max(0, end_idx - pitcher_history_n):end_idx
    ]

    features = zero_features.copy()

    for _, game_id, team_role in previous_appearances:

        opponent_role = (
            "away" if team_role == "home" else "home"
        )

        features += team_game_features.get(
            (game_id, opponent_role),
            zero_features
        )

    return features


# ==================================================
# 7. Construct datasets
# ==================================================
#%%

match_rows = []
batter_rows = []
pitcher_rows = []
team_rows = []
player_feature_rows = []

# Group lineups by match once
lineups_by_game = {
    game_id: group
    for game_id, group in starting_squads_df.groupby("game_id")
}

matches_sorted = matches_df.sort_values("date")


matches_sorted = matches_df.sort_values("date")

for game in tqdm(
    matches_sorted.itertuples(index=False),
    total=len(matches_sorted),
    desc="Processing matches",
    unit="match"
):

    game_id = game.game_id
    game_date = game.date

    lineups = lineups_by_game.get(
        game_id,
        pd.DataFrame()
    )

    # --------------------------------------------------
    # Player features, preserving batting order
    # --------------------------------------------------

    player_feature_row = {
        "game_id": game_id
    }

    for role in ["home", "away"]:

        lineup = lineups.loc[
            lineups["team_role"] == role
        ].copy()

        lineup = (
            lineup
            .dropna(subset=["player_id", "att_pos"])
            .sort_values("att_pos")
        )

        # Check that the lineup has exactly 12 players
        # and 12 unique batting positions
        if (
            lineup["att_pos"].duplicated().any() or
            lineup["player_id"].duplicated().any()
        ):
            raise ValueError(
                f"Duplicate players or batting positions "
                f"in {role} lineup, game {game_id}"
            )

        if len(lineup) > N_PLAYERS:
            raise ValueError(
                f"Too many players in {role} lineup, game {game_id}"
            )

        for position in range(1, N_PLAYERS + 1):

            if position in lineup["att_pos"].values:

                player_id = lineup.loc[
                    lineup["att_pos"] == position,
                    "player_id"
                ].iloc[0]

                features = get_player_features(
                    player_id,
                    game_date
                )

            else:

                features = np.full(
                    len(player_feature_cols),
                    np.nan
                )

            for feature, value in zip(
                player_feature_cols,
                features
            ):
                player_feature_row[
                    f"{role}_{feature}_{position}"
                ] = value

    # Append only after both teams have been processed
    player_feature_rows.append(player_feature_row)

    # --------------------------------------------------
    # Match information
    # --------------------------------------------------

    match_rows.append({
        "game_id": game_id,
        "home": game.home,
        "away": game.away,
        "date": game_date,
        "result": game.result
    })

    # --------------------------------------------------
    # Team features
    # --------------------------------------------------

    home_features = get_team_features(
        game.home,
        game_date
    )

    away_features = get_team_features(
        game.away,
        game_date
    )

    team_row = {
        "game_id": game_id,
        "home_id": game.home,
        "away_id": game.away
    }

    for name, value in home_features.items():
        team_row[f"home_{name}"] = value

    for name, value in away_features.items():
        team_row[f"away_{name}"] = value

    team_rows.append(team_row)

    # --------------------------------------------------
    # Batter and pitcher features
    # --------------------------------------------------

    for role in ["home", "away"]:

        if lineups.empty:
            continue

        lineup = lineups.loc[
            lineups["team_role"] == role
        ]

        # Batters
        for player_id in lineup["player_id"].dropna().unique():

            features = get_batter_features(
                player_id,
                game_date
            )

            row = {
                "game_id": game_id,
                "team": role,
                "player_id": player_id
            }

            row.update(
                dict(zip(feature_cols, features))
            )

            batter_rows.append(row)

        # Pitcher
        pitcher_ids = lineup.loc[
            lineup["def_pos"] == "L",
            "player_id"
        ].dropna().unique()

        if len(pitcher_ids) == 0:
            continue

        pitcher_id = pitcher_ids[0]

        features = get_pitcher_features(
            pitcher_id,
            game_date
        )

        row = {
            "game_id": game_id,
            "team": role,
            "player_id": pitcher_id
        }

        row.update(
            dict(zip(feature_cols, features))
        )

        pitcher_rows.append(row)



#%%
# ==================================================
# 8. Create output DataFrames
# ==================================================

matches_out = pd.DataFrame(match_rows)

batters_out = pd.DataFrame(
    batter_rows,
    columns=["game_id", "team", "player_id"] + feature_cols
)

pitchers_out = pd.DataFrame(
    pitcher_rows,
    columns=["game_id", "team", "player_id"] + feature_cols
)

teams_out = pd.DataFrame(team_rows)
# Check dimensions and duplicates
print("Shape:", teams_out.shape)
print("Duplicate matches:", teams_out["game_id"].duplicated().sum())

# Check missing values
print("\nMissing values:")
print(teams_out.isna().sum())

# Check feature summaries
print("\nFeature summaries:")
print(teams_out.drop(
    columns=["game_id", "home_id", "away_id"]
).describe())

# Check PWT ranges
print("\nPWT ranges:")
print(teams_out[["home_pwt", "away_pwt"]].agg(["min", "max"]))

# Check match correspondence
print("\nMatch counts:")
print("Matches:", len(matches_df))
print("Team features:", len(teams_out))
print("Unique game IDs:", teams_out["game_id"].nunique())

player_features_out = pd.DataFrame(
    player_feature_rows,
    columns=(
        ["game_id"] +
        home_player_cols +
        away_player_cols
    )
)

print("\nPlayer feature dimensions:")
print(player_features_out.shape)

print(
    "Duplicate matches:",
    player_features_out["game_id"].duplicated().sum()
)

print("\nMissing player features:")
print(
    player_features_out[
        home_player_cols + away_player_cols
    ].isna().sum().sum()
)

#%%
# ==================================================
# 9. Create model features
# ==================================================

# ==================================================
# 9. Create model features
# ==================================================

def create_model_features(df):

    df = df.copy()

    model_cols = []

    # Normalize each active hit-statistic group
    for stat in point_vars:

        stat_cols = [
            f"{stat}_{area}"
            for area in area_levels
        ]

        df[stat_cols] = (
            df[stat_cols]
            .div(
                df["n_hits"].replace(0, np.nan),
                axis=0
            )
            .fillna(0)
        )

        model_cols.extend(stat_cols)


    # Log-transform observation count
    if FEATURE_CONFIG["log_n_hits"]:

        df["log_n_hits"] = np.log1p(df["n_hits"])

        model_cols.append("log_n_hits")


    return df, model_cols


# Create separate model datasets
batters_model_out, model_feature_cols = (
    create_model_features(batters_out)
)

pitchers_model_out, _ = (
    create_model_features(pitchers_out)
)


#%%
# ==================================================
# 10. Validate
# ==================================================

print("\nDataset dimensions:")
print("Matches:", matches_out.shape)
print("Batters:", batters_out.shape)
print("Pitchers:", pitchers_out.shape)

print("\nModel input dimensions:")
print(
    "Batters:",
    batters_model_out[model_feature_cols].shape
)
print(
    "Pitchers:",
    pitchers_model_out[model_feature_cols].shape
)

print("\nOutcome distribution:")
print(matches_out["result"].value_counts(dropna=False))

print("\nBatter observation counts:")
print(batters_out["n_hits"].describe())

print("\nPitcher observation counts:")
print(pitchers_out["n_hits"].describe())

print("\nMissing model features:")
print(
    "Batters:",
    batters_model_out[model_feature_cols].isna().sum().sum()
)
print(
    "Pitchers:",
    pitchers_model_out[model_feature_cols].isna().sum().sum()
)


#%%
# ==================================================
# 11. Save datasets
# ==================================================

output_dir = os.path.join(
    base_path,
    "nn_data"
)

os.makedirs(output_dir, exist_ok=True)

# Original datasets (accumulated sector points)
matches_out.to_csv(
    os.path.join(output_dir, "matches.csv"),
    index=False
)

batters_out.to_csv(
    os.path.join(output_dir, "batters.csv"),
    index=False
)

pitchers_out.to_csv(
    os.path.join(output_dir, "pitchers.csv"),
    index=False
)

# Model datasets (sector rates + log observation count)
batters_model_out.to_csv(
    os.path.join(output_dir, "batters_model.csv"),
    index=False
)

pitchers_model_out.to_csv(
    os.path.join(output_dir, "pitchers_model.csv"),
    index=False
)

teams_out.to_csv(
    os.path.join(output_dir, "teams.csv"),
    index=False
)
player_features_out.to_csv(
    os.path.join(output_dir, "player_features.csv"),
    index=False
)

print("\nDatasets saved to:", output_dir)




