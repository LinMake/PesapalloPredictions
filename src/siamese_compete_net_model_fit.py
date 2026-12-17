#%%
# ==================================================
# 1. Imports and settings
# ==================================================

import os
import copy
import random

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import TensorDataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    log_loss,
    brier_score_loss
)

from tqdm.auto import tqdm


# Reproducibility
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# Training settings
BATCH_SIZE = 128
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
MAX_EPOCHS = 100
PATIENCE = 12

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", DEVICE)


#%%
# ==================================================
# 2. Load datasets
# ==================================================

base_path = (
    r"C:\Users\Marku\Documents\Yliopisto"
    r"\Ohjelmointi\OmatProjektit\Pesapallo\data\analysis"
)

data_path = os.path.join(base_path, "nn_data")

matches = pd.read_csv(
    os.path.join(data_path, "matches.csv")
)

batters = pd.read_csv(
    os.path.join(data_path, "batters_model.csv")
)

pitchers = pd.read_csv(
    os.path.join(data_path, "pitchers_model.csv")
)

teams = pd.read_csv(
    os.path.join(data_path, "teams.csv")
)

player_features = pd.read_csv(
    os.path.join(data_path, "player_features.csv")
)

player_features["game_id"] = (
    player_features["game_id"].astype(str)
)

matches["game_id"] = matches["game_id"].astype(str)
batters["game_id"] = batters["game_id"].astype(str)
pitchers["game_id"] = pitchers["game_id"].astype(str)
teams["game_id"] = teams["game_id"].astype(str)

# Convert dates
matches["date"] = pd.to_datetime(matches["date"], utc=True)

# Keep only matches from 2020 onwards
matches = matches[
    matches["date"].dt.year >= 2020
].copy()

# Keep only corresponding batter and pitcher observations
valid_game_ids = matches["game_id"].unique()

batters = batters[
    batters["game_id"].isin(valid_game_ids)
].copy()

pitchers = pitchers[
    pitchers["game_id"].isin(valid_game_ids)
].copy()

teams = teams[
    teams["game_id"].isin(valid_game_ids)
].copy()

player_features = player_features[
    player_features["game_id"].isin(valid_game_ids)
].copy()


print("Matches after filtering:", len(matches))
print("Batter observations:", len(batters))
print("Pitcher observations:", len(pitchers))

# Feature configuration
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


FEATURE_CONFIG = {
    "pointhits_4": True,
    "pointhits_3": True,
    "pointhits_2": True,
    "pointhits_1": True,
    "log_n_hits": True
}
PLAYER_FEATURE_CONFIG = {
    "batadv_succeeded_percentage": True,
    "batadv_caughts_percentage": True,
    "batadv_outs_percentage": True,

    "runpadv_succeeded_percentage": True,
    "runpadv_caughts_percentage": True,
    "runpadv_outs_percentage": True,

    "runtadv_succeeded_percentage": True,
    "runtadv_caughts_percentage": True,
    "runtadv_out_percentage": True
}

N_PLAYERS = 12


# Identify active feature groups
point_vars = [
    col for col, enabled in FEATURE_CONFIG.items()
    if enabled and col != "log_n_hits"
]


if not point_vars and not FEATURE_CONFIG["log_n_hits"]:
    raise ValueError("At least one feature must be enabled.")


# Construct feature column names
feature_cols = [
    f"{stat}_{area}"
    for stat in point_vars
    for area in area_levels
]
team_feature_cols = [
    "runner_at_3",
    "pwt",
    "000", "001", "010", "100",
    "101", "011", "110", "111"
]

home_team_cols = [
    f"home_{col}" for col in team_feature_cols
]

away_team_cols = [
    f"away_{col}" for col in team_feature_cols
]
# Active player features
player_feature_names = [
    name for name, enabled
    in PLAYER_FEATURE_CONFIG.items()
    if enabled
]

# Player feature columns for each batting position
home_player_cols = [
    f"home_{name}_{pos}"
    for pos in range(1, N_PLAYERS + 1)
    for name in player_feature_names
]

away_player_cols = [
    f"away_{name}_{pos}"
    for pos in range(1, N_PLAYERS + 1)
    for name in player_feature_names
]

assert player_features["game_id"].is_unique

assert set(home_player_cols + away_player_cols).issubset(
    player_features.columns
)

assert set(matches["game_id"]).issubset(
    set(player_features["game_id"])
)

player_features[
    home_player_cols + away_player_cols
] = player_features[
    home_player_cols + away_player_cols
].apply(pd.to_numeric, errors="coerce")
assert teams["game_id"].is_unique

assert set(home_team_cols + away_team_cols).issubset(
    teams.columns
)

assert set(matches["game_id"]).issubset(
    set(teams["game_id"])
)
teams[home_team_cols + away_team_cols] = (
    teams[home_team_cols + away_team_cols]
    .apply(pd.to_numeric, errors="coerce")
)

if FEATURE_CONFIG["log_n_hits"]:
    feature_cols.append("log_n_hits")


# Check that all requested features exist
for name, df in [
    ("Batters", batters),
    ("Pitchers", pitchers)
]:

    missing_cols = [
        col for col in feature_cols
        if col not in df.columns
    ]

    if missing_cols:
        raise ValueError(
            f"{name} dataset is missing features: {missing_cols}"
        )


print("\nActive model features:")
print(feature_cols)
print("Number of input features:", len(feature_cols))


# Prepare identifiers and dates
matches["game_id"] = matches["game_id"].astype(str)
batters["game_id"] = batters["game_id"].astype(str)
pitchers["game_id"] = pitchers["game_id"].astype(str)

matches["date"] = pd.to_datetime(matches["date"])

batters["team"] = batters["team"].str.lower().str.strip()
pitchers["team"] = pitchers["team"].str.lower().str.strip()

matches["result"] = pd.to_numeric(
    matches["result"],
    errors="raise"
).astype(int)


# Validate input data
for df in [batters, pitchers]:
    df[feature_cols] = df[feature_cols].apply(
        pd.to_numeric,
        errors="raise"
    )

    if df[feature_cols].isna().any().any():
        raise ValueError("Missing model features detected.")

if not set(matches["result"].unique()).issubset({0, 1}):
    raise ValueError("Result must contain only 0 and 1.")


print("\nLoaded datasets:")
print("Matches:", matches.shape)
print("Batters:", batters.shape)
print("Pitchers:", pitchers.shape)


#%%
# ==================================================
# 3. Prepare match-level tensors
# ==================================================

# Group players by match and team
batter_groups = {
    key: group[feature_cols].to_numpy(dtype=np.float32)
    for key, group in batters.groupby(["game_id", "team"])
}

pitcher_groups = {
    key: group[feature_cols].to_numpy(dtype=np.float32)
    for key, group in pitchers.groupby(["game_id", "team"])
}


def build_match_arrays(matches_df):

    n_matches = len(matches_df)

    # Find maximum number of batters per team
    max_batters = 0

    for game_id in matches_df["game_id"]:

        for team in ["home", "away"]:

            group = batter_groups.get((game_id, team))

            if group is None or len(group) == 0:
                raise ValueError(
                    "Missing batters: {} {}".format(game_id, team)
                )

            max_batters = max(
                max_batters,
                len(group)
            )

    # Allocate arrays
    X_home_batters = np.zeros(
        (n_matches, max_batters, len(feature_cols)),
        dtype=np.float32
    )

    X_away_batters = np.zeros_like(X_home_batters)

    X_home_pitcher = np.zeros(
        (n_matches, len(feature_cols)),
        dtype=np.float32
    )

    X_away_pitcher = np.zeros_like(X_home_pitcher)

    home_mask = np.zeros(
        (n_matches, max_batters),
        dtype=np.float32
    )

    away_mask = np.zeros_like(home_mask)

    y = matches_df["result"].to_numpy(dtype=np.float32)

    # Fill arrays
    for i, game_id in enumerate(matches_df["game_id"]):

        home_batters = batter_groups[(game_id, "home")]
        away_batters = batter_groups[(game_id, "away")]

        home_pitchers = pitcher_groups.get((game_id, "home"))
        away_pitchers = pitcher_groups.get((game_id, "away"))

        if home_pitchers is None or len(home_pitchers) != 1:
            raise ValueError(
                "Expected one home pitcher in match {}".format(game_id)
            )

        if away_pitchers is None or len(away_pitchers) != 1:
            raise ValueError(
                "Expected one away pitcher in match {}".format(game_id)
            )

        # Batter features
        n_home = len(home_batters)
        n_away = len(away_batters)

        X_home_batters[i, :n_home] = home_batters
        X_away_batters[i, :n_away] = away_batters

        home_mask[i, :n_home] = 1
        away_mask[i, :n_away] = 1

        # Pitcher features
        X_home_pitcher[i] = home_pitchers[0]
        X_away_pitcher[i] = away_pitchers[0]

    return (
        X_home_batters,
        X_away_batters,
        X_home_pitcher,
        X_away_pitcher,
        home_mask,
        away_mask,
        y
    )


# Sort matches chronologically
matches = matches.sort_values(
    "date"
).reset_index(drop=True)

# Merge existing team features
matches = matches.merge(
    teams[["game_id"] + home_team_cols + away_team_cols],
    on="game_id",
    how="left",
    validate="one_to_one"
)

# Merge individual player features
matches = matches.merge(
    player_features[
        ["game_id"] + home_player_cols + away_player_cols
    ],
    on="game_id",
    how="left",
    validate="one_to_one"
)

# Construct home team input
X_home_team = matches[
    home_team_cols + home_player_cols
].to_numpy(dtype=np.float32)

# Construct away team input
X_away_team = matches[
    away_team_cols + away_player_cols
].to_numpy(dtype=np.float32)

print("Home team features:", X_home_team.shape)
print("Away team features:", X_away_team.shape)
print("Total team input features:", X_home_team.shape[1])

(
    X_home_batters,
    X_away_batters,
    X_home_pitcher,
    X_away_pitcher,
    home_mask,
    away_mask,
    y
) = build_match_arrays(matches)

assert X_home_team.shape[1] == (
    len(team_feature_cols) + len(home_player_cols)
)

assert X_away_team.shape[1] == (
    len(team_feature_cols) + len(away_player_cols)
)

assert X_home_team.shape[1] == X_away_team.shape[1]

assert np.isfinite(X_home_team).any()
assert np.isfinite(X_away_team).any()


print("\nMatch tensor dimensions:")
print("Home batters:", X_home_batters.shape)
print("Away batters:", X_away_batters.shape)
print("Home pitchers:", X_home_pitcher.shape)
print("Away pitchers:", X_away_pitcher.shape)


#%%
# ==================================================
# 4. Chronological train / validation / test split
# ==================================================

unique_dates = np.sort(
    matches["date"].dropna().unique()
)

n_dates = len(unique_dates)

train_end = int(n_dates * 0.70)
val_end = int(n_dates * 0.85)

if train_end < 1 or val_end <= train_end or val_end >= n_dates:
    raise ValueError("Not enough unique dates for the split.")

train_dates = unique_dates[:train_end]
val_dates = unique_dates[train_end:val_end]
test_dates = unique_dates[val_end:]

train_idx = np.where(
    matches["date"].isin(train_dates)
)[0]

val_idx = np.where(
    matches["date"].isin(val_dates)
)[0]

test_idx = np.where(
    matches["date"].isin(test_dates)
)[0]


print("\nData split:")
print("Training matches:", len(train_idx))
print("Validation matches:", len(val_idx))
print("Test matches:", len(test_idx))

print(
    "Training period:",
    matches.iloc[train_idx]["date"].min(),
    "-",
    matches.iloc[train_idx]["date"].max()
)

print(
    "Validation period:",
    matches.iloc[val_idx]["date"].min(),
    "-",
    matches.iloc[val_idx]["date"].max()
)

print(
    "Test period:",
    matches.iloc[test_idx]["date"].min(),
    "-",
    matches.iloc[test_idx]["date"].max()
)


#%%
# ==================================================
# 5. Standardize features using training data only
# ==================================================

train_game_ids = set(
    matches.iloc[train_idx]["game_id"]
)


def get_scaler(df):

    train_rows = df.loc[
        df["game_id"].isin(train_game_ids),
        feature_cols
    ]

    mean = train_rows.mean().to_numpy(dtype=np.float32)
    std = train_rows.std(ddof=0).to_numpy(dtype=np.float32)

    # Avoid division by zero
    std[std < 1e-6] = 1.0

    return mean, std


batter_mean, batter_std = get_scaler(batters)
pitcher_mean, pitcher_std = get_scaler(pitchers)

# Team scaler: use both teams from training matches
# Team scaler: use both teams from training matches
X_team_train = np.concatenate(
    [
        X_home_team[train_idx],
        X_away_team[train_idx]
    ],
    axis=0
)

# Impute missing values using training medians
team_median = np.nanmedian(
    X_team_train,
    axis=0
)

# Handle features entirely missing in training data
team_median = np.where(
    np.isnan(team_median),
    0.0,
    team_median
)

X_home_team = np.where(
    np.isnan(X_home_team),
    team_median,
    X_home_team
)

X_away_team = np.where(
    np.isnan(X_away_team),
    team_median,
    X_away_team
)

# Calculate shared scaling parameters
X_team_train = np.concatenate(
    [
        X_home_team[train_idx],
        X_away_team[train_idx]
    ],
    axis=0
)

team_mean = X_team_train.mean(axis=0)
team_std = X_team_train.std(axis=0)

team_std[team_std < 1e-6] = 1.0

# Standardization function
def standardize(X, mean, std):

    return (
        (X - mean) / std
    ).astype(np.float32)


# Standardize team inputs
X_home_team = standardize(
    X_home_team,
    team_mean,
    team_std
)

X_away_team = standardize(
    X_away_team,
    team_mean,
    team_std
)

# Calculate shared scaling parameters
X_team_train = np.concatenate(
    [
        X_home_team[train_idx],
        X_away_team[train_idx]
    ],
    axis=0
)

team_mean = X_team_train.mean(axis=0)
team_std = X_team_train.std(axis=0)

team_std[team_std < 1e-6] = 1.0

def standardize(X, mean, std):

    return (
        (X - mean) / std
    ).astype(np.float32)

X_home_team = standardize(
    X_home_team,
    team_mean,
    team_std
)

X_away_team = standardize(
    X_away_team,
    team_mean,
    team_std
)





X_home_batters = standardize(
    X_home_batters,
    batter_mean,
    batter_std
)

X_away_batters = standardize(
    X_away_batters,
    batter_mean,
    batter_std
)

X_home_pitcher = standardize(
    X_home_pitcher,
    pitcher_mean,
    pitcher_std
)

X_away_pitcher = standardize(
    X_away_pitcher,
    pitcher_mean,
    pitcher_std
)


#%%
# ==================================================
# 6. Convert arrays to PyTorch tensors
# ==================================================

all_tensors = [
    torch.tensor(X_home_batters, dtype=torch.float32),
    torch.tensor(X_away_batters, dtype=torch.float32),
    torch.tensor(X_home_pitcher, dtype=torch.float32),
    torch.tensor(X_away_pitcher, dtype=torch.float32),
    torch.tensor(X_home_team, dtype=torch.float32),
    torch.tensor(X_away_team, dtype=torch.float32),
    torch.tensor(home_mask, dtype=torch.float32),
    torch.tensor(away_mask, dtype=torch.float32),
    torch.tensor(y, dtype=torch.float32)
]


def create_dataset(indices):

    return TensorDataset(
        *[tensor[indices] for tensor in all_tensors]
    )


train_dataset = create_dataset(train_idx)
val_dataset = create_dataset(val_idx)
test_dataset = create_dataset(test_idx)


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)


#%%
# ==================================================
# 7. Siamese neural network
# ==================================================

class SiamesePesapallo(nn.Module):

    def __init__(self, input_dim):

        super().__init__()

        # Shared batter encoder
        self.batter_encoder = nn.Sequential(

            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.15),

            nn.Linear(64, 32),
            nn.ReLU()
        )

        # Shared pitcher encoder
        self.pitcher_encoder = nn.Sequential(

            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.15),

            nn.Linear(64, 32),
            nn.ReLU()
        )

        # Shared team encoder
        self.team_encoder = nn.Sequential(

            nn.Linear(len(team_feature_cols) + len(home_player_cols), 64),
            nn.ReLU(),
            nn.Dropout(0.15),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 16),
            nn.ReLU()
        )

        # Shared batter-pitcher matchup network
        self.matchup_network = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 32),
            nn.ReLU()
        )

        self.classifier = nn.Sequential(
            nn.Linear(192, 64),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )


    def attack_representation(
        self,
        batters,
        pitcher,
        mask
    ):

        # Encode individual batters
        batter_embeddings = self.batter_encoder(batters)

        # Encode pitcher
        pitcher_embedding = self.pitcher_encoder(pitcher)

        # Repeat pitcher embedding for each batter
        pitcher_embedding = pitcher_embedding.unsqueeze(1)

        pitcher_embedding = pitcher_embedding.expand(
            -1,
            batters.size(1),
            -1
        )

        # Matchup features
        matchup_features = torch.cat(
            [
                batter_embeddings,
                pitcher_embedding,
                batter_embeddings * pitcher_embedding,
                torch.abs(batter_embeddings - pitcher_embedding)
            ],
            dim=2
        )

        # Evaluate individual matchups
        matchup_embeddings = self.matchup_network(
            matchup_features
        )

        # Mask padded batters
        mask = mask.unsqueeze(2)

        matchup_embeddings = matchup_embeddings * mask

        # Mean aggregation across batters
        attack = matchup_embeddings.sum(dim=1)

        attack = attack / mask.sum(dim=1).clamp(min=1)

        return attack


    def forward(
        self,
        home_batters,
        away_batters,
        home_pitcher,
        away_pitcher,
        home_team,
        away_team,
        home_mask,
        away_mask
    ):

        # Home batters vs away pitcher
        home_attack = self.attack_representation(
            home_batters,
            away_pitcher,
            home_mask
        )

        # Away batters vs home pitcher
        away_attack = self.attack_representation(
            away_batters,
            home_pitcher,
            away_mask
        )

        # Compare attacks
        difference = home_attack - away_attack
        absolute_difference = torch.abs(difference)

        attack_combined = torch.cat(
            [
                home_attack,
                away_attack,
                difference,
                absolute_difference
            ],
            dim=1
        )

        # Encode both teams using shared weights
        home_team_embedding = self.team_encoder(home_team)
        away_team_embedding = self.team_encoder(away_team)

        # Compare team representations
        team_difference = (
            home_team_embedding - away_team_embedding
        )

        team_absolute_difference = torch.abs(
            team_difference
        )

        team_combined = torch.cat(
            [
                home_team_embedding,
                away_team_embedding,
                team_difference,
                team_absolute_difference
            ],
            dim=1
        )

        # Combine attack and team representations
        combined = torch.cat(
            [
                attack_combined,
                team_combined
            ],
            dim=1
        )

        return self.classifier(combined).squeeze(1)


model = SiamesePesapallo(
    input_dim=len(feature_cols)
).to(DEVICE)

print("\nModel:")
print(model)


#%%
# ==================================================
# 8. Evaluation function
# ==================================================

def evaluate(model, dataset):

    model.eval()

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    predictions = []
    actual = []

    with torch.no_grad():

        for batch in loader:

            (
                home_b,
                away_b,
                home_p,
                away_p,
                home_t,
                away_t,
                home_m,
                away_m,
                target
            ) = [x.to(DEVICE) for x in batch]

            logits = model(
                home_b,
                away_b,
                home_p,
                away_p,
                home_t,
                away_t,
                home_m,
                away_m
            )

            probabilities = torch.sigmoid(logits)

            predictions.extend(
                probabilities.cpu().numpy()
            )

            actual.extend(
                target.cpu().numpy()
            )

    predictions = np.array(predictions)
    actual = np.array(actual)

    loss = log_loss(
        actual,
        predictions,
        labels=[0, 1]
    )

    accuracy = accuracy_score(
        actual,
        predictions >= 0.5
    )

    auc = roc_auc_score(
        actual,
        predictions
    )

    brier = brier_score_loss(
        actual,
        predictions
    )

    return {
        "loss": loss,
        "accuracy": accuracy,
        "auc": auc,
        "brier": brier,
        "predictions": predictions,
        "actual": actual
    }


#%%
# ==================================================
# 9. Train model
# ==================================================

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

best_val_loss = float("inf")
best_model_state = None
epochs_without_improvement = 0

history = []

print("\nStarting training...")
print("Home team tensor:", X_home_team.shape)
print("Away team tensor:", X_away_team.shape)
print("Team features:", len(team_feature_cols))
print("Player features per position:", len(player_feature_names))
print("Player positions:", N_PLAYERS)
print("Player features per team:", len(home_player_cols))
print("Total team input:", X_home_team.shape[1])
print("Classifier input:", 192)

for epoch in tqdm(
    range(1, MAX_EPOCHS + 1),
    desc="Training"
):

    model.train()

    train_losses = []

    for batch in train_loader:

        (
            home_b,
            away_b,
            home_p,
            away_p,
            home_t,
            away_t,
            home_m,
            away_m,
            target
        ) = [x.to(DEVICE) for x in batch]

        optimizer.zero_grad()

        logits = model(
            home_b,
            away_b,
            home_p,
            away_p,
            home_t,
            away_t,
            home_m,
            away_m
        )

        loss = criterion(
            logits,
            target
        )

        loss.backward()

        optimizer.step()

        train_losses.append(loss.item())


    # Validation
    val_metrics = evaluate(
        model,
        val_dataset
    )

    train_loss = np.mean(train_losses)

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": val_metrics["loss"],
        "val_auc": val_metrics["auc"]
    })


    # Early stopping
    if val_metrics["loss"] < best_val_loss - 1e-5:

        best_val_loss = val_metrics["loss"]

        best_model_state = copy.deepcopy(
            model.state_dict()
        )

        epochs_without_improvement = 0

    else:

        epochs_without_improvement += 1


    if epoch == 1 or epoch % 5 == 0:

        print(
            "\nEpoch {} | Train loss: {:.4f} | "
            "Val loss: {:.4f} | Val AUC: {:.4f}".format(
                epoch,
                train_loss,
                val_metrics["loss"],
                val_metrics["auc"]
            )
        )


    if epochs_without_improvement >= PATIENCE:

        print("\nEarly stopping at epoch:", epoch)

        break


# Restore best model
if best_model_state is None:
    raise RuntimeError("Training did not produce a valid model.")

model.load_state_dict(best_model_state)


#%%
# ==================================================
# 10. Final test evaluation
# ==================================================

test_metrics = evaluate(
    model,
    test_dataset
)

print("\nFinal test results:")
print("Accuracy:", round(test_metrics["accuracy"], 4))
print("ROC-AUC:", round(test_metrics["auc"], 4))
print("Log loss:", round(test_metrics["loss"], 4))
print("Brier score:", round(test_metrics["brier"], 4))


#%%
# ==================================================
# 11. Save model and predictions
# ==================================================

model_path = os.path.join(
    data_path,
    "siamese_pesapallo.pt"
)

torch.save(
    {
        "model_state_dict": model.state_dict(),

        # Batter and pitcher preprocessing
        "batter_mean": batter_mean,
        "batter_std": batter_std,
        "pitcher_mean": pitcher_mean,
        "pitcher_std": pitcher_std,
        "feature_cols": feature_cols,
        "feature_config": FEATURE_CONFIG,

        # Team and player preprocessing
        "team_mean": team_mean,
        "team_std": team_std,
        "team_median": team_median,
        "team_feature_cols": team_feature_cols,

        "player_feature_config": PLAYER_FEATURE_CONFIG,
        "player_feature_names": player_feature_names,
        "home_player_cols": home_player_cols,
        "away_player_cols": away_player_cols,
        "n_players": N_PLAYERS
    },
    model_path
)


# Save training history
history_df = pd.DataFrame(history)

history_df.to_csv(
    os.path.join(data_path, "training_history.csv"),
    index=False
)


# Save test predictions
test_predictions = matches.iloc[test_idx][
    ["game_id", "date", "home", "away", "result"]
].copy()

test_predictions["predicted_home_win"] = (
    test_metrics["predictions"]
)

test_predictions["predicted_result"] = (
    test_predictions["predicted_home_win"] >= 0.5
).astype(int)

test_predictions.to_csv(
    os.path.join(data_path, "test_predictions.csv"),
    index=False
)


print("\nSaved model to:", model_path)
print("Saved training history and test predictions.")


# %%
