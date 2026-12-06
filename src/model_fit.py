import copy
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (
    accuracy_score, roc_auc_score, log_loss, brier_score_loss
)

# ==================================================
# Settings
# ==================================================

BATCH_SIZE = 128
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
MAX_EPOCHS = 100
PATIENCE = 12

# Chronological split by unique match date (all years are used):
#   train      : first 70% of dates
#   validation : next 15% of dates
#   test       : last 15% of dates
TRAIN_FRAC, VAL_FRAC = 0.70, 0.85

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

from config import (
    N_PLAYERS, AREA_LEVELS, FEATURE_CONFIG, point_vars, player_feature_cols,
)

TEAM_FEATURE_COLS = [
    "runner_at_3", "pwt",
    "000", "001", "010", "100", "101", "011", "110", "111",
]

FEATURE_COLS = [f"{s}_{a}" for s in point_vars for a in AREA_LEVELS]
if FEATURE_CONFIG["log_n_hits"]:
    FEATURE_COLS.append("log_n_hits")

PLAYER_FEATURE_NAMES = list(player_feature_cols)
HOME_TEAM_COLS = [f"home_{c}" for c in TEAM_FEATURE_COLS]
AWAY_TEAM_COLS = [f"away_{c}" for c in TEAM_FEATURE_COLS]
HOME_PLAYER_COLS = [
    f"home_{n}_{p}" for p in range(1, N_PLAYERS + 1) for n in PLAYER_FEATURE_NAMES
]
AWAY_PLAYER_COLS = [
    f"away_{n}_{p}" for p in range(1, N_PLAYERS + 1) for n in PLAYER_FEATURE_NAMES
]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==================================================
# Step 1: turn the datasets from build_datasets() into tensors
# ==================================================

def prepare_inputs(data, test_year=None, start_year=None):
    """Convert the dict returned by build_datasets() into train / val / test
    PyTorch datasets. Scalers and imputation use training data only.
    With test_year, hold out that Finnish calendar year and use the first
    85% of earlier unique timestamps for training."""

    matches = data["matches"].copy()
    batters = data["batters_model"].copy()
    pitchers = data["pitchers_model"].copy()
    teams = data["teams"].copy()
    player_features = data["player_features"].copy()

    for df in [matches, batters, pitchers, teams, player_features]:
        df["game_id"] = df["game_id"].astype(str)

    matches["date"] = pd.to_datetime(matches["date"], utc=True)
    match_year = matches["date"].dt.tz_convert("Europe/Helsinki").dt.year
    if start_year is not None:
        matches = matches.loc[match_year >= start_year].copy()
    if test_year is not None:
        matches = matches.loc[match_year <= test_year].copy()
    valid_ids = set(matches["game_id"])

    batters = batters[batters["game_id"].isin(valid_ids)].copy()
    pitchers = pitchers[pitchers["game_id"].isin(valid_ids)].copy()
    teams = teams[teams["game_id"].isin(valid_ids)].copy()
    player_features = player_features[player_features["game_id"].isin(valid_ids)].copy()

    # Checks
    assert teams["game_id"].is_unique and player_features["game_id"].is_unique
    assert set(HOME_TEAM_COLS + AWAY_TEAM_COLS).issubset(teams.columns)
    assert set(HOME_PLAYER_COLS + AWAY_PLAYER_COLS).issubset(player_features.columns)
    for name, df in [("Batters", batters), ("Pitchers", pitchers)]:
        missing = [c for c in FEATURE_COLS if c not in df.columns]
        if missing:
            raise ValueError(f"{name} dataset is missing features: {missing}")
        df[FEATURE_COLS] = df[FEATURE_COLS].apply(pd.to_numeric, errors="raise")
        if df[FEATURE_COLS].isna().any().any():
            raise ValueError("Missing model features detected.")

    teams[HOME_TEAM_COLS + AWAY_TEAM_COLS] = (
        teams[HOME_TEAM_COLS + AWAY_TEAM_COLS].apply(pd.to_numeric, errors="coerce")
    )
    player_features[HOME_PLAYER_COLS + AWAY_PLAYER_COLS] = (
        player_features[HOME_PLAYER_COLS + AWAY_PLAYER_COLS]
        .apply(pd.to_numeric, errors="coerce")
    )

    batters["team"] = batters["team"].str.lower().str.strip()
    pitchers["team"] = pitchers["team"].str.lower().str.strip()
    matches["result"] = pd.to_numeric(matches["result"], errors="raise").astype(int)
    if not set(matches["result"].unique()).issubset({0, 1}):
        raise ValueError("Result must contain only 0 and 1.")

    # Match-level arrays
    batter_groups = {
        k: g[FEATURE_COLS].to_numpy(dtype=np.float32)
        for k, g in batters.groupby(["game_id", "team"])
    }
    pitcher_groups = {
        k: g[FEATURE_COLS].to_numpy(dtype=np.float32)
        for k, g in pitchers.groupby(["game_id", "team"])
    }

    matches = matches.sort_values("date").reset_index(drop=True)
    matches = matches.merge(
        teams[["game_id"] + HOME_TEAM_COLS + AWAY_TEAM_COLS],
        on="game_id", how="left", validate="one_to_one",
    )
    matches = matches.merge(
        player_features[["game_id"] + HOME_PLAYER_COLS + AWAY_PLAYER_COLS],
        on="game_id", how="left", validate="one_to_one",
    )

    X_home_team = matches[HOME_TEAM_COLS + HOME_PLAYER_COLS].to_numpy(dtype=np.float32)
    X_away_team = matches[AWAY_TEAM_COLS + AWAY_PLAYER_COLS].to_numpy(dtype=np.float32)

    n = len(matches)
    n_feat = len(FEATURE_COLS)
    max_batters = 0
    for gid in matches["game_id"]:
        for team in ["home", "away"]:
            g = batter_groups.get((gid, team))
            if g is None or len(g) == 0:
                raise ValueError(f"Missing batters: {gid} {team}")
            max_batters = max(max_batters, len(g))

    X_hb = np.zeros((n, max_batters, n_feat), dtype=np.float32)
    X_ab = np.zeros_like(X_hb)
    X_hp = np.zeros((n, n_feat), dtype=np.float32)
    X_ap = np.zeros_like(X_hp)
    home_mask = np.zeros((n, max_batters), dtype=np.float32)
    away_mask = np.zeros_like(home_mask)
    y = matches["result"].to_numpy(dtype=np.float32)

    for i, gid in enumerate(matches["game_id"]):
        hb, ab = batter_groups[(gid, "home")], batter_groups[(gid, "away")]
        hp, ap = pitcher_groups.get((gid, "home")), pitcher_groups.get((gid, "away"))
        if hp is None or len(hp) != 1:
            raise ValueError(f"Expected one home pitcher in match {gid}")
        if ap is None or len(ap) != 1:
            raise ValueError(f"Expected one away pitcher in match {gid}")
        X_hb[i, :len(hb)] = hb
        X_ab[i, :len(ab)] = ab
        home_mask[i, :len(hb)] = 1
        away_mask[i, :len(ab)] = 1
        X_hp[i], X_ap[i] = hp[0], ap[0]

    # Chronological split by unique dates
    if test_year is None:
        unique_dates = np.sort(matches["date"].dropna().unique())
        train_end = int(len(unique_dates) * TRAIN_FRAC)
        val_end = int(len(unique_dates) * VAL_FRAC)
        train_dates = unique_dates[:train_end]
        val_dates = unique_dates[train_end:val_end]
        is_test = matches["date"].isin(unique_dates[val_end:])
    else:
        match_year = matches["date"].dt.tz_convert("Europe/Helsinki").dt.year
        is_test = match_year == test_year
        prior_dates = np.sort(matches.loc[~is_test, "date"].dropna().unique())
        train_end = int(len(prior_dates) * VAL_FRAC)
        train_dates = prior_dates[:train_end]
        val_dates = prior_dates[train_end:]

    train_idx = np.flatnonzero(matches["date"].isin(train_dates))
    val_idx = np.flatnonzero(matches["date"].isin(val_dates))
    test_idx = np.flatnonzero(is_test)
    if min(len(train_idx), len(val_idx), len(test_idx)) == 0:
        raise ValueError("Train, validation, and test splits must all contain matches.")

    # Batter / pitcher scalers (training matches only)
    train_ids = set(matches.iloc[train_idx]["game_id"])

    def get_scaler(df):
        rows = df.loc[df["game_id"].isin(train_ids), FEATURE_COLS]
        mean = rows.mean().to_numpy(dtype=np.float32)
        std = rows.std(ddof=0).to_numpy(dtype=np.float32)
        std[std < 1e-6] = 1.0
        return mean, std

    b_mean, b_std = get_scaler(batters)
    p_mean, p_std = get_scaler(pitchers)

    # Team inputs: impute with training median, then standardise (once)
    X_team_train = np.concatenate([
        X_home_team[train_idx],
        X_away_team[train_idx]
    ])

    # Identify features with no observed training values
    all_nan = np.all(np.isnan(X_team_train), axis=0)

    team_input_cols = HOME_TEAM_COLS + HOME_PLAYER_COLS

    print("\nAll-NaN team input features:")
    for col in np.array(team_input_cols)[all_nan]:
        print(col)

    # Show missingness for all team input features
    missing_pct = np.mean(np.isnan(X_team_train), axis=0) * 100

    missing_df = pd.DataFrame({
        "feature": team_input_cols,
        "missing_pct": missing_pct
    }).sort_values("missing_pct", ascending=False)

    print("\nFeatures with most missing values:")
    print(missing_df.head(25).to_string(index=False))

    team_median = np.zeros(X_team_train.shape[1], dtype=np.float32)
    team_median[~all_nan] = np.nanmedian(X_team_train[:, ~all_nan], axis=0)
    X_home_team[:, all_nan] = 0.0
    X_away_team[:, all_nan] = 0.0
    X_home_team = np.where(np.isnan(X_home_team), team_median, X_home_team)
    X_away_team = np.where(np.isnan(X_away_team), team_median, X_away_team)

    X_team_train = np.concatenate([X_home_team[train_idx], X_away_team[train_idx]])
    t_mean, t_std = X_team_train.mean(axis=0), X_team_train.std(axis=0)
    t_std[t_std < 1e-6] = 1.0

    def standardize(X, mean, std):
        return ((X - mean) / std).astype(np.float32)

    tensors = [
        standardize(X_hb, b_mean, b_std),
        standardize(X_ab, b_mean, b_std),
        standardize(X_hp, p_mean, p_std),
        standardize(X_ap, p_mean, p_std),
        standardize(X_home_team, t_mean, t_std),
        standardize(X_away_team, t_mean, t_std),
        home_mask, away_mask, y,
    ]
    tensors = [torch.tensor(t, dtype=torch.float32) for t in tensors]

    def make_ds(idx):
        return TensorDataset(*[t[idx] for t in tensors])

    return {
        "train": make_ds(train_idx),
        "val": make_ds(val_idx),
        "test": make_ds(test_idx),
        "train_matches": matches.iloc[train_idx].reset_index(drop=True),
        "val_matches": matches.iloc[val_idx].reset_index(drop=True),
        "test_matches": matches.iloc[test_idx].reset_index(drop=True),
        "input_dim": len(FEATURE_COLS),
        "team_input_dim": X_home_team.shape[1],
        "n_train": len(train_idx), "n_val": len(val_idx), "n_test": len(test_idx),
    }


# ==================================================
# Step 2: model
# ==================================================

class SiamesePesapallo(nn.Module):

    def __init__(self, input_dim, team_input_dim):
        super().__init__()
        self.batter_encoder = nn.Sequential(
            nn.Linear(input_dim, 64), nn.ReLU(), nn.Dropout(0.15),
            nn.Linear(64, 32), nn.ReLU(),
        )
        self.pitcher_encoder = nn.Sequential(
            nn.Linear(input_dim, 64), nn.ReLU(), nn.Dropout(0.15),
            nn.Linear(64, 32), nn.ReLU(),
        )
        self.team_encoder = nn.Sequential(
            nn.Linear(team_input_dim, 64), nn.ReLU(), nn.Dropout(0.15),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 16), nn.ReLU(),
        )
        self.matchup_network = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.15),
            nn.Linear(64, 32), nn.ReLU(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(192, 64), nn.ReLU(), nn.Dropout(0.20),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1),
        )

    def attack_representation(self, batters, pitcher, mask):
        b = self.batter_encoder(batters)
        p = self.pitcher_encoder(pitcher).unsqueeze(1).expand(-1, batters.size(1), -1)
        matchup = self.matchup_network(
            torch.cat([b, p, b * p, torch.abs(b - p)], dim=2)
        )
        mask = mask.unsqueeze(2)
        matchup = matchup * mask
        return matchup.sum(dim=1) / mask.sum(dim=1).clamp(min=1)

    def forward(self, home_b, away_b, home_p, away_p, home_t, away_t, home_m, away_m):
        home_attack = self.attack_representation(home_b, away_p, home_m)
        away_attack = self.attack_representation(away_b, home_p, away_m)
        diff = home_attack - away_attack
        attack = torch.cat([home_attack, away_attack, diff, torch.abs(diff)], dim=1)

        ht, at = self.team_encoder(home_t), self.team_encoder(away_t)
        tdiff = ht - at
        team = torch.cat([ht, at, tdiff, torch.abs(tdiff)], dim=1)

        return self.classifier(torch.cat([attack, team], dim=1)).squeeze(1)


# ==================================================
# Step 3: evaluation and training
# ==================================================

def evaluate(model, dataset):
    model.eval()
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    preds, actual = [], []
    with torch.no_grad():
        for batch in loader:
            *inputs, target = [x.to(DEVICE) for x in batch]
            preds.extend(torch.sigmoid(model(*inputs)).cpu().numpy())
            actual.extend(target.cpu().numpy())
    preds, actual = np.array(preds), np.array(actual)
    return {
        "loss": log_loss(actual, preds, labels=[0, 1]),
        "accuracy": accuracy_score(actual, preds >= 0.5),
        "auc": roc_auc_score(actual, preds),
        "brier": brier_score_loss(actual, preds),
        "predictions": preds,
        "actual": actual,
    }


def fit_model(inputs, seed=42, verbose=False, evaluate_test=True):
    """Train one model on the output of prepare_inputs().

    Early stopping and model selection use the validation set. Test metrics
    are returned for reporting only and should not be used to choose settings.
    """
    set_seed(seed)
    model = SiamesePesapallo(inputs["input_dim"], inputs["team_input_dim"]).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    train_loader = DataLoader(inputs["train"], batch_size=BATCH_SIZE, shuffle=True)

    best_val_loss, best_state, best_epoch, wait = float("inf"), None, 0, 0
    history = []

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        losses = []
        for batch in train_loader:
            *x, target = [t.to(DEVICE) for t in batch]
            optimizer.zero_grad()
            loss = criterion(model(*x), target)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        val = evaluate(model, inputs["val"])
        history.append({
            "epoch": epoch, "train_loss": np.mean(losses),
            "val_loss": val["loss"], "val_auc": val["auc"],
        })

        if val["loss"] < best_val_loss - 1e-5:
            best_val_loss, best_epoch, wait = val["loss"], epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1

        if verbose and (epoch == 1 or epoch % 5 == 0):
            print(f"Epoch {epoch} | train {np.mean(losses):.4f} | "
                  f"val {val['loss']:.4f} | AUC {val['auc']:.4f}")
        if wait >= PATIENCE:
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid model.")
    model.load_state_dict(best_state)

    val = evaluate(model, inputs["val"])
    test = evaluate(model, inputs["test"]) if evaluate_test else None
    return {
        "model": model,
        "best_epoch": best_epoch,
        "val": val,
        "test": test,
        "history": pd.DataFrame(history),
    }
