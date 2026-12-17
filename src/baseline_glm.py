#%%
# import os

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import (
    accuracy_score, roc_auc_score, log_loss, brier_score_loss
)

from data_construction import prepare_data, build_datasets, POSITION_LEVELS, BASE_PATH
from model_fit import TRAIN_FRAC, VAL_FRAC   # same split as the neural network

# ==================================================
# Feature sets
# ==================================================

POS_DIFF = [f"pos_diff_{p}" for p in POSITION_LEVELS]

FEATURE_SETS = {
    "pwt_diff": ["pwt_diff"],
    "pwt_diff + position_diff": ["pwt_diff"] + POS_DIFF,
}


# ==================================================
# Data and split (identical to model_fit.prepare_inputs)
# ==================================================
#%%
def make_frame(data):
    m = data["matches"][["game_id", "date", "result"]].copy()
    t = data["teams"].copy()
    m["game_id"] = m["game_id"].astype(str)
    t["game_id"] = t["game_id"].astype(str)

    m["date"] = pd.to_datetime(m["date"], utc=True)
    m["result"] = pd.to_numeric(m["result"], errors="raise").astype(int)

    df = (
        m.merge(t, on="game_id", how="left", validate="one_to_one")
        .sort_values("date")
        .reset_index(drop=True)
    )
    df["pwt_diff"] = df["home_pwt"] - df["away_pwt"]
    for p in POSITION_LEVELS:
        df[f"pos_diff_{p}"] = df[f"home_{p}"] - df[f"away_{p}"]
    return df


def chronological_split(df):
    unique_dates = np.sort(df["date"].dropna().unique())
    n = len(unique_dates)
    train_end, val_end = int(n * TRAIN_FRAC), int(n * VAL_FRAC)
    train_idx = np.where(df["date"].isin(unique_dates[:train_end]))[0]
    val_idx = np.where(df["date"].isin(unique_dates[train_end:val_end]))[0]
    test_idx = np.where(df["date"].isin(unique_dates[val_end:]))[0]
    return train_idx, val_idx, test_idx


# ==================================================
# Metrics and fitting
# ==================================================

def metrics(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {
        "loss": log_loss(y, p, labels=[0, 1]),
        "auc": roc_auc_score(y, p),
        "accuracy": accuracy_score(y, p >= 0.5),
        "brier": brier_score_loss(y, p),
    }


def fit_glm(df, cols, train_idx, val_idx, test_idx):
    X = df[cols].apply(pd.to_numeric, errors="coerce")

    # Fill missing values and standardise using training rows only
    X = X.fillna(X.iloc[train_idx].median())
    mean = X.iloc[train_idx].mean()
    std = X.iloc[train_idx].std(ddof=0).replace(0, 1.0)
    X = sm.add_constant((X - mean) / std, has_constant="add")

    y = df["result"].to_numpy()

    result = sm.GLM(
        y[train_idx], X.iloc[train_idx], family=sm.families.Binomial()
    ).fit()

    out = {}
    for name, idx in [("val", val_idx), ("test", test_idx)]:
        out[name] = metrics(y[idx], np.asarray(result.predict(X.iloc[idx])))
    return result, out


# ==================================================
# Run
# ==================================================

def run_baseline(data=None, save=True, **window_kwargs):
    """Fit the baseline GLMs. Pass window sizes (e.g. team_pwt_history_n=20,
    team_position_history_n=40) to test them, or pass an existing `data`."""
    if data is None:
        data = build_datasets(ctx=prepare_data(), progress=False, **window_kwargs)

    df = make_frame(data)
    train_idx, val_idx, test_idx = chronological_split(df)
    y = df["result"].to_numpy()

    print(f"Matches: train {len(train_idx)}, val {len(val_idx)}, test {len(test_idx)}")

    rows = []

    # Reference: always predict the training home win rate
    p0 = y[train_idx].mean()
    row = {"model": "constant (home win rate)"}
    for name, idx in [("val", val_idx), ("test", test_idx)]:
        m = metrics(y[idx], np.full(len(idx), p0))
        row.update({f"{name}_{k}": v for k, v in m.items()})
    rows.append(row)

    results = {}
    for label, cols in FEATURE_SETS.items():
        res, m = fit_glm(df, cols, train_idx, val_idx, test_idx)
        results[label] = res
        row = {"model": f"GLM: {label}"}
        for name in ["val", "test"]:
            row.update({f"{name}_{k}": v for k, v in m[name].items()})
        rows.append(row)

    table = pd.DataFrame(rows)
    print("\nBaseline results (lower loss / brier and higher auc / accuracy are better):")
    print(table.round(4).to_string(index=False))

    print("\nCoefficients, GLM: pwt_diff + position_diff (standardised inputs)")
    print(results["pwt_diff + position_diff"].summary())

    if save:
        path = os.path.join(BASE_PATH, "nn_data", "baseline_glm_results.csv")
        table.to_csv(path, index=False)
        print("\nSaved to:", path)

    return table, results

#%%
if __name__ == "__main__":
    run_baseline()
# %%
