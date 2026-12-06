import os
import time

import numpy as np
import pandas as pd

from data_construction import prepare_data, build_datasets, BASE_PATH
from model_fit import prepare_inputs, fit_model

# --------------------------------------------------
# Settings
# --------------------------------------------------

N_SEEDS = 3                      # repeats per setting, to see training noise
SEEDS = [42 + i for i in range(N_SEEDS)]

BASELINE = dict(
    batter_history_n=15,
    pitcher_history_n=10,
    team_position_history_n=60,
    team_runner_history_n=30,
    team_pwt_history_n=60,
    player_sample_size=20,
)

SEARCH_SPACE = {
    "team_position_history_n": [10, 30, 50],
    "team_runner_history_n": [10, 30, 50],
}


# One-at-a-time search: baseline + each single change (cheap).
configs = [dict(BASELINE)]
for name, values in SEARCH_SPACE.items():
    for v in values:
        if v != BASELINE[name]:
            configs.append({**BASELINE, name: v})

# For a full grid instead, use itertools.product over SEARCH_SPACE.
# It grows fast: every config needs a full dataset build plus N_SEEDS fits.

out_path = os.path.join(BASE_PATH, "nn_data", "window_sweep_results.csv")

# --------------------------------------------------
# Sweep
# --------------------------------------------------

ctx = prepare_data()        # read + precompute once
results = []

for i, cfg in enumerate(configs, 1):
    t0 = time.time()
    print(f"\n[{i}/{len(configs)}] {cfg}")

    data = build_datasets(**cfg, ctx=ctx, progress=True)
    player_cols = [
    c for c in data["player_features"].columns
    if c != "game_id"
]

    print(
        "Player feature missingness:",
        data["player_features"][player_cols].isna().mean().mean()
    )
    inputs = prepare_inputs(data)

    runs = [fit_model(inputs, seed=s) for s in SEEDS]

    row = dict(cfg)
    row.update({
        "val_loss_mean": np.mean([r["val"]["loss"] for r in runs]),
        "val_loss_std": np.std([r["val"]["loss"] for r in runs]),
        "val_auc_mean": np.mean([r["val"]["auc"] for r in runs]),
        "val_acc_mean": np.mean([r["val"]["accuracy"] for r in runs]),
        "val_brier_mean": np.mean([r["val"]["brier"] for r in runs]),
        # Test metrics are logged for reference only. Do not select on them.
        "test_loss_mean": np.mean([r["test"]["loss"] for r in runs]),
        "test_auc_mean": np.mean([r["test"]["auc"] for r in runs]),
        "best_epoch_mean": np.mean([r["best_epoch"] for r in runs]),
        "n_train": inputs["n_train"],
        "n_val": inputs["n_val"],
        "n_test": inputs["n_test"],
        "seconds": time.time() - t0,
    })
    results.append(row)

    # Save after every config so a crash does not lose progress
    pd.DataFrame(results).to_csv(out_path, index=False)
    print(f"  val loss {row['val_loss_mean']:.4f} ± {row['val_loss_std']:.4f} | "
          f"val AUC {row['val_auc_mean']:.4f} | {row['seconds']:.0f}s")

results_df = pd.DataFrame(results).sort_values("val_loss_mean")
print("\nRanked by validation log loss (lower is better):")
print(results_df.head(10).to_string(index=False))
