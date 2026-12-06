"""Compare a GLM-anchored Siamese model on chronological season holdouts."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from data_construction import BASE_PATH, build_datasets, prepare_data
from evaluate_odds import START_YEAR, glm_matrices
from model_fit import DEVICE, TEAM_FEATURE_COLS, prepare_inputs, set_seed


FIT_WINDOWS = dict(
    batter_history_n=15,
    pitcher_history_n=10,
    team_position_history_n=8,
    team_runner_history_n=50,
    team_pwt_history_n=60,
    player_sample_size=20,
)
VALIDATION_YEARS = (2023, 2025)
REPORT_YEAR = 2026
SEEDS = (42, 43, 44)
EPOCHS = (3, 6, 12, 24)
WEIGHTS = (0.125, 0.25, 0.5, 1.0)


class SiameseCorrection(nn.Module):
    """Score each offense with shared weights and return the difference."""

    def __init__(self, spatial_dim, team_dim):
        super().__init__()
        self.batter = nn.Sequential(nn.Linear(spatial_dim, 16), nn.Tanh())
        self.pitcher = nn.Sequential(nn.Linear(spatial_dim, 16), nn.Tanh())
        self.lineup = nn.Sequential(
            nn.Linear(team_dim - len(TEAM_FEATURE_COLS), 16), nn.Tanh(),
        )
        self.matchup = nn.Sequential(nn.Linear(48, 16), nn.Tanh())
        self.score = nn.Linear(32, 1, bias=False)
        self.run_score = nn.Linear(32, 1)
        nn.init.zeros_(self.score.weight)

    def attack(self, batters, opposing_pitcher, team, mask):
        batter = self.batter(batters)
        pitcher = self.pitcher(opposing_pitcher).unsqueeze(1).expand_as(batter)
        matchup = self.matchup(torch.cat((batter, pitcher, batter * pitcher), dim=-1))
        mask = mask.unsqueeze(-1)
        pooled = (matchup * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        players = self.lineup(team[:, len(TEAM_FEATURE_COLS):])
        return torch.cat((pooled, players), dim=-1)

    def forward(self, home_batters, away_batters, home_pitcher, away_pitcher,
                home_team, away_team, home_mask, away_mask):
        home = self.attack(home_batters, away_pitcher, home_team, home_mask)
        away = self.attack(away_batters, home_pitcher, away_team, away_mask)
        return self.score(home - away).squeeze(-1), torch.cat((self.run_score(home), self.run_score(away)), dim=1)


def sigmoid(logits):
    return 1 / (1 + np.exp(-np.clip(logits, -35, 35)))


def fit_fold(data, regulation_runs, year, checkpoints):
    inputs = prepare_inputs(data, test_year=year, start_year=START_YEAR)
    train_x, val_x, test_x = glm_matrices(inputs)
    prior_x = np.concatenate((train_x, val_x))
    prior_y = pd.concat((inputs["train_matches"]["result"], inputs["val_matches"]["result"]))
    glm = LogisticRegression(max_iter=1000).fit(prior_x, prior_y)
    offset = glm.decision_function(test_x)
    prior_offset = torch.tensor(glm.decision_function(prior_x), dtype=torch.float32)
    prior_tensors = [torch.cat((a, b)) for a, b in zip(inputs["train"].tensors, inputs["val"].tensors)]
    prior_games = pd.concat((inputs["train_matches"], inputs["val_matches"]))
    runs = regulation_runs.reindex(prior_games["game_id"]).to_numpy(dtype=np.float32)
    runs = np.log1p(runs)
    finite_runs = np.isfinite(runs)
    runs = (runs - np.nanmean(runs)) / np.nanstd(runs)
    run_targets = torch.tensor(np.where(finite_runs, runs, 0), dtype=torch.float32)
    run_mask = torch.tensor(finite_runs)
    train_batches = TensorDataset(*prior_tensors, prior_offset, run_targets, run_mask)
    test_loader = DataLoader(inputs["test"], batch_size=128)
    actual = inputs["test_matches"]["result"].to_numpy()
    corrections = {epoch: [] for epoch in checkpoints}

    for seed in SEEDS:
        set_seed(seed)
        model = SiameseCorrection(inputs["input_dim"], inputs["team_input_dim"]).to(DEVICE)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
        loss_fn = nn.BCEWithLogitsLoss()
        batches = DataLoader(train_batches, batch_size=64, shuffle=True)
        for epoch in range(1, max(checkpoints) + 1):
            model.train()
            for batch in batches:
                *features, target, base, run_targets, run_mask = [tensor.to(DEVICE) for tensor in batch]
                residual, predicted_runs = model(*features)
                run_error = nn.functional.smooth_l1_loss(predicted_runs, run_targets, reduction="none")
                run_loss = (run_error * run_mask).sum() / run_mask.sum().clamp(min=1)
                loss = loss_fn(base + residual, target) + 0.05 * residual.square().mean() + 0.5 * run_loss
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            if epoch in corrections:
                model.eval()
                with torch.no_grad():
                    parts = [
                        model(*(tensor.to(DEVICE) for tensor in batch[:-1]))[0].cpu().numpy()
                        for batch in test_loader
                    ]
                corrections[epoch].append(np.concatenate(parts))

    predictions = {
        (epoch, weight): sigmoid(offset + weight * np.asarray(members)).mean(axis=0)
        for epoch, members in corrections.items() for weight in WEIGHTS
    }
    predict = inputs["test_matches"][["game_id", "date", "home", "away", "result"]].copy()
    print(f"{year}: {len(prior_y)} training matches, {len(actual)} held-out matches")
    return predict, actual, sigmoid(offset), predictions


def metrics(actual, prob):
    return log_loss(actual, prob, labels=[0, 1]), brier_score_loss(actual, prob)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(BASE_PATH))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or args.data_dir / "nn_data"
    torch.set_num_threads(2)
    ctx = prepare_data(args.data_dir)
    source = ctx["matches_df"]
    runs = pd.DataFrame({
        side: source[f"runs_{side}_first_period"] + source[f"runs_{side}_second_period"]
        for side in ("home", "away")
    })
    runs.index = source["game_id"].astype(str)
    data = build_datasets(ctx=ctx, progress=False, start_year=START_YEAR, **FIT_WINDOWS)
    folds = [fit_fold(data, runs, year, EPOCHS) for year in VALIDATION_YEARS]
    known = np.concatenate([actual for _, actual, _, _ in folds])
    grid = []
    for epoch in EPOCHS:
        for weight in WEIGHTS:
            pooled = np.concatenate([probs[epoch, weight] for _, _, _, probs in folds])
            loss, brier = metrics(known, pooled)
            grid.append(dict(epoch=epoch, weight=weight, log_loss=loss, brier=brier))
    best = min(grid, key=lambda row: row["log_loss"])
    print("Selected pre-2026 settings:", best)
    key = best["epoch"], best["weight"]
    report = []
    for year, fold in zip((*VALIDATION_YEARS, REPORT_YEAR),
                          (*folds, fit_fold(data, runs, REPORT_YEAR, (key[0],)))):
        matches, actual, glm, candidates = fold
        correction = candidates[key]
        for name, prob in (("Team GLM", glm), ("GLM + run-supervised Siamese", correction)):
            loss, brier = metrics(actual, prob)
            report.append(dict(year=year, model=name, matches=len(actual), log_loss=loss, brier=brier))
        matches["team_glm_prob_home"] = glm
        matches["siamese_prob_home"] = correction
        output.mkdir(parents=True, exist_ok=True)
        matches.to_csv(output / f"siamese_comparison_predictions_{year}.csv", index=False)
    summary = pd.DataFrame(report)
    summary.to_csv(output / "siamese_comparison.csv", index=False)
    pd.DataFrame(grid).sort_values("log_loss").to_csv(output / "siamese_validation_grid.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
