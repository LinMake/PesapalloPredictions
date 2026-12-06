"""Test alternate spatial hit maps in a shared batter-pitcher network."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from data_construction import BASE_PATH
from evaluate_expanded import (
    REPORT_YEAR, VALIDATION_YEARS, archive_offsets, bootstrap_delta, make_features,
    matrices, score,
)
from expanded_features import build_archival_team_frame, local_day
from model_fit import set_seed
from spatial_profiles import spatial_profiles


SEEDS = (42, 43, 44)
EPOCHS = (6, 16)
WEIGHTS = (0.25, 0.50, 1.0)
HIT_FAMILIES = ("base", "form", "hit", "spatial", "pitcher")
CONTROL = "Archive + hit ridge"


def logistic(logit):
    return 1/(1+np.exp(-np.clip(logit, -35, 35)))


def log_odds(p):
    p = np.clip(p, 1e-6, 1-1e-6)
    return np.log(p/(1-p))


def baseline_archive_and_ridge(frame, archive):
    """Estimate both controls using only seasons before each forecast year."""
    seasons = local_day(frame["date"]).dt.year
    anchors = {name: np.empty(len(frame)) for name in ("archive", CONTROL)}
    for year in sorted(seasons.unique()):
        train, test = frame.loc[seasons < year], frame.loc[seasons == year]
        archive_p = logistic(archive_offsets(archive, test, year, half_life=7))
        anchors["archive"][test.index] = log_odds(archive_p)
        if train.empty:
            # There is no spatial-era ridge training sample for the first season.
            anchors[CONTROL][test.index] = log_odds(archive_p)
        else:
            x, y = matrices(train, test, HIT_FAMILIES, balance=True)
            ridge = LogisticRegression(C=0.03, max_iter=1000).fit(x, train["result"])
            ridge_p = ridge.predict_proba(y)[:, 1]
            anchors[CONTROL][test.index] = log_odds((ridge_p+archive_p)/2)
    return anchors


def matchup_overlaps(batter, opposing_pitcher):
    """Pair corresponding bins in the batting and the pitching profiles."""
    density = batter[..., 0]
    allowed = opposing_pitcher[..., 0].unsqueeze(1)
    point_rates = batter[..., 1:5].sum(dim=-1)
    point_allowed = opposing_pitcher[..., 1:5].sum(dim=-1).unsqueeze(1)
    scoring = batter[..., 5]
    opposing_outs = opposing_pitcher[..., 6].unsqueeze(1)
    return torch.stack((
        (density*allowed).sum(dim=-1), (point_rates*point_allowed).sum(dim=-1),
        (scoring*allowed).sum(dim=-1), (density*opposing_outs).sum(dim=-1),
    ), dim=-1)


class SpatialMatchup(nn.Module):
    def __init__(self, profile_dim, linear=False):
        super().__init__()
        self.linear = linear
        if linear:
            self.head = nn.Linear(4*profile_dim+15, 1, bias=False)
            output = self.head
        else:
            self.batters = nn.Sequential(nn.Linear(profile_dim+1, 12), nn.Tanh())
            self.pitcher = nn.Sequential(nn.Linear(profile_dim+1, 12), nn.Tanh())
            self.attack = nn.Sequential(nn.Linear(40, 16), nn.Tanh(), nn.Dropout(0.10))
            self.head = nn.Linear(48, 1, bias=False)
            output = self.head
        nn.init.zeros_(output.weight)

    def side(self, batter_side, pitcher_side, exposure_batters, exposure_pitcher,
             raw_batter, raw_pitcher):
        bins = batter_side[:, :3].flatten(2)
        pitcher = pitcher_side[:, 3].flatten(1)
        overlap = matchup_overlaps(raw_batter[:, :3], raw_pitcher[:, 3]) * 10
        if self.linear:
            return self.head(torch.cat((
                bins.flatten(1), pitcher, exposure_batters[:, :3],
                overlap.flatten(1),
            ), dim=1))
        batter = self.batters(torch.cat((bins, exposure_batters[:, :3, None]), dim=-1))
        opponent = self.pitcher(torch.cat((pitcher, exposure_pitcher[:, 3:4]), dim=-1))
        opponent = opponent.unsqueeze(1).expand_as(batter)
        role = self.attack(torch.cat((batter, opponent, batter*opponent, overlap), dim=-1))
        return self.head(role.flatten(1))

    def forward(self, standardized, exposure, raw):
        home = self.side(standardized[:, 0], standardized[:, 1], exposure[:, 0], exposure[:, 1],
                         raw[:, 0], raw[:, 1])
        away = self.side(standardized[:, 1], standardized[:, 0], exposure[:, 1], exposure[:, 0],
                         raw[:, 1], raw[:, 0])
        return (home-away).squeeze(-1)


def tensor_inputs(spatial, exposure, train_mask, test_mask):
    distribution_mean = spatial[train_mask].mean(axis=(0, 1))
    distribution_std = spatial[train_mask].std(axis=(0, 1)).clip(min=0.02)
    exposure_mean = exposure[train_mask].mean(axis=(0, 1))
    exposure_std = exposure[train_mask].std(axis=(0, 1)).clip(min=0.25)

    def convert(mask):
        raw = spatial[mask]
        normalized = np.clip((raw-distribution_mean)/distribution_std, -5, 5)
        count = np.clip((exposure[mask]-exposure_mean)/exposure_std, -5, 5)
        return tuple(torch.as_tensor(values, dtype=torch.float32) for values in (normalized, count, raw))

    return convert(train_mask), convert(test_mask)


def fit_correction(train, test, outcomes, offset_train, offset_test, linear, model_factory=None):
    features = train[0].shape[-1]*train[0].shape[-2]
    base = torch.as_tensor(offset_train, dtype=torch.float32)
    heldout = torch.as_tensor(offset_test, dtype=torch.float32)
    y = torch.as_tensor(outcomes, dtype=torch.float32)
    forecasts = {(epoch, weight): [] for epoch in EPOCHS for weight in WEIGHTS}
    for seed in SEEDS:
        set_seed(seed)
        model = SpatialMatchup(features, linear=linear) if model_factory is None else model_factory(features)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.04)
        batches = DataLoader(TensorDataset(*train, y, base), batch_size=64, shuffle=True)
        for epoch in range(1, max(EPOCHS)+1):
            model.train()
            for scaled, exposure, raw, target, offset in batches:
                correction = model(scaled, exposure, raw)
                loss = nn.functional.binary_cross_entropy_with_logits(
                    offset+correction, target
                ) + 0.1*correction.square().mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            if epoch in EPOCHS:
                model.eval()
                with torch.no_grad():
                    correction = model(*test)
                    for weight in WEIGHTS:
                        forecasts[epoch, weight].append(torch.sigmoid(heldout+weight*correction).numpy())
    return {key: np.mean(members, axis=0, dtype=np.float64) for key, members in forecasts.items()}


def evaluate_layout(layout, spatial, exposure, frame, years, anchors, results):
    for year in results:
        train_mask, test_mask = years < year, years == year
        train, test = tensor_inputs(spatial, exposure, train_mask, test_mask)
        for anchor, offset in anchors.items():
            for kind in ("linear", "Siamese"):
                forecasts = fit_correction(
                    train, test, frame.loc[train_mask, "result"].to_numpy(),
                    offset[train_mask], offset[test_mask], linear=kind == "linear",
                )
                for (epochs, weight), prob in forecasts.items():
                    name = f"{layout} {kind} ({anchor}) e={epochs} w={weight:g}"
                    results[year][name] = prob
        print(f"{layout} {year}: {train_mask.sum()} training, {test_mask.sum()} held out")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(BASE_PATH))
    parser.add_argument("--feature-file", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or args.data_dir/"nn_data"
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    frame = make_features(args)
    years = local_day(frame["date"]).dt.year.to_numpy()
    archive = build_archival_team_frame(args.data_dir)
    anchors = baseline_archive_and_ridge(frame, archive)
    report_years = (*VALIDATION_YEARS, REPORT_YEAR)
    results = {year: {name: logistic(offset[years == year]) for name, offset in anchors.items()}
               for year in report_years}
    ordered = frame["game_id"].astype(int).tolist()
    for layout, (spatial, exposure) in spatial_profiles(args.data_dir, ordered):
        print(layout, "profiles", spatial.shape)
        evaluate_layout(layout, spatial, exposure, frame, years, anchors, results)

    actual = np.concatenate([frame.loc[years == year, "result"].to_numpy() for year in VALIDATION_YEARS])
    ranks = []
    for name in results[VALIDATION_YEARS[0]]:
        pools = np.concatenate([results[year][name] for year in VALIDATION_YEARS])
        row = dict(model=name, **score(actual, pools))
        for year in VALIDATION_YEARS:
            row[f"log_loss_{year}"] = score(frame.loc[years == year, "result"], results[year][name])["log_loss"]
        ranks.append(row)
    rankings = pd.DataFrame(ranks).sort_values(["log_loss", "model"])
    rankings.to_csv(output/"spatial_validation.csv", index=False)
    best = rankings.iloc[0]["model"]
    best_siamese = rankings.loc[rankings["model"].str.contains(" Siamese ")].iloc[0]["model"]
    best_legacy = rankings.loc[rankings["model"].str.startswith("legacy Siamese")].iloc[0]["model"]
    best_linear = rankings.loc[rankings["model"].str.contains(" linear ")].iloc[0]["model"]
    anchored = rankings.loc[rankings["model"].str.contains(f" Siamese ({CONTROL})", regex=False)].iloc[0]["model"]
    print(rankings.head(12).to_string(index=False))
    print("Selected before inspecting 2026:", best, "| best Siamese:", best_siamese)

    heldout = frame.loc[years == REPORT_YEAR, ["game_id","date","home","away","result"]].reset_index(drop=True)
    probs = results[REPORT_YEAR]
    scores = pd.DataFrame([dict(model=name, **score(heldout["result"], prob)) for name, prob in probs.items()])
    scores.to_csv(output/"spatial_scores_2026.csv", index=False)
    for label, name in (("current", CONTROL), ("selected", best), ("siamese", best_siamese),
                        ("legacy", best_legacy), ("linear", best_linear), ("anchored", anchored)):
        heldout[f"{label}_prob_home"] = probs[name]
        heldout[f"{label}_model"] = name
        print(scores.loc[scores["model"].eq(name)].to_string(index=False))
    heldout.to_csv(output/"spatial_predictions_2026.csv", index=False)
    print("Best Siamese minus current 2026, paired 95% match-day interval:",
          bootstrap_delta(heldout, probs[CONTROL], probs[best_siamese]))
    print("Best anchored Siamese minus current 2026, paired 95% match-day interval:",
          bootstrap_delta(heldout, probs[CONTROL], probs[anchored]))


if __name__ == "__main__":
    main()
