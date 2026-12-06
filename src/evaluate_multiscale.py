"""Compare shorter, longer and combined spatial histories for final-win prediction."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from data_construction import BASE_PATH
from evaluate_expanded import REPORT_YEAR, VALIDATION_YEARS, bootstrap_delta, make_features, score
from evaluate_spatial import (
    CONTROL, SpatialMatchup, baseline_archive_and_ridge, fit_correction, logistic, tensor_inputs,
)
from expanded_features import build_archival_team_frame, local_day
from spatial_profiles import spatial_profiles


STANDARD = "4x4 Siamese (15 batter / 10 pitcher)"
SHORT = "4x4 short history (6 / 5)"
LONG = "4x4 long history (30 / 20)"
EXTENDED = "4x4 extra hit types"
WINDOWS = {STANDARD:(15,10), SHORT:(6,5), LONG:(30,20), EXTENDED:(15,10)}
EXTRA_STATS = tuple(f"{name}_{base}" for name in ("tailhits","wound") for base in range(1,5))


class MultiWindowMatchup(nn.Module):
    """Give each temporal scale an antisymmetric correction and shared gate."""

    def __init__(self, feature_count):
        super().__init__()
        self.experts = nn.ModuleList(SpatialMatchup(feature_count) for _ in range(3))
        self.gate = nn.Linear(3,3)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, standardized, exposure, raw):
        # Exposure pooled over both sides keeps the gate invariant to a team swap.
        weights = torch.softmax(self.gate(exposure.mean(dim=(-1,-2)))*0.25,dim=1)
        corrections = torch.stack([
            model(standardized[:,i],exposure[:,i],raw[:,i])
            for i,model in enumerate(self.experts)
        ],dim=1)
        return (weights*corrections).sum(dim=1)


def stack_windows(inputs):
    return tuple(torch.stack([block[i] for block in inputs],dim=1) for i in range(len(inputs[0])))


def load_profiles(data_dir, ordered):
    profiles = {}
    for name, windows in WINDOWS.items():
        (_, values), = spatial_profiles(
            data_dir,ordered,layouts=("grid",),windows=windows,
            additional_stats=EXTRA_STATS if name==EXTENDED else ()
        )
        profiles[name] = values
        print(f"Prepared {name}: {values[0].shape}")
    return profiles


def fold(frame, years, profiles, offset, year):
    train_mask, test_mask = years<year,years==year
    outcomes = frame.loc[train_mask,"result"].to_numpy()
    forecasts = {CONTROL:logistic(offset[test_mask])}
    inputs = {}
    band_forecasts = {}
    for name,(spatial,exposure) in profiles.items():
        train,test = tensor_inputs(spatial,exposure,train_mask,test_mask)
        inputs[name] = train,test
        values = fit_correction(train,test,outcomes,offset[train_mask],offset[test_mask],False)
        band_forecasts[name] = values
        for (epoch,weight),probabilities in values.items():
            label = STANDARD if name==STANDARD and (epoch,weight)==(16,0.25) else f"{name} e={epoch} w={weight:g}"
            forecasts[label] = probabilities

    scales = (SHORT,STANDARD,LONG)
    train = stack_windows([inputs[name][0] for name in scales])
    test = stack_windows([inputs[name][1] for name in scales])
    combined = fit_correction(
        train,test,outcomes,offset[train_mask],offset[test_mask],False,model_factory=MultiWindowMatchup
    )
    for (epoch,weight),probabilities in combined.items():
        forecasts[f"Learned window mixture e={epoch} w={weight:g}"] = probabilities
        forecasts[f"Equal window average e={epoch} w={weight:g}"] = np.mean(
            [band_forecasts[name][epoch,weight] for name in scales],axis=0
        )
    heldout = frame.loc[test_mask,["game_id","date","home","away","result"]].reset_index(drop=True)
    print(f"{year}: {len(outcomes)} training, {len(heldout)} held out, {len(forecasts)} candidates")
    return heldout,forecasts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=Path(BASE_PATH))
    parser.add_argument("--feature-file",type=Path)
    parser.add_argument("--output-dir",type=Path)
    args = parser.parse_args()
    output = args.output_dir or args.data_dir/"nn_data"
    output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    frame = make_features(args)
    years = local_day(frame["date"]).dt.year.to_numpy()
    archive = build_archival_team_frame(args.data_dir)
    offset = baseline_archive_and_ridge(frame,archive)[CONTROL]
    profiles = load_profiles(args.data_dir,frame["game_id"].astype(int).tolist())

    folds = [fold(frame,years,profiles,offset,year) for year in VALIDATION_YEARS]
    known = np.concatenate([report["result"].to_numpy() for report,_ in folds])
    ranks = []
    for name in folds[0][1]:
        pooled = np.concatenate([prob[name] for _,prob in folds])
        row = dict(model=name,**score(known,pooled))
        for year,(report,prob) in zip(VALIDATION_YEARS,folds):
            row[f"log_loss_{year}"] = score(report["result"],prob[name])["log_loss"]
        ranks.append(row)
    rankings = pd.DataFrame(ranks).sort_values(["log_loss","model"])
    selected = rankings.iloc[0]["model"]
    best_new = rankings.loc[~rankings["model"].str.startswith((CONTROL,STANDARD))].iloc[0]["model"]
    rankings.to_csv(output/"multiscale_validation.csv",index=False)
    print(rankings.head(12).to_string(index=False))
    print("Selected before inspecting 2026:",selected,"| best new spatial approach:",best_new)

    report, forecasts = fold(frame,years,profiles,offset,REPORT_YEAR)
    scores = pd.DataFrame([dict(model=name,**score(report["result"],probability))
                           for name,probability in forecasts.items()])
    scores.to_csv(output/"multiscale_scores_2026.csv",index=False)
    for label,name in (("current",CONTROL),("standard",STANDARD),("selected",selected),("new",best_new)):
        report[f"{label}_prob_home"] = forecasts[name]
        report[f"{label}_model"] = name
        print(scores.loc[scores["model"].eq(name)].to_string(index=False))
    report.to_csv(output/"multiscale_predictions_2026.csv",index=False)
    print("Best new minus standard 2026, paired 95% match-day interval:",
          bootstrap_delta(report,forecasts[STANDARD],forecasts[best_new]))


if __name__=="__main__":
    main()
