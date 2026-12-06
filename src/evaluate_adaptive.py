"""Test daily residual team ratings on already chronological win forecasts."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data_construction import BASE_PATH
from evaluate_expanded import REPORT_YEAR, VALIDATION_YEARS, bootstrap_delta, make_features, score
from evaluate_spatial import CONTROL, baseline_archive_and_ridge, fit_correction, log_odds, logistic, tensor_inputs
from expanded_features import build_archival_team_frame, local_day
from spatial_profiles import spatial_profiles


GRID = "4x4 Siamese"
RATES = (0.025,0.075,0.15)
DECAYS = (30,90)


def chronological_controls(frame, data_dir):
    years = local_day(frame["date"]).dt.year.to_numpy()
    archive = build_archival_team_frame(data_dir)
    baseline = baseline_archive_and_ridge(frame,archive)[CONTROL]
    (_, (spatial, exposure)), = spatial_profiles(data_dir,frame["game_id"].astype(int),layouts=("grid",))
    grid = baseline.copy()
    for year in (*VALIDATION_YEARS,REPORT_YEAR):
        prior, test = years<year,years==year
        x,y = tensor_inputs(spatial,exposure,prior,test)
        grid[test] = log_odds(fit_correction(
            x,y,frame.loc[prior,"result"].to_numpy(),baseline[prior],baseline[test],False
        )[16,.25])
    return {CONTROL:baseline,GRID:grid}


def adaptive_probabilities(matches, offsets, rate, half_life, home_rate=0):
    """Update after all games on a Finnish match day, with seasonal reset."""
    schedule = matches.assign(day=local_day(matches["date"]),offset=offsets).reset_index(drop=True)
    strengths = defaultdict(float)
    home_adjustment = 0.0
    forecasts = np.empty(len(schedule))
    previous = None
    for day, group in schedule.groupby("day",sort=True):
        if previous is not None:
            decay = 0.5**((day-previous).days/half_life)
            for team in strengths:
                strengths[team] *= decay
            home_adjustment *= decay
        previous = day
        changes = defaultdict(float)
        home_change = 0.0
        for match in group.itertuples():
            probability = logistic(
                match.offset+strengths[match.home]-strengths[match.away]+home_adjustment
            )
            forecasts[match.Index] = probability
            surprise = match.result-probability
            changes[match.home] += rate*surprise
            changes[match.away] -= rate*surprise
            home_change += home_rate*surprise
        for team, change in changes.items():
            strengths[team] += change
        home_adjustment += home_change
    return forecasts


def season_forecasts(matches, controls):
    forecasts = {label:logistic(values) for label,values in controls.items()}
    for label,offsets in controls.items():
        for rate in RATES:
            for half_life in DECAYS:
                for home_rate in (0,0.01):
                    name = f"{label} + adaptive r={rate:g} h={half_life} home={home_rate:g}"
                    forecasts[name] = adaptive_probabilities(matches,offsets,rate,half_life,home_rate)
    return forecasts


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
    offsets = chronological_controls(frame,args.data_dir)
    seasons = local_day(frame["date"]).dt.year.to_numpy()
    folds = []
    for year in VALIDATION_YEARS:
        mask = seasons==year
        fold = frame.loc[mask,["game_id","date","home","away","result"]].reset_index(drop=True)
        folds.append((fold,season_forecasts(fold,{name:logits[mask] for name,logits in offsets.items()})))

    actual = np.concatenate([report["result"].to_numpy() for report,_ in folds])
    ranks = []
    for name in folds[0][1]:
        pooled = np.concatenate([prob[name] for _,prob in folds])
        row = dict(model=name,**score(actual,pooled))
        for year,(report,prob) in zip(VALIDATION_YEARS,folds):
            row[f"log_loss_{year}"] = score(report["result"],prob[name])["log_loss"]
        ranks.append(row)
    rankings = pd.DataFrame(ranks).sort_values(["log_loss","model"])
    selected = rankings.iloc[0]["model"]
    best_adaptive = rankings.loc[rankings["model"].str.contains(" + adaptive ",regex=False)].iloc[0]["model"]
    rankings.to_csv(output/"adaptive_validation.csv",index=False)
    print(rankings.head(8).to_string(index=False))
    print("Selected before inspecting 2026:",selected,"| best adaptive:",best_adaptive)

    mask = seasons==REPORT_YEAR
    report = frame.loc[mask,["game_id","date","home","away","result"]].reset_index(drop=True)
    predictions = season_forecasts(report,{name:logits[mask] for name,logits in offsets.items()})
    scores = pd.DataFrame([dict(model=name,**score(report["result"],probability))
                           for name,probability in predictions.items()])
    scores.to_csv(output/"adaptive_scores_2026.csv",index=False)
    for label,name in (("current",CONTROL),("grid",GRID),("selected",selected),("adaptive",best_adaptive)):
        report[f"{label}_prob_home"] = predictions[name]
        report[f"{label}_model"] = name
        print(scores.loc[scores["model"].eq(name)].to_string(index=False))
    report.to_csv(output/"adaptive_predictions_2026.csv",index=False)
    print("Best adaptive minus frozen 4x4, paired 95% match-day interval:",
          bootstrap_delta(report,predictions[GRID],predictions[best_adaptive]))


if __name__=="__main__":
    main()
