"""Test whether timestamped FMI weather improves binary final-winner predictions."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data_construction import BASE_PATH
from evaluate_expanded import REPORT_YEAR, VALIDATION_YEARS, bootstrap_delta, make_features, score
from evaluate_lineup_strength import fitted_player_adjustment
from evaluate_spatial import (
    CONTROL, baseline_archive_and_ridge, fit_correction, log_odds, logistic, tensor_inputs,
)
from expanded_features import build_archival_team_frame, local_day
from spatial_profiles import spatial_profiles


GRID = "4x4 Siamese"
READINGS = [
    "weather_temp_c","weather_humidity_percent","weather_wind_speed_ms",
    "weather_gust_ms","weather_wind_east_ms","weather_wind_north_ms",
    "weather_rain_1h_mm","weather_rain_3h_mm","weather_precip_observed_1h","weather_pressure_hpa",
]
PENALTIES = (20.0,80.0)
MIXES = (0.25,0.5,1.0)


def load_weather(path, frame):
    weather = pd.read_csv(path,dtype={"game_id":str})
    cutoff = pd.to_datetime(weather["cutoff_utc"],utc=True)
    date = pd.to_datetime(weather["kickoff_utc"],utc=True)
    measured = weather[READINGS].notna().any(axis=1)
    lead = date-cutoff
    if (measured & (lead.isna() | lead.lt(pd.Timedelta(hours=1)))).any():
        raise ValueError("A weather observation is less than an hour before kickoff.")
    weather = weather.assign(kickoff=date)
    joined = frame.merge(weather[["game_id","kickoff",*READINGS]],on="game_id",how="left",validate="one_to_one")
    has_weather = joined[READINGS].notna().any(axis=1)
    if not joined.loc[has_weather,"kickoff"].eq(joined.loc[has_weather,"date"]).all():
        raise ValueError("Weather and match kickoff timestamps disagree.")
    return joined.drop(columns="kickoff").assign(weather_available=has_weather)


def chronological_grid(frame, years, spatial, exposure, current):
    """Estimate training offsets without fitting on the season being predicted."""
    grid = current.copy()
    for year in sorted(set(years)):
        prior, test = years<year,years==year
        if not prior.any():
            continue
        x,y = tensor_inputs(spatial,exposure,prior,test)
        predictions = fit_correction(
            x,y,frame.loc[prior,"result"].to_numpy(),current[prior],current[test],False
        )[16,.25]
        grid[test] = log_odds(predictions)
        print(f"Generated out-of-fold 4x4 probabilities for {year}.")
    return grid


def weather_matrix(frame, train, test):
    data = frame[READINGS].to_numpy(dtype=float)
    for i,name in enumerate(READINGS):
        if "rain_" in name:
            data[:,i] = np.log1p(data[:,i])
    if not np.isfinite(data[train]).any():
        raise ValueError("No training games have usable FMI measurements.")
    keep = np.isfinite(data[train]).any(axis=0)
    data = data[:,keep]
    impute = np.nanmedian(data[train],axis=0)
    ready = np.where(np.isfinite(data),data,impute)
    center = ready[train].mean(axis=0)
    scale = ready[train].std(axis=0)
    scale[scale<1e-8] = 1
    ready = np.clip((ready-center)/scale,-5,5)
    valid = frame["weather_available"].to_numpy()
    ready[~valid] = 0
    return ready[train],ready[test]


def spatial_contrast(spatial):
    """Deep-field point-hit rate difference between the two historical lineups."""
    deep = spatial[:,:,:3,8:,1:5].sum(axis=(2,3,4))
    return deep[:,0]-deep[:,1]


def fold(frame, years, grid, current, contrast, year):
    train,test = years<year,years==year
    x,y = weather_matrix(frame,train,test)
    available = frame["weather_available"].to_numpy()
    fit = available[train]
    actual = frame.loc[train,"result"].to_numpy()
    forecasts = {CONTROL:logistic(current[test]),GRID:logistic(grid[test])}
    # Interactions allow the same wind or rain to affect the matchup differently.
    spread = contrast[train].std()
    strength = np.clip(grid/2,-2,2)
    deep = np.clip(contrast/max(spread,1e-6),-3,3)
    for label, wx, wy in [
        ("FMI main effects",x,y),
        ("FMI x matchup",np.column_stack((x,x*strength[train,None],x*deep[train,None])),
         np.column_stack((y,y*strength[test,None],y*deep[test,None]))),
    ]:
        for penalty in PENALTIES:
            delta = fitted_player_adjustment(
                wx[fit],actual[fit],np.ones(fit.sum()),grid[train][fit],wy,penalty
            )
            for mix in MIXES:
                forecasts[f"{label} L2={penalty:g} w={mix:g}"] = logistic(grid[test]+mix*delta)
    heldout = frame.loc[test,["game_id","date","home","away","result","weather_available"]].reset_index(drop=True)
    print(f"{year}: {len(heldout)} games, {heldout['weather_available'].sum()} with weather")
    return heldout,forecasts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=Path(BASE_PATH))
    parser.add_argument("--feature-file",type=Path)
    parser.add_argument("--weather-file",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path)
    args = parser.parse_args()
    output = args.output_dir or args.data_dir/"nn_data"
    output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    frame = load_weather(args.weather_file,make_features(args).assign(game_id=lambda df:df["game_id"].astype(str)))
    years = local_day(frame["date"]).dt.year.to_numpy()
    archive = build_archival_team_frame(args.data_dir)
    current = baseline_archive_and_ridge(frame,archive)[CONTROL]
    (_, (spatial, exposure)), = spatial_profiles(args.data_dir,frame["game_id"].astype(int),layouts=("grid",))
    grid = chronological_grid(frame,years,spatial,exposure,current)
    contrast = spatial_contrast(spatial)

    folds = [fold(frame,years,grid,current,contrast,year) for year in VALIDATION_YEARS]
    targets = np.concatenate([report["result"].to_numpy() for report,_ in folds])
    ranks = []
    for model in folds[0][1]:
        pooled = np.concatenate([prob[model] for _,prob in folds])
        row = dict(model=model,**score(targets,pooled))
        for year,(report,prob) in zip(VALIDATION_YEARS,folds):
            row[f"log_loss_{year}"] = score(report["result"],prob[model])["log_loss"]
        ranks.append(row)
    rankings = pd.DataFrame(ranks).sort_values(["log_loss","model"])
    best = rankings.iloc[0]["model"]
    weather = rankings.loc[rankings["model"].str.startswith("FMI")].iloc[0]["model"]
    rankings.to_csv(output/"fmi_validation.csv",index=False)
    print(rankings.head(10).to_string(index=False))
    print("Selected before inspecting 2026:",best,"| best weather model:",weather)

    report, predictions = fold(frame,years,grid,current,contrast,REPORT_YEAR)
    scores = pd.DataFrame([dict(model=name,**score(report["result"],prob))
                           for name,prob in predictions.items()])
    scores.to_csv(output/"fmi_scores_2026.csv",index=False)
    for label,name in (("current",CONTROL),("grid",GRID),("selected",best),("weather",weather)):
        report[f"{label}_prob_home"] = predictions[name]
        report[f"{label}_model"] = name
        print(scores.loc[scores["model"].eq(name)].to_string(index=False))
    report.to_csv(output/"fmi_predictions_2026.csv",index=False)
    print("Weather minus 4x4 on 2026, paired 95% match-day interval:",
          bootstrap_delta(report,predictions[GRID],predictions[weather]))


if __name__=="__main__":
    main()
