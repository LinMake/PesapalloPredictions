"""Test opponent-adjusted lineup strength for the binary final-winner target."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.feature_extraction import DictVectorizer

from data_construction import BASE_PATH, normalize_id
from evaluate_expanded import (
    REPORT_YEAR, VALIDATION_YEARS, archive_offsets, bootstrap_delta, make_features, score,
)
from evaluate_spatial import CONTROL, baseline_archive_and_ridge, fit_correction, logistic, tensor_inputs
from expanded_features import build_archival_team_frame, local_day
from spatial_profiles import spatial_profiles


GRID = "4x4 Siamese challenger"
HALF_LIVES = (2.0, 5.0)
PENALTIES = (4.0, 16.0)
SCALES = (0.25, 0.50, 1.0)


def lineup_records(data_dir, archive):
    roster = pd.read_csv(data_dir/"starting_squads.csv",
                         usecols=["game_id","team_role","player_id","def_pos"])
    roster["game_id"] = roster["game_id"].astype(str)
    roster["player_id"] = normalize_id(roster["player_id"])
    roster = roster.dropna(subset=["player_id"]).drop_duplicates(["game_id","team_role","player_id"])
    groups = {}
    for game, team in roster.groupby("game_id"):
        features = {}
        for role, side in (("home",1.0),("away",-1.0)):
            lineup = team.loc[team["team_role"].eq(role)]
            for row in lineup.itertuples(index=False):
                player = f"player_{row.player_id}"
                features[player] = features.get(player,0.0)+side*0.35
                if row.def_pos=="L":
                    pitcher = f"pitcher_{row.player_id}"
                    features[pitcher] = features.get(pitcher,0.0)+side*0.5
        groups[game] = features
    return [groups.get(game,{}) for game in archive["game_id"]]


def chronological_offsets(archive):
    """Use earlier seasons only to estimate each archive game's team-form offset."""
    years = local_day(archive["date"]).dt.year
    offsets = np.full(len(archive),np.nan)
    for year in sorted(years.unique()):
        season = years.eq(year)
        if years.lt(year).sum() < 100:
            continue
        offsets[season] = archive_offsets(archive,archive.loc[season],year,half_life=7)
    return offsets


def fitted_player_adjustment(x_train, target, weights, team_offset, x_test, penalty):
    """Ridge-regularized logistic lineup effects around a frozen team offset."""
    def loss(beta):
        eta = team_offset+x_train@beta
        logloss = np.dot(weights,np.logaddexp(0,eta)-target*eta)
        grad = x_train.T@(weights*(expit(eta)-target))
        return logloss+0.5*penalty*np.dot(beta,beta), grad+penalty*beta
    result = minimize(loss,np.zeros(x_train.shape[1]),method="L-BFGS-B",jac=True,
                      options={"maxiter":200,"ftol":1e-10})
    if not result.success:
        raise RuntimeError(f"Lineup optimizer did not converge: {result.message}")
    return x_test@result.x


def lineup_effects(archive, records, offsets, heldout, year):
    years = local_day(archive["date"]).dt.year
    mask = years.lt(year).to_numpy() & np.isfinite(offsets)
    indices = np.flatnonzero(mask)
    train = archive.iloc[indices]
    vectorizer = DictVectorizer()
    x = vectorizer.fit_transform(records[i] for i in indices)
    lookup = dict(zip(archive["game_id"],records))
    y = vectorizer.transform(lookup[game] for game in heldout["game_id"])
    season_age = (heldout["date"].min()-train["date"]).dt.days.to_numpy()/365.25
    effects = {}
    for life in HALF_LIVES:
        weights = 0.5**(season_age/life)
        for penalty in PENALTIES:
            effects[life,penalty] = fitted_player_adjustment(
                x,train["result"].to_numpy(),weights,offsets[indices],y,penalty
            )
    return effects


def fold(frame, years, spatial, exposure, current, archive, records, archive_oof, year):
    train_mask,test_mask = years<year,years==year
    train,test = tensor_inputs(spatial,exposure,train_mask,test_mask)
    heldout = frame.loc[test_mask,["game_id","date","home","away","result"]].reset_index(drop=True)
    grid = fit_correction(train,test,frame.loc[train_mask,"result"].to_numpy(),
                          current[train_mask],current[test_mask],False)[16,.25]
    forecasts = {CONTROL:logistic(current[test_mask]),GRID:grid}
    grid_offset = np.log(grid/(1-grid))
    for (life,penalty),effect in lineup_effects(archive,records,archive_oof,heldout,year).items():
        for label,offset in ((CONTROL,current[test_mask]),(GRID,grid_offset)):
            for scale in SCALES:
                forecasts[f"{label} + lineup h={life:g} L2={penalty:g} w={scale:g}"] = logistic(offset+scale*effect)
    print(f"{year}: {len(heldout)} held-out predictions")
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
    frame = make_features(args).assign(game_id=lambda df:df["game_id"].astype(str))
    years = local_day(frame["date"]).dt.year.to_numpy()
    archive = build_archival_team_frame(args.data_dir).assign(game_id=lambda df:df["game_id"].astype(str))
    records = lineup_records(args.data_dir,archive)
    archive_oof = chronological_offsets(archive)
    current = baseline_archive_and_ridge(frame,archive)[CONTROL]
    (_, (spatial, exposure)), = spatial_profiles(args.data_dir,frame["game_id"].astype(int),layouts=("grid",))

    folds = [fold(frame,years,spatial,exposure,current,archive,records,archive_oof,year)
             for year in VALIDATION_YEARS]
    targets = np.concatenate([report["result"].to_numpy() for report,_ in folds])
    ranks = []
    for name in folds[0][1]:
        pooled = np.concatenate([probs[name] for _,probs in folds])
        row = dict(model=name,**score(targets,pooled))
        for year,(report,probs) in zip(VALIDATION_YEARS,folds):
            row[f"log_loss_{year}"] = score(report["result"],probs[name])["log_loss"]
        ranks.append(row)
    rankings = pd.DataFrame(ranks).sort_values(["log_loss","model"])
    selected = rankings.iloc[0]["model"]
    best_lineup = rankings.loc[rankings["model"].str.contains(" + lineup ",regex=False)].iloc[0]["model"]
    rankings.to_csv(output/"lineup_strength_validation.csv",index=False)
    print(rankings.head(12).to_string(index=False))
    print("Selected before scoring 2026:",selected)

    report, forecasts = fold(frame,years,spatial,exposure,current,archive,records,archive_oof,REPORT_YEAR)
    scores = pd.DataFrame([dict(model=name,**score(report["result"],probability))
                           for name,probability in forecasts.items()])
    scores.to_csv(output/"lineup_strength_scores_2026.csv",index=False)
    for label,name in (("current",CONTROL),("grid",GRID),("selected",selected),("lineup",best_lineup)):
        report[f"{label}_prob_home"] = forecasts[name]
        report[f"{label}_model"] = name
        print(scores.loc[scores["model"].eq(name)].to_string(index=False))
    report.to_csv(output/"lineup_strength_predictions_2026.csv",index=False)
    print("Best lineup candidate minus 4x4 2026, paired 95% match-day interval:",
          bootstrap_delta(report,forecasts[GRID],forecasts[best_lineup]))


if __name__ == "__main__":
    main()
