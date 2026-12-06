"""Benchmark binary final-winner refinements using regulation supervision."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from data_construction import BASE_PATH
from evaluate_expanded import REPORT_YEAR, VALIDATION_YEARS, bootstrap_delta, make_features, matrices, score
from evaluate_spatial import (
    CONTROL, SEEDS, SpatialMatchup, baseline_archive_and_ridge, fit_correction,
    logistic, matchup_overlaps, tensor_inputs,
)
from expanded_features import build_archival_team_frame, local_day
from model_fit import set_seed
from spatial_profiles import spatial_profiles


GRID = "4x4 Siamese challenger"
PERIODS = ("first", "second")


def scores_by_game(path):
    games = pd.read_csv(path, dtype={"game_id": str})
    home = games[[f"runs_home_{p}_period" for p in PERIODS]].to_numpy(dtype=float)
    away = games[[f"runs_away_{p}_period" for p in PERIODS]].to_numpy(dtype=float)
    margin = np.sign(home-away).sum(axis=1)
    result = games[["game_id"]].assign(regular=1-np.clip(margin, -1, 1))
    result["home_runs"] = home.sum(axis=1)
    result["away_runs"] = away.sum(axis=1)
    result["period1"] = np.log1p(home[:,0])-np.log1p(away[:,0])
    result["period2"] = np.log1p(home[:,1])-np.log1p(away[:,1])
    return result


def with_scores(frame, scores):
    return frame.assign(game_id=frame["game_id"].astype(str)).merge(
        scores, on="game_id", validate="one_to_one"
    )


def age_weights(train, predict, half_life=7):
    age = (predict["date"].min()-train["date"]).dt.days.to_numpy()/365.25
    return 0.5**(age/half_life)


def outcome_decomposition(archive, test, year):
    """Use P(home wins regulation) + P(draw) * P(home wins after a draw)."""
    eligible = archive["regular"].notna() & local_day(archive["date"]).dt.year.lt(year)
    prior = archive.loc[eligible]
    x, y = matrices(prior, test, ("form",), balance=True)
    regulation = LogisticRegression(C=0.15,max_iter=1000).fit(
        x, prior["regular"], sample_weight=age_weights(prior,test)
    ).predict_proba(y)
    ties = prior.loc[prior["regular"].eq(1)]
    x, y = matrices(ties,test,("form",),balance=True)
    decider = LogisticRegression(C=0.06,max_iter=1000).fit(
        x,ties["result"],sample_weight=age_weights(ties,test)
    ).predict_proba(y)[:,1]
    return regulation[:,0]+regulation[:,1]*decider


def period_margin_forecasts(archive):
    """Train period-score regression on earlier seasons and store OOF margins."""
    years = local_day(archive["date"]).dt.year
    actual = archive[["period1","period2"]].to_numpy(dtype=float)
    complete = np.isfinite(actual).all(axis=1)
    predicted = np.full((len(archive),2),np.nan)
    for year in sorted(years.unique()):
        train = years.lt(year) & complete
        if train.sum() < 100:
            continue
        test = years.eq(year)
        x, y = matrices(archive.loc[train], archive.loc[test], ("form",), balance=True)
        regressor = Ridge(alpha=4).fit(
            x, actual[train], sample_weight=age_weights(archive.loc[train], archive.loc[test])
        )
        predicted[test] = regressor.predict(y)
    return predicted


def period_margin_probability(archive, expected, test, year):
    """Map past out-of-fold score forecasts to final-win probabilities."""
    years = local_day(archive["date"]).dt.year
    train = years.lt(year).to_numpy() & np.isfinite(expected).all(axis=1)
    current = archive.loc[years.eq(year), ["game_id"]].copy()
    current[["p1","p2"]] = expected[years.eq(year)]
    lookup = test[["game_id"]].merge(current,on="game_id",validate="one_to_one")
    assert len(lookup)==len(test)
    prior = archive.loc[train]
    model = LogisticRegression(C=0.2,max_iter=1000).fit(
        expected[train],prior["result"],sample_weight=age_weights(prior,test)
    )
    return model.predict_proba(lookup[["p1","p2"]].to_numpy())[:,1]


class RunSupervisedSpatial(SpatialMatchup):
    """Share matchup representations across win and regulation-run targets."""

    def __init__(self, feature_count):
        super().__init__(feature_count)
        self.runs = nn.Linear(48,1)

    def represent(self, team, opponent, exposure, exposure_opp, raw, raw_opp):
        batter = self.batters(torch.cat((team[:,:3].flatten(2),exposure[:,:3,None]),dim=-1))
        pitcher = self.pitcher(torch.cat((opponent[:,3].flatten(1),exposure_opp[:,3:4]),dim=-1))
        pitcher = pitcher.unsqueeze(1).expand_as(batter)
        overlap = matchup_overlaps(raw[:,:3],raw_opp[:,3])*10
        return self.attack(torch.cat((batter,pitcher,batter*pitcher,overlap),dim=-1)).flatten(1)

    def forward(self, standardized, exposure, raw):
        home = self.represent(standardized[:,0],standardized[:,1],exposure[:,0],exposure[:,1],raw[:,0],raw[:,1])
        away = self.represent(standardized[:,1],standardized[:,0],exposure[:,1],exposure[:,0],raw[:,1],raw[:,0])
        return self.head(home-away).squeeze(-1), torch.cat((self.runs(home),self.runs(away)),dim=1)


def run_supervised(train, test, actual, runs, offset_train, offset_test, auxiliary_weight):
    normalized = np.log1p(runs)
    known = np.isfinite(normalized)
    normalized = (normalized-np.nanmean(normalized))/max(np.nanstd(normalized),1e-6)
    valid_runs = torch.as_tensor(np.where(known,normalized,0),dtype=torch.float32)
    mask = torch.as_tensor(known)
    base = torch.as_tensor(offset_train,dtype=torch.float32)
    heldout = torch.as_tensor(offset_test,dtype=torch.float32)
    y = torch.as_tensor(actual,dtype=torch.float32)
    predictions = {(epoch,weight):[] for epoch in (8,16) for weight in (.25,.5)}
    for seed in SEEDS:
        set_seed(seed)
        model = RunSupervisedSpatial(train[0].shape[-2]*train[0].shape[-1])
        optimizer = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.04)
        batches = DataLoader(TensorDataset(*train,y,base,valid_runs,mask),batch_size=64,shuffle=True)
        for epoch in range(1,17):
            model.train()
            for scaled, exposure, raw, target, offset, expected_runs, valid in batches:
                correction, run_pred = model(scaled,exposure,raw)
                primary = nn.functional.binary_cross_entropy_with_logits(offset+correction,target)
                run_error = nn.functional.smooth_l1_loss(run_pred,expected_runs,reduction="none")
                aux = (run_error*valid).sum()/valid.sum().clamp(min=1)
                loss = primary+.1*correction.square().mean()+auxiliary_weight*aux
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            if epoch in (8,16):
                model.eval()
                with torch.no_grad():
                    correction,_ = model(*test)
                    for weight in (.25,.5):
                        predictions[epoch,weight].append(torch.sigmoid(heldout+weight*correction).numpy())
    return {
        f"Run-supervised 4x4 a={auxiliary_weight:g} e={epoch} w={weight:g}":np.mean(members,axis=0,dtype=np.float64)
        for (epoch,weight),members in predictions.items()
    }


def fold(frame, archive, margins, spatial, exposure, offsets, years, year):
    train_mask, test_mask = years < year, years == year
    train, test = tensor_inputs(spatial,exposure,train_mask,test_mask)
    prior, heldout = frame.loc[train_mask], frame.loc[test_mask]
    actual = prior["result"].to_numpy()
    forecasts = {CONTROL:logistic(offsets[test_mask])}
    forecasts[GRID] = fit_correction(
        train,test,actual,offsets[train_mask],offsets[test_mask],False
    )[16,.25]

    runs = prior[["home_runs","away_runs"]].to_numpy(dtype=float)
    for weight in (.2,.6):
        forecasts.update(run_supervised(
            train,test,actual,runs,offsets[train_mask],offsets[test_mask],weight
        ))

    for label, probability in [
        ("Regulation plus tiebreak", outcome_decomposition(archive,heldout,year)),
        ("Period-margin model", period_margin_probability(archive,margins,heldout,year)),
    ]:
        forecasts[label] = probability
        for anchor in (CONTROL,GRID):
            for weight in (.15,.30,.50):
                forecasts[f"{anchor} + {label} w={weight:g}"] = (
                    (1-weight)*forecasts[anchor]+weight*probability
                )

    report = heldout[["game_id","date","home","away","result"]].reset_index(drop=True)
    print(f"{year}: {len(prior)} modern training games, {len(report)} held out")
    return report, forecasts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=Path(BASE_PATH))
    parser.add_argument("--feature-file",type=Path)
    parser.add_argument("--output-dir",type=Path)
    args = parser.parse_args()
    output = args.output_dir or args.data_dir/"nn_data"
    output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    scores = scores_by_game(args.data_dir/"all_home_runner_at_3.csv")
    frame = with_scores(make_features(args),scores)
    years = local_day(frame["date"]).dt.year.to_numpy()
    archive = with_scores(build_archival_team_frame(args.data_dir),scores)
    margins = period_margin_forecasts(archive)
    offsets = baseline_archive_and_ridge(frame,archive)[CONTROL]
    (_, (spatial, exposure)), = spatial_profiles(args.data_dir,frame["game_id"].astype(int),layouts=("grid",))

    folds = [fold(frame,archive,margins,spatial,exposure,offsets,years,year) for year in VALIDATION_YEARS]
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
    rankings.to_csv(output/"binary_refinement_validation.csv",index=False)
    print(rankings.head(12).to_string(index=False))
    print("Selected before scoring 2026:",selected)

    report, forecasts = fold(frame,archive,margins,spatial,exposure,offsets,years,REPORT_YEAR)
    scores = pd.DataFrame([dict(model=name,**score(report["result"],probability))
                           for name,probability in forecasts.items()])
    scores.to_csv(output/"binary_refinement_scores_2026.csv",index=False)
    for label,name in (("current",CONTROL),("grid",GRID),("selected",selected)):
        report[f"{label}_prob_home"] = forecasts[name]
        report[f"{label}_model"] = name
        print(scores.loc[scores["model"].eq(name)].to_string(index=False))
    report.to_csv(output/"binary_refinement_predictions_2026.csv",index=False)
    print("Selected minus 4x4 2026, paired 95% match-day interval:",
          bootstrap_delta(report,forecasts[GRID],forecasts[selected]))


if __name__ == "__main__":
    main()
