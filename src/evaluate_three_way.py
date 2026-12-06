"""Train regular-play H/D/A models and test against original three-way odds."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from data_construction import BASE_PATH
from evaluate_expanded import REPORT_YEAR, VALIDATION_YEARS, make_features, matrices
from evaluate_odds import JOIN_KEYS, load_odds
from evaluate_spatial import HIT_FAMILIES, SEEDS, SpatialMatchup, tensor_inputs
from expanded_features import build_archival_team_frame, local_day
from model_fit import set_seed
from spatial_profiles import spatial_profiles


LABELS = ["home", "draw", "away"]
PRICE_COLS = ["odds_1", "odds_x", "odds_2"]
BLEND = "Archive + hit ridge"
ODDS_BANDS = [1, 2, 3, 5, 8, np.inf]


def regular_results(path):
    matches = pd.read_csv(path)
    periods = [matches[f"runs_home_{p}_period"]-matches[f"runs_away_{p}_period"]
               for p in ("first", "second")]
    margin = np.sign(periods[0])+np.sign(periods[1])
    # A match with equal periods won is a regular-play draw.
    labels = matches[["game_id"]].assign(result=1-margin.clip(-1, 1))
    return labels.dropna(subset=["result"]).astype({"game_id": str, "result": int})


def attach_regular_results(frame, results):
    frame = frame.drop(columns="result").assign(game_id=frame["game_id"].astype(str))
    return frame.merge(results, on="game_id", validate="one_to_one")


def team_form_prob(archival, test, year):
    history = archival.loc[local_day(archival["date"]).dt.year < year]
    x, y = matrices(history, test, ("form",), balance=True)
    age = (test["date"].min()-history["date"]).dt.days.to_numpy()/365.25
    weights = 0.5**(age/7)
    model = LogisticRegression(C=0.15, max_iter=1000).fit(x, history["result"], sample_weight=weights)
    return model.predict_proba(y)


def season_controls(frame, archival, years):
    forecast = {name: np.empty((len(frame), 3)) for name in (
        "Archive team form", "Hit ridge", BLEND
    )}
    for year in sorted(set(years)):
        before, season = frame.loc[years < year], frame.loc[years == year]
        archive = team_form_prob(archival, season, year)
        if before.empty:
            # There are no earlier spatial-era training matches for 2021.
            ridge = archive
        else:
            x, y = matrices(before, season, HIT_FAMILIES, balance=True)
            model = LogisticRegression(C=0.03, max_iter=1000).fit(x, before["result"])
            ridge = model.predict_proba(y)
        forecast["Archive team form"][season.index] = archive
        forecast["Hit ridge"][season.index] = ridge
        forecast[BLEND][season.index] = (archive+ridge)/2
    return forecast


class ThreeWaySpatial(SpatialMatchup):
    """Shared scoring branches with a symmetric draw correction."""

    def __init__(self, feature_count):
        super().__init__(feature_count)
        self.draw = nn.Linear(8, 1)
        nn.init.zeros_(self.draw.weight)
        nn.init.zeros_(self.draw.bias)

    def forward(self, scaled, exposure, raw):
        home = self.side(scaled[:, 0], scaled[:, 1], exposure[:, 0], exposure[:, 1],
                         raw[:, 0], raw[:, 1])
        away = self.side(scaled[:, 1], scaled[:, 0], exposure[:, 1], exposure[:, 0],
                         raw[:, 1], raw[:, 0])
        delta = home-away
        draw = self.draw(torch.cat(((exposure[:,0]+exposure[:,1])/2,
                                   (exposure[:,0]-exposure[:,1]).abs()), dim=1))
        return torch.cat((delta, draw, -delta), dim=1)


def spatial_corrections(train, test, outcomes, offset_train, offset_test):
    prior = torch.as_tensor(offset_train, dtype=torch.float32)
    heldout = torch.as_tensor(offset_test, dtype=torch.float32)
    labels = torch.as_tensor(outcomes, dtype=torch.long)
    checkpoints = (6, 16)
    weights = (0.25, 0.5)
    predictions = {(epoch, weight): [] for epoch in checkpoints for weight in weights}
    for seed in SEEDS:
        set_seed(seed)
        model = ThreeWaySpatial(train[0].shape[-1]*train[0].shape[-2])
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.04)
        batches = DataLoader(TensorDataset(*train, labels, prior), batch_size=64, shuffle=True)
        for epoch in range(1, max(checkpoints)+1):
            model.train()
            for scaled, exposure, raw, target, offset in batches:
                correction = model(scaled, exposure, raw)
                loss = nn.functional.cross_entropy(offset+correction, target)+0.1*correction.square().mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            if epoch in checkpoints:
                model.eval()
                with torch.no_grad():
                    correction = model(*test)
                    for weight in weights:
                        predictions[epoch,weight].append(torch.softmax(heldout+weight*correction, dim=1).numpy())
    return {f"Blend + 4x4 Siamese e={epoch} w={weight:g}": np.mean(members, axis=0, dtype=np.float64)
            for (epoch,weight), members in predictions.items()}


def evaluate_season(frame, years, spatial, exposure, controls, year):
    train_mask, test_mask = years < year, years == year
    train, test = tensor_inputs(spatial, exposure, train_mask, test_mask)
    offsets = np.log(controls[BLEND].clip(1e-8, 1))
    forecasts = {label: probs[test_mask] for label, probs in controls.items()}
    forecasts.update(spatial_corrections(train, test, frame.loc[train_mask,"result"].to_numpy(),
                                          offsets[train_mask], offsets[test_mask]))
    holdout = frame.loc[test_mask, ["game_id","date","home","away","result"]].reset_index(drop=True)
    print(f"{year}: {len(holdout)} games, {holdout['result'].value_counts().sort_index().to_dict()}")
    return holdout, forecasts


def metrics(actual, prob):
    one_hot = np.eye(3)[np.asarray(actual, dtype=int)]
    return dict(log_loss=log_loss(actual, prob, labels=[0,1,2]),
                brier=np.mean(np.sum((prob-one_hot)**2, axis=1)),
                accuracy=np.mean(prob.argmax(axis=1)==np.asarray(actual)))


def normalized_market(prices):
    implied = 1/prices
    normalized = implied/implied.sum(axis=1, keepdims=True)
    low, high = np.zeros(len(prices)), np.ones(len(prices))*2
    while np.any((implied**high[:,None]).sum(axis=1) > 1):
        high *= 2
    for _ in range(40):
        midpoint = (low+high)/2
        too_high = (implied**midpoint[:,None]).sum(axis=1) > 1
        low = np.where(too_high, midpoint, low)
        high = np.where(too_high, high, midpoint)
    power = implied**((low+high)/2)[:,None]
    return normalized, power/power.sum(axis=1, keepdims=True)


def odds_bands(selections):
    bets = selections.copy()
    bets["odds_band"] = pd.cut(bets["odds"], ODDS_BANDS, right=False)
    report = bets.groupby("odds_band", observed=True).agg(
        selections=("won","size"), predicted_win_rate=("probability","mean"),
        actual_win_rate=("won","mean"), mean_ev=("ev","mean"), profit=("profit","sum"),
    ).reset_index()
    report["roi"] = report["profit"]/report["selections"]
    return report


def select_three_way_bets(matches, probability, prices):
    ev = probability*prices-1
    game, outcome = np.where(ev>0)
    bets = matches.iloc[game][["game_id","date","home_team","away_team","result","underround"]].copy()
    bets["outcome"] = np.asarray(LABELS)[outcome]
    bets["odds"] = prices[game,outcome]
    bets["probability"] = probability[game,outcome]
    bets["ev"] = ev[game,outcome]
    bets["won"] = bets["result"].to_numpy()==outcome
    bets["profit"] = np.where(bets["won"], bets["odds"]-1, -1.0)
    return bets.sort_values(["date","game_id","outcome"])


def bet_summary(bets, name):
    daily = bets.groupby(local_day(bets["date"]))["profit"].agg(["sum","size"]).to_numpy()
    if len(daily):
        rng = np.random.default_rng(42)
        samples = daily[rng.integers(len(daily), size=(10000,len(daily)))]
        low, high = np.quantile(samples[:,:,0].sum(axis=1)/samples[:,:,1].sum(axis=1), [.025,.975])
    else:
        low, high = np.nan, np.nan
    return dict(model=name, selections=len(bets), matched_games=bets["game_id"].nunique(),
                wins=int(bets["won"].sum()), mean_ev=bets["ev"].mean(), profit=bets["profit"].sum(),
                roi=bets["profit"].mean(), roi_low=low, roi_high=high)


def synthetic_bands(path, output):
    matches = pd.read_csv(path)
    rows = []
    for suffix in ("", "_99"):
        selected = []
        for side, outcome in (("home",1),("away",0)):
            odds = matches[f"odds_{side}{suffix}"]
            probability = matches[f"model_prob_{side}"]
            ev = probability*odds-1
            keep = odds.gt(1) & ev.gt(0)
            won = matches["result"].eq(outcome)
            bets = pd.DataFrame(dict(odds=odds,probability=probability,ev=ev,won=won,
                                     profit=np.where(won, odds-1, -1.0))).loc[keep]
            selected.append(bets)
        report = odds_bands(pd.concat(selected, ignore_index=True))
        report["scenario"] = "99% payout" if suffix else "original payout"
        rows.append(report)
    pd.concat(rows, ignore_index=True).to_csv(output/"synthetic_odds_band_calibration_2026.csv",index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(BASE_PATH))
    parser.add_argument("--feature-file", type=Path)
    parser.add_argument("--odds-file", type=Path)
    parser.add_argument("--synthetic-predictions", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or args.data_dir/"nn_data"
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    if args.synthetic_predictions:
        synthetic_bands(args.synthetic_predictions, output)

    labels = regular_results(args.data_dir/"all_home_runner_at_3.csv")
    frame = attach_regular_results(make_features(args), labels)
    archival = attach_regular_results(build_archival_team_frame(args.data_dir), labels)
    years = local_day(frame["date"]).dt.year.to_numpy()
    controls = season_controls(frame, archival, years)
    (_, (spatial, exposure)), = spatial_profiles(args.data_dir, frame["game_id"].astype(int), layouts=("grid",))
    folds = [evaluate_season(frame, years, spatial, exposure, controls, year) for year in VALIDATION_YEARS]
    known = np.concatenate([report["result"] for report, _ in folds])
    ranks = pd.DataFrame([
        dict(model=name, **metrics(known,np.concatenate([pred[name] for _,pred in folds])))
        for name in folds[0][1]
    ]).sort_values(["log_loss","model"])
    ranks.to_csv(output/"three_way_validation.csv",index=False)
    selected = ranks.iloc[0]["model"]
    print(ranks.to_string(index=False))
    print("Selected before scoring 2026:",selected)

    report, forecasts = evaluate_season(frame, years, spatial, exposure, controls, REPORT_YEAR)
    prob_cols = [f"model_prob_{label}" for label in LABELS]
    report[prob_cols] = forecasts[selected]
    report.to_csv(output/"three_way_predictions_2026.csv",index=False)
    odds_path = args.odds_file or args.data_dir.parent/"historic_odds"/f"pesapallo_matches_{REPORT_YEAR}.csv"
    odds = load_odds(odds_path)
    report["match_day"] = local_day(report["date"])
    matches = report.merge(odds, on=JOIN_KEYS, how="outer", indicator=True, validate="one_to_one")
    print("Odds join:",matches["_merge"].value_counts().to_dict())
    matches.loc[matches["_merge"].ne("both")].to_csv(output/"three_way_odds_unmatched_2026.csv",index=False)
    matched = matches.loc[matches["_merge"].eq("both")].drop(columns="_merge").copy()
    prices = matched[PRICE_COLS].to_numpy(dtype=float)
    normalized, power = normalized_market(prices)
    matched["overround"] = (1/prices).sum(axis=1)-1
    matched["underround"] = matched["overround"].lt(0)
    for i, label in enumerate(LABELS):
        matched[f"market_{label}"] = normalized[:,i]
        matched[f"power_market_{label}"] = power[:,i]
    matched.to_csv(output/"three_way_odds_matched_2026.csv",index=False)

    # Fixed after seeing no pre-2026 odds, for retrospective sensitivity only.
    independent = matched[prob_cols].to_numpy(dtype=float)
    fixed_blend = (independent+normalized)/2
    print("2026 model on all games:",metrics(report["result"],forecasts[selected]))
    score_rows = [
        dict(model=name, **metrics(matched["result"],probability))
        for name,probability in [("Independent",independent),("Normalized market",normalized),
                                 ("Power-adjusted market",power),("Fixed market/model blend",fixed_blend)]
    ]
    pd.DataFrame(score_rows).to_csv(output/"three_way_market_scores_2026.csv",index=False)
    print(pd.DataFrame(score_rows).to_string(index=False))
    print("Underround matches:",int(matched["underround"].sum()))
    draw_actual = matched["result"].eq(1).mean()
    print("Draw share actual/model/market:",draw_actual,independent[:,1].mean(),normalized[:,1].mean())

    selections = select_three_way_bets(matched,independent,prices)
    selections.to_csv(output/"three_way_value_selections_2026.csv",index=False)
    odds_bands(selections).to_csv(output/"three_way_odds_band_calibration_2026.csv",index=False)
    summaries = [bet_summary(selections,"Independent, all prices"),
                 bet_summary(selections.loc[~selections["underround"]],"Independent, excluding underrounds")]
    pd.DataFrame(summaries).to_csv(output/"three_way_betting_summary_2026.csv",index=False)
    print(pd.DataFrame(summaries).to_string(index=False))


if __name__ == "__main__":
    main()
