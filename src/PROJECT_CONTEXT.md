# PesapalloPredictions — project context and technical handover

**Updated:** 2026-12-06  
**Repository:** https://github.com/LinMake/PesapalloPredictions  
**Purpose:** Give Codex sufficient context to continue development without access to previous ChatGPT discussions.

## 1. Objective and development principles

Predict the final winner of Finnish men's pesäpallo matches (not American baseball) using historical team, batter, pitcher and individual player information. Estimate well-calibrated home-win probabilities, compare against strong statistical baselines, and investigate whether predictions contain information beyond historical bookmaker prices. Binary target `result`: 1 = home final winner, 0 = away final winner; verify against raw results. A regular-period draw is not a draw in this binary target.

The owner has a statistical background and uses R/data.table for data acquisition and analysis, and Python/PyTorch for neural networks. Explain methodological changes and keep implementation modular. Prefer configurable feature switches and history windows over hardcoding. Preserve individual player roles and batting order rather than averaging all players together. Make focused changes, preserve existing interfaces where practical, and test before claiming success. Do not silently change the target, date split, feature definitions or evaluation methodology. Read actual source files before editing: this document is a handover, not a substitute for source code.

## 2. Environment and repository

Windows 11, VS Code, Anaconda environment `pesapallo`; Python 3.7.12 was used previously (check current version before using newer syntax or APIs). Libraries: numpy, pandas, torch, scikit-learn, tqdm, matplotlib; statsmodels for GLM comparisons. R/data.table is used for upstream preparation. Local project historically located at:

```text
C:\Users\Marku\Documents\Yliopisto\Ohjelmointi\OmatProjektit\Pesapallo\
  data\analysis\
  data\historic_odds\
  src\
```

GitHub repository name differs from the local data root. Do not assume data are present in a cloud checkout. Use configurable paths; avoid committing local data, credentials or large generated outputs. Run locally via Anaconda Prompt (`conda activate pesapallo`, navigate to src, `python script.py`); `code .` opens VS Code from the activated environment.

Repository snapshot inspected during handover:

| File | Status |
|---|---|
| `src/config.py` | Present; centralized feature switches and derived names |
| `src/data_construction.py` | Present; still duplicates configuration internally in inspected version |
| `src/model_fit.py` | Present; imports config, prepares tensors, trains/evaluates model |
| `src/run_sweep.py` | Present; one-at-a-time history-window sweep |
| `src/evaluate_odds.py` | Proposed, not committed in inspected snapshot |

ChatGPT attempted to update data_construction.py but GitHub returned 403; no change was made. Local working tree may be newer than the inspected remote. Check git status and diffs first.

## 3. Input data

Files in `data/analysis` (actual schema should be checked):

| CSV | Important columns / meaning |
|---|---|
| `all_home_runner_at_3.csv` | game_id, home, away (team IDs), date, result, home_runner_at_3, away_runner_at_3, runs_home_first_period, runs_home_second_period, runs_away_first_period, runs_away_second_period; also super-inning/scoring-contest runs |
| `starting_squads.csv` | game_id, team_role (home/away), player_id, name, att_pos (batting position), def_pos (`L` identifies pitcher/lukkari) |
| `hit_stats.csv` | game_id, batter_id, game_date or date, x_coord, y_coord, pointhits_1..4, tailhits_1..4, out_1..4; other fields may include score/wound |
| `all_positions.csv` | team_id, date, result, base_situation, positions |
| `player_info.csv` | player_id, match_date, advancement counts and attempts (see below) |

Historical raw match dataset had 4,178 matches (2005–2026). Hit-level information is available from 2020 onward; earlier feature rows can be all zero. An earlier filtered dataset contained 1,308 matches, 31,392 batter rows and 2,616 pitcher rows. The latest inspected model_fit.py explicitly uses all years. This is a material methodological choice to revisit, not an instruction to silently filter: compare training coverage and decide whether to use 2020+ only or older matches with explicit missingness/feature availability. Historical team data may still be useful before 2020. Confirm current counts and coverage. Parse timestamps consistently, preserve leading zeros in base_situation, align player/game ID types, and verify uniqueness and joins.

## 4. Data construction

`prepare_data(base_path=BASE_PATH)` loads raw files and precomputes window-independent dictionaries. `build_datasets(..., ctx=ctx, progress=True, save_dir=...)` constructs pre-match features for each game using configurable windows. Reuse ctx during sweeps. Output dictionary includes `matches`, `batters`, `pitchers`, `batters_model`, `pitchers_model`, `teams`, `player_features`, `model_feature_cols`. Optional CSV outputs in `data/analysis/nn_data`.

### 4.1 Field segmentation and hit features

Normalize coordinates: x = x_coord / 2.5; y = abs(y_coord - 100). Eight areas:
- y > 65: upper_left (x < 14), upper_middle (14 <= x < 26), upper_right (x >= 26).
- 30 < y <= 65: middle_left, middle_middle, middle_right using same x boundaries.
- y <= 30: bottom_left (x < 21), bottom_right (x >= 21).

Aggregate enabled hit-stat counts by game_id, batter_id and area; reindex all areas; count n_hits. `player_game_features[(game_id, player_id)]` stores vector of counts plus n_hits. `team_game_features[(game_id, team_role)]` sums lineup player vectors. For a batter, sum previous appearances over batter_history_n. For a pitcher, sum opponent team hit features from previous matches where that player pitched, using pitcher_history_n. Use only prior observations (bisect_left). Model feature transformation divides area counts by total n_hits (check exact zero handling in source), optionally adds log1p(n_hits). These are historical spatial distributions, not current-match hits.

### 4.2 Team features

Ten features per team: runner_at_3, pwt, and eight base-situation position means (`000`, `001`, `010`, `100`, `101`, `011`, `110`, `111`).

- runner_at_3: average of the relevant team's runner-at-third counts from previous team_runner_history_n games, regardless of venue.
- Pythagorean winning percentage: RS²/(RS²+RA²), with RS/RA summed across first and second periods over last team_pwt_history_n games. Do not include super innings or scoring contests in this measure. Use 0.5 for insufficient history (<5 games) or zero denominator. Check current code: it tests length of a shared history window before slicing the PWT window; ensure intended minimum applies to PWT itself.
- Positions: average positions by base_situation over last team_position_history_n prior position records. Current code initializes missing levels to zero; distinguish structural zero from missing data if revising.

### 4.3 Individual player advancement features

Use all 12 batting positions per side. Different players specialize in hitting and advancing, so retain individual feature vectors and batting order. `PLAYER_FEATURE_CONFIG` controls these nine features:

| Feature | Numerator | Denominator |
|---|---|---|
| batadv_succeeded_percentage | batadv_succeeded | batadv_tries |
| batadv_caughts_percentage | batadv_caughts | batadv_tries |
| batadv_outs_percentage | batadv_outs | batadv_tries |
| runpadv_succeeded_percentage | runpadv_succeeded | runpadv_tries |
| runpadv_caughts_percentage | runpadv_caughts | runpadv_tries |
| runpadv_outs_percentage | runpadv_outs | runpadv_tries |
| runtadv_succeeded_percentage | runtadv_succeeded | runtadv_tries |
| runtadv_caughts_percentage | runtadv_caughts | runtadv_tries |
| runtadv_out_percentage | runtadv_out | runtadv_tries |

Compute per-match proportions (zero attempts -> NaN), then mean of last player_sample_size prior matches, ignoring NaNs. This is a mean of match-level percentages, not pooled counts/attempts; changing this is a separate experiment. `player_histories` keyed by player_id stores dates and values. Output columns `home_<feature>_<position>` and `away_<feature>_<position>`, positions 1–12. Missing lineup slots/history -> NaN. Duplicate positions/player IDs or >12 players should raise errors. Verify actual lineup availability before match; retrospective starting squads may not have been known when historical odds were quoted.

### 4.4 Leakage prevention

Use only history strictly before the prediction timestamp; bisect_left excludes equal timestamps. If dates include times, this does not automatically exclude earlier same-calendar-day matches; define intended information availability and normalize to calendar days if needed. No current match outcomes, hit stats, advancement stats or runs in predictors. Full raw histories can be loaded once if every query enforces temporal cutoff. Train-only scaling/imputation; no validation/test data in fitted preprocessing. Audit feature joins and timestamps, including player_info match_date timezone/granularity. Historical backtesting may update features after completed earlier games, but not train on future results.

## 5. Central configuration — immediate pending fix

`config.py` is intended to be the single source of truth. Current switches enable pointhits_1..4 and log_n_hits; tailhits_1..4 and out_1..4 disabled. All nine player advancement features enabled. Derived `point_vars`, `player_feature_cols`, `PLAYER_PERCENTAGE_SOURCES`, `home_player_cols`, `away_player_cols` and structural constants are provided. `PLAYER_SOURCE_OVERRIDES` handles exceptions to automatic numerator/denominator naming.

In inspected `data_construction.py`, duplicate definitions still enable all 12 hit counts, generating 97 model features rather than 33 selected by model_fit. Replace the duplicated block from `N_PLAYERS = 12` to before Part 1 with:

```python
from config import (
    N_PLAYERS, AREA_LEVELS, POSITION_LEVELS,
    FEATURE_CONFIG, PLAYER_FEATURE_CONFIG,
    PLAYER_PERCENTAGE_SOURCES, player_feature_cols, point_vars,
    home_player_cols, away_player_cols,
)
```

Keep BASE_PATH and existing imports. Replace hardcoded `for col in ["pointhits_4", "pointhits_3"]:` numeric conversion with `for col in point_vars:`. Check feature columns exist and verify both scripts agree. Preserve existing behavior apart from configured feature selection; test toggling switches. No architecture changes needed for this fix.

## 6. Neural network and model fitting

`prepare_inputs(data)` sorts matches chronologically, joins team/player features by game_id, groups batter and pitcher vectors by game_id/team, constructs tensors and masks, and splits dates. Each match has home/away batter matrices, home/away pitcher vectors, home/away team+player vectors, two masks, and binary target. Batter matrices padded to max batter count; masks exclude padding from aggregation. Require one pitcher per side and nonempty batter groups; check data construction currently picks first pitcher if multiple candidates, so validate source ambiguity.

Current config: 33 spatial/log hit features per batter or pitcher, 10 team features + 12×9 player features = 118 per side. Explicit column selection means feature-major construction versus position-major model ordering is safe if column names match. Fit batter/pitcher means and std on training rows only. Team/player median imputation on concatenated training home/away rows, then shared mean/std; all-NaN training columns get median fallback zero. Std below 1e-6 becomes 1. Do not refit scalers on test data.

### Architecture (`SiamesePesapallo`)

- Shared batter encoder: input -> 64 -> 32; ReLU and dropout 0.15.
- Shared pitcher encoder: input -> 64 -> 32; ReLU and dropout 0.15.
- Each batter faces opposing pitcher: concatenate b, p, b*p, abs(b-p), giving 128 dims; matchup MLP 128 -> 64 -> 32. Masked mean over batters gives 32-dimensional attack representation.
- Home attack uses home batters/away pitcher; away attack uses away batters/home pitcher.
- Concatenate home attack, away attack, signed difference, absolute difference -> 128 dims.
- Shared team encoder (including individual player features): input -> 64 -> 32 -> 16. Concatenate home, away, signed and absolute differences -> 64 dims.
- Classifier concatenates 128+64=192 dims -> 64 -> 32 -> 1 logit; dropout 0.20. Sigmoid yields home-win probability; away = 1-home. Shared encoders do not enforce strict home/away symmetry, which is acceptable given home advantage.

Training: BCEWithLogitsLoss, Adam, learning rate 0.001, weight decay 0.0001, batch size 128, max epochs 100, patience 12. Early stopping on validation log loss (improvement >1e-5), restore best weights. Seeds 42/43/44 in sweeps. CUDA if available, otherwise CPU. `evaluate()` returns loss, accuracy (threshold .5), AUC, Brier, predictions and actual. `fit_model(inputs, seed=42, verbose=False)` returns model, best_epoch, val/test dictionaries, history. Default split first 70% of unique dates train, next 15% validation, final 15% test. Current split uses timestamps, not necessarily calendar days. Test must not guide hyperparameter selection.

## 7. Experiments and baseline comparisons

Reported historical results (different data versions/splits; not all directly comparable):

| Model / settings | Accuracy | ROC-AUC | Log loss | Brier |
|---|---:|---:|---:|---:|
| Hit-only pointhits_4, batter/pitcher 10/10 | .6923 | .7514 | .6028 | .2069 |
| Hit-only pointhits_4, 15/15 | .6593 | .7247 | .6076 | .2115 |
| Hit-only pointhits_4, 20/20 | .6978 | .7927 | .5748 | .1949 |
| Hit-only pointhits_4, 30/30 | .7143 | .7914 | .5789 | .1975 |
| Hit-only pointhits_4, 10/20 | .6978 | .7743 | .5803 | .1989 |
| Hit-only pointhits_3, 10/20 | .6538 | .7463 | .6138 | .2127 |
| All hit features, 10/10 | .7198 | .7566 | .5853 | .2009 |
| Four-stat hit model, reported | .6813 | .7981 | .5788 | .1976 |
| NN + team features, initial | .7363 | .8015 | .5579 | .1875 |
| NN + team features, adjusted windows | .7473 | .8040 | .5541 | .1862 |
| NN + individual player features | .7418 | .7956 | .5565 | .1869 |
| R team GLM (different 80/20 split) | .7475 | .8004 | .5330 | .1791 |

Earlier runner-at-third-only GLM achieved roughly 74% accuracy. Stronger GLM baseline experiments (all-year split, 2767/720/691 matches reported):

| Model | Val loss | Val AUC | Val acc | Val Brier | Test loss | Test AUC | Test acc | Test Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Constant home win rate | .684740 | .5000 | .5653 | .245807 | .684571 | .5000 | .5658 | .245723 |
| PWT difference | .547423 | .791390 | .726389 | .184499 | .548488 | .785874 | .720695 | .185834 |
| PWT + position differences | .545481 | .791257 | .716667 | .184143 | .546562 | .788934 | .730825 | .184810 |

GLM is competitive and sometimes better in probability quality than NN. Compare models on exactly identical match IDs, dates and target. Accuracy/AUC higher is better; log loss/Brier lower is better. Prioritize log loss and calibration for odds evaluation, not accuracy alone. Consider reliability plots, calibration intercept/slope, paired bootstrap by match/date, and market baseline. Avoid interpreting small differences as robust without uncertainty.

## 8. History window sweeps

`run_sweep.py` builds data once per config, fits three seeds, logs mean validation loss/AUC/accuracy/Brier, test loss/AUC, best epoch, sizes and runtime; saves CSV after each config. One-at-a-time search, not full Cartesian grid. Rank by validation log loss. Baseline currently:

```python
BASELINE = dict(batter_history_n=15, pitcher_history_n=10,
                team_position_history_n=60, team_runner_history_n=30,
                team_pwt_history_n=60, player_sample_size=20)
```

Inspected current search space: team_position_history_n [10,30,50], team_runner_history_n [10,30,50]. Earlier proposed broader grids: position [10,20,30,45,60,90,120], runner [5,10,20,30,45,60,90]. No results for latest position/runner sweep supplied.

Earlier 2020+ sweep (938/188/182 matches; all other windows at 15/10/60/30/30/20 unless changed):

| Change | Val loss | Val AUC | Test loss | Test AUC |
|---|---:|---:|---:|---:|
| baseline | .570374 | .776252 | .548426 | .804114 |
| batter 5 | .576315 | .769116 | .555546 | .799556 |
| batter 10 | .569652 | .775183 | .546965 | .806332 |
| batter 25 | .575281 | .771100 | .548759 | .804033 |
| batter 40 | .579554 | .765873 | .544651 | .807098 |
| pitcher 5 | .574180 | .769727 | .540638 | .811817 |
| pitcher 15 | .577133 | .768086 | .549698 | .801976 |
| pitcher 25 | .580573 | .766751 | .541053 | .812442 |
| pitcher 40 | .575128 | .771100 | .543845 | .807945 |
| player 5 or 10 | .570374 | .776252 | .548426 | .804114 |
| PWT 5 | .586232 | .755647 | .549548 | .804154 |
| PWT 10 | .581249 | .761409 | .546628 | .806534 |
| PWT 20 | .572110 | .773161 | .538742 | .812664 |
| PWT 60 | .562921 | .782280 | .539415 | .810405 |

PWT 60 best validation among tested PWT windows; batter 10–15 close; pitcher 10 best validation. Player window changes produced exactly identical results, suspicious. A later all-year sweep baseline 15/10/60/30/30/20 gave validation loss .557038, AUC .782247, accuracy .712963, Brier .188013; test loss .563167, AUC .773353; 2767/720/691 matches. Do not mix these with filtered results. Current provisional configuration is not proven globally optimal.

## 9. Known issues and diagnostics

- Player window changes 5/10/20 produced identical metrics. Compare generated player_features matrices aligned by game_id, count finite differences and missingness, verify player_sample_size is used, inspect history lengths and ID/date matching. Check duplicates of (player_id, match_date); if multiple rows per match, clarify meaning before aggregation. Do not assume the cause is known.
- `np.nanmedian` may warn `All-NaN slice encountered`. Current model prints all-NaN columns and missingness, replaces undefined medians with zero. Investigate rather than merely suppress warning; features with no observed training values cannot learn meaningful effects.
- Data coverage before 2020, configuration mismatch, and lineup/ID consistency need review.
- Prior errors included dtype mismatch during merges, missing standardize(), invalid tensor shapes and Anaconda environment confusion. These were addressed in earlier iterations but verify current behavior.
- Do not silently reuse stale CSVs during sweeps; verify generated data differ when parameters change.

## 10. Current next task: 2026 predictions and historical value odds

Goal: produce out-of-time probabilities for each available 2026 match and compare against reconstructed two-way odds at (A) original match-specific payout and (B) hypothetical 99% payout. This is a retrospective simulation, not proof of actual betting profitability.

### 10.1 Model changes proposed, not implemented in inspected snapshot

Extend `prepare_inputs(data, test_year=None)` while preserving default split for existing sweeps. When test_year=2026: test all dates from 2026-01-01 inclusive to 2027-01-01 exclusive; split earlier unique dates chronologically into first 85% train and remaining 15% validation (proposed choice). No 2026 outcomes in training, validation or scalers. Return `test_matches` with game_id,date,home,away,result in exact tensor order. Assert all splits nonempty and predictions aligned. Consider whether 2020+ filter is appropriate; do not silently change existing behavior. Fit three seeds and average test probabilities; report metrics for ensemble. Earlier 2026 results can update historical features as season progresses, assuming known before next game. If previous sweeps used 2026 for selection, 2026 is not a pristine holdout; disclose this.

### 10.2 Historical odds

Expected local file: `data/historic_odds/pesapallo_matches_2026.csv` (confirm exact path/schema). DataFrame `odds_df`: date, home_team, away_team, odds_1, odds_x, odds_2 (decimal three-way odds, regular play). Verify settlement rules and quote timing. Team mapping:

```python
TEAM_ID_MAP = {
    'Vimpeli': 1050, 'Sotkamo': 1056, 'Kouvola': 1059,
    'Tampere': 5028, 'Hyvinkaa': 1054, 'Kitee': 1529,
    'Joensuu': 1057, 'Raahe': 1052, 'Kempele': 2946,
    'Imatra': 1223, 'Koskenkorva': 1049, 'Alajarvi': 2173,
}
```

Puna-Mustat appeared in odds data but was not mapped; earlier decision was to exclude rows with unmapped teams on either side. Report exclusions. Convert odds to numeric, reject nonfinite/<=1 inputs. Merge predictions with odds by local Finnish calendar date, home_team_id, away_team_id; validate one-to-one, report unmatched rows on both sides and inspect duplicates. Convert UTC model timestamps to Europe/Helsinki before extracting date; verify odds dates are local. Prefer game_id if reliable mapping available.

### 10.3 Odds reconstruction and naming

For each match, q1=1/odds_1, qx=1/odds_x, q2=1/odds_2. Original payout R=1/(q1+qx+q2). Normalize non-draw probabilities pH=q1/(q1+q2), pA=1-pH. This assumes draw probability is redistributed proportionally; not identifiable from 3-way prices alone. Alternative future experiment: estimate final home-win probability conditional on regular draw from prior data only.

```python
odds_df['prob_1'] = 1 / odds_df['odds_1']
odds_df['prob_x'] = 1 / odds_df['odds_x']
odds_df['prob_2'] = 1 / odds_df['odds_2']
odds_df['payout'] = 1 / (odds_df['prob_1'] + odds_df['prob_x'] + odds_df['prob_2'])
odds_df['prob_home'] = odds_df['prob_1'] / (odds_df['prob_1'] + odds_df['prob_2'])
odds_df['prob_away'] = 1 - odds_df['prob_home']
for side in ['home', 'away']:
    odds_df['odds_' + side] = odds_df['payout'] / odds_df['prob_' + side]
    odds_df['odds_' + side + '_99'] = .99 / odds_df['prob_' + side]
    odds_df['prob_' + side + '_original'] = 1 / odds_df['odds_' + side]
    odds_df['prob_' + side + '_99'] = 1 / odds_df['odds_' + side + '_99']
```

`prob_home`/`prob_away` are normalized market probabilities summing to one. `prob_home_99`/`prob_away_99` are break-even probabilities, not normalized probabilities; sum to 1/.99. Likewise original break-even sum = 1/R. Verify reconstructed payout using reciprocal sum. For example 2.25/2.70/3.60 gives R≈.915254, pH≈.615385, pA≈.384615, original synthetic odds ≈1.48729/2.37966, 99% odds 1.60875/2.574. Earlier chat contained incorrect example arithmetic; use formulas, not those earlier displayed values. Flag synthetic odds <=1 or anomalous payout rather than treating as tradable prices.

### 10.4 Value evaluation and outputs

Create separate `src/evaluate_odds.py` (proposed). Reuse data construction/model fit; do not duplicate architecture. Use provisional window config above and seeds [42,43,44]. Store `model_prob_home`, `model_prob_away=1-model_prob_home`, and fair model odds 1/p. For each side and payout scenario, EV = model_probability * synthetic_decimal_odds - 1. Positive EV iff model probability exceeds corresponding break-even probability. Start with fixed threshold MIN_EV=0 and flat stake 1 unit; no optimizing thresholds on 2026. Compare original and 99% independently. For selected bets, realized profit = stake*(odds-1) if correct final winner, otherwise -stake. ROI = total profit/total stake; handle zero bets. Report number of bets/wins, win rate, mean odds, mean EV, total stake/profit, ROI; plot cumulative profit in chronological order. Group same-day profits if useful. Also compare model log loss/Brier/calibration against normalized market probabilities on matched games. Report uncertainty and sample size. Keep odds out of predictors unless explicitly designing a separate market-informed model.

Proposed output files under `data/analysis/nn_data`:
- odds_predictions_2026.csv (all matched predictions, probabilities, odds, EVs, flags)
- value_bets_original.csv
- value_bets_99.csv
- betting_summary_2026.csv

Both reconstructed odds scenarios are synthetic, even the one preserving actual original payout. A 99% payout is a counterfactual, not an observed bookmaker offer. Three-way regular-play odds cannot be directly settled using binary final-winner predictions. Real profitability requires actual two-way final-winner prices at an available pre-match time, or a separately trained three-way model and correct settlement. Do not claim real-money edge from this simulation.

## 11. Recommended implementation order

1. Inspect current local source and git status; synchronize configuration in data_construction.py. Test feature switches and expected tensor dimensions.
2. Diagnose player feature missingness and identical window results; check date and ID alignment. Document pre-2020 coverage decision.
3. Add optional year holdout and test-match metadata to prepare_inputs; preserve default behavior and verify chronology and training-only preprocessing.
4. Implement evaluate_odds.py, validate odds schema and joins, unit-test payout reconstruction and EV/profit arithmetic with toy examples.
5. Run locally with real data, compare model and market/GLM on identical matches, inspect unmatched games and calibration. Save outputs and report both payout scenarios with limitations.
6. Future experiments: longer PWT windows, position/runner windows, individual player encoder preserving batting order, alternative pooled advancement rates, calibration on pre-test data, rolling-origin evaluation, conditional draw resolution. Treat these as proposals, not implemented features.

## 12. Handover limitations

This document combines inspected GitHub source with prior discussion and user-reported experiment results. Historical metrics have not been independently reproduced. Local CSV files and uncommitted changes were not accessible during handover. Exact latest split sizes, feature availability, odds schema and sweep results need local verification. Do not overwrite newer local work based on this document. No GitHub write succeeded in the previous ChatGPT session.
