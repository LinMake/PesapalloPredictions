"""Pregame batter and pitcher profiles from alternate hit-coordinate bins."""

from pathlib import Path

import numpy as np
import pandas as pd

from data_construction import normalize_id
from expanded_features import local_day


LAYOUTS = ("legacy", "grid", "soft", "fan", "soft_keep_origin")
HIT_STATS = ("pointhits_1", "pointhits_2", "pointhits_3", "pointhits_4", "score", "out")


def bin_weights(x, depth, layout):
    if layout == "legacy":
        side = np.digitize(x, [0.35, 0.65])
        bins = np.where(depth > 0.65, side,
                        np.where(depth > 0.30, side + 3, 6 + (x >= 0.525)))
        return 8, [(bins, np.ones_like(x))]
    if layout == "grid":
        bins = np.digitize(x, [0.25, 0.50, 0.75]) + 4*np.digitize(depth, [0.25, 0.50, 0.75])
        return 16, [(bins, np.ones_like(x))]
    if layout == "fan":
        lateral = x - 0.5
        angle = np.arctan2(lateral, depth)
        radius = np.hypot(lateral, depth)
        bins = np.digitize(angle, [-0.55, -0.20, 0.20, 0.55]) + 5*np.digitize(radius, [0.35, 0.65, 0.90])
        return 20, [(bins, np.ones_like(x))]
    if layout not in ("soft", "soft_keep_origin"):
        raise ValueError(f"Unknown spatial layout: {layout}")
    col = np.clip(4*x-0.5, 0, 3)
    row = np.clip(4*depth-0.5, 0, 3)
    left, top = col.astype(int), row.astype(int)
    west, north = 1-(col-left), 1-(row-top)
    right, bottom = np.minimum(left+1, 3), np.minimum(top+1, 3)
    return 16, [
        (left+4*top, west*north), (right+4*top, (1-west)*north),
        (left+4*bottom, west*(1-north)), (right+4*bottom, (1-west)*(1-north)),
    ]


def batting_aggregates(hits, layout, hit_stats=HIT_STATS):
    x = hits["x_coord"].to_numpy(dtype=float)
    y = hits["y_coord"].to_numpy(dtype=float)
    valid = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (x <= 100) & (y >= 0) & (y <= 100)
    if layout not in ("legacy", "soft_keep_origin"):
        valid &= (x != 0) | (y != 0)
    hits = hits.loc[valid]
    keys = pd.MultiIndex.from_frame(hits[["game_id", "player_id"]])
    group, unique = pd.factorize(keys)
    channels = np.column_stack((np.ones(len(hits)), hits[list(hit_stats)].to_numpy(dtype=float)))
    n_bins, assignments = bin_weights(x[valid]/100, 1-y[valid]/100, layout)
    profiles = np.zeros((len(unique)+1, n_bins, channels.shape[1]), dtype=np.float32)
    for position, weight in assignments:
        np.add.at(profiles, (group, position), channels * weight[:, None])
    return unique, profiles


def previous_appearance_totals(roster, values, n, target_ids):
    """Sum a player's last n appearance profiles strictly before each fixture day."""
    dates = roster["day"].to_numpy()
    targets = roster["game_id"].isin(target_ids).to_numpy()
    totals = np.zeros((int(targets.sum()),) + values.shape[1:], dtype=np.float32)
    output_index = np.cumsum(targets)-1
    for indices in roster.groupby("player_id").indices.values():
        idx = indices[np.argsort(dates[indices], kind="stable")]
        query = idx[targets[idx]]
        end = np.searchsorted(dates[idx], dates[query])
        cumulative = np.concatenate([np.zeros((1,)+values.shape[1:], dtype=np.float32),
                                     values[idx].cumsum(axis=0)], axis=0)
        totals[output_index[query]] = cumulative[end] - cumulative[np.maximum(end-n, 0)]
    return roster.loc[targets], totals


def profile_layout(hits, roster, ordered_ids, layout, windows=(15, 10), hit_stats=HIT_STATS):
    keys, values = batting_aggregates(hits, layout, hit_stats)
    references = keys.get_indexer(pd.MultiIndex.from_frame(roster[["game_id", "player_id"]]))
    by_batter = values[references]
    shape = values.shape[1:]

    # A pitcher's historical profile is the opposing lineup's observed hits.
    membership = [tuple(row) for row in roster[["game_id", "team_role"]].to_numpy()]
    team_idx, team_keys = pd.factorize(pd.MultiIndex.from_tuples(membership))
    team_totals = np.zeros((len(team_keys)+1,)+shape, dtype=np.float32)
    np.add.at(team_totals, team_idx, by_batter)
    pitchers = roster.loc[roster["def_pos"].eq("L")].reset_index(drop=True)
    opposition = pitchers[["game_id", "team_role"]].copy()
    opposition["team_role"] = opposition["team_role"].map({"home":"away", "away":"home"})
    against = team_totals[team_keys.get_indexer(pd.MultiIndex.from_frame(opposition))]

    target_ids = set(ordered_ids)
    batting_rows, batting = previous_appearance_totals(roster, by_batter, windows[0], target_ids)
    pitcher_rows, pitching = previous_appearance_totals(pitchers, against, windows[1], target_ids)
    game_index = {game_id: i for i, game_id in enumerate(ordered_ids)}
    spatial = np.zeros((len(ordered_ids), 2, 4)+shape, dtype=np.float32)
    slot = pd.cut(batting_rows["att_pos"], [0, 4, 9, 12], labels=False)
    valid = slot.notna().to_numpy()
    np.add.at(spatial, (
        batting_rows["game_id"].map(game_index).to_numpy()[valid],
        batting_rows["team_role"].map({"home":0, "away":1}).to_numpy()[valid],
        slot.to_numpy()[valid].astype(int),
    ), batting[valid])
    np.add.at(spatial, (
        pitcher_rows["game_id"].map(game_index).to_numpy(),
        pitcher_rows["team_role"].map({"home":0, "away":1}).to_numpy(),
        3,
    ), pitching)

    exposure = spatial[..., 0].sum(axis=-1)
    # Twenty pseudo hits shrink sparse location/outcome profiles toward zero.
    return spatial/(exposure[..., None, None]+20), np.log1p(exposure)


def spatial_profiles(data_dir, ordered_ids, layouts=LAYOUTS, windows=(15, 10), additional_stats=()):
    data_dir = Path(data_dir)
    roster = pd.read_csv(data_dir/"starting_squads.csv",
                         usecols=["game_id", "team_role", "player_id", "att_pos", "def_pos"])
    roster["player_id"] = normalize_id(roster["player_id"])
    roster = roster.dropna(subset=["player_id"]).drop_duplicates(["game_id", "player_id"]).reset_index(drop=True)
    dates = pd.read_csv(data_dir/"all_home_runner_at_3.csv", usecols=["game_id", "date"])
    dates["day"] = local_day(pd.to_datetime(dates.pop("date"), utc=True))
    roster = roster.merge(dates, on="game_id", validate="many_to_one")
    hit_stats = HIT_STATS + tuple(additional_stats)
    hits = pd.read_csv(data_dir/"hit_stats.csv",
                       usecols=["game_id", "batter_id", "x_coord", "y_coord", *hit_stats])
    hits["player_id"] = normalize_id(hits.pop("batter_id"))
    hits[list(hit_stats)] = hits[list(hit_stats)].apply(pd.to_numeric, errors="coerce").fillna(0)
    for layout in layouts:
        yield layout, profile_layout(hits, roster, ordered_ids, layout, windows, hit_stats)
