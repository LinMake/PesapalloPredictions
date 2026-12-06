"""Single place to choose which features are used.

Edit only FEATURE_CONFIG and PLAYER_FEATURE_CONFIG below. Set an entry to
True/False to include/exclude it. data_construction.py and model_fit.py both
read this file, so nothing else needs to change.

To ADD a new feature, just add a new line:
  - FEATURE_CONFIG: the key must be a numeric column in hit_stats.csv
    (it is summed per field sector). "log_n_hits" is a special switch.
  - PLAYER_FEATURE_CONFIG: the key must be "<prefix>_<stat>_percentage",
    where player_info.csv has the columns "<prefix>_<stat>" and
    "<prefix>_tries". For example "batadv_outs_percentage" uses
    batadv_outs / batadv_tries. If a feature does not follow this pattern,
    add it to PLAYER_SOURCE_OVERRIDES.
"""

# --------------------------------------------------
# Edit these two
# --------------------------------------------------

FEATURE_CONFIG = {
    "pointhits_4": True,
    "pointhits_3": True,
    "pointhits_2": True,
    "pointhits_1": True,
    "tailhits_4": False,
    "tailhits_3": False,
    "tailhits_2": False,
    "tailhits_1": False,
    "out_1": False,
    "out_2": False,
    "out_3": False,
    "out_4": False,
    "log_n_hits": True,
}

PLAYER_FEATURE_CONFIG = {
    "batadv_succeeded_percentage": True,
    "batadv_caughts_percentage": True,
    "batadv_outs_percentage": True,

    "runpadv_succeeded_percentage": True,
    "runpadv_caughts_percentage": True,
    "runpadv_outs_percentage": True,

    "runtadv_succeeded_percentage": True,
    "runtadv_caughts_percentage": True,
    "runtadv_out_percentage": True,
}

# Only needed for player features that break the naming pattern:
# {"feature_name": ("numerator_column", "denominator_column")}
PLAYER_SOURCE_OVERRIDES = {}

# --------------------------------------------------
# Fixed structure (change only if the data changes)
# --------------------------------------------------

N_PLAYERS = 12

AREA_LEVELS = [
    "upper_left", "upper_middle", "upper_right",
    "middle_left", "middle_middle", "middle_right",
    "bottom_left", "bottom_right",
]

POSITION_LEVELS = ["000", "001", "010", "100", "101", "011", "110", "111"]

# --------------------------------------------------
# Derived automatically. Do not edit.
# --------------------------------------------------

point_vars = [
    c for c, on in FEATURE_CONFIG.items() if on and c != "log_n_hits"
]
if not point_vars:
    raise ValueError("Enable at least one hit-statistic feature in FEATURE_CONFIG.")

player_feature_cols = [c for c, on in PLAYER_FEATURE_CONFIG.items() if on]


def _derive_source(feature):
    if feature in PLAYER_SOURCE_OVERRIDES:
        return PLAYER_SOURCE_OVERRIDES[feature]
    suffix = "_percentage"
    if not feature.endswith(suffix):
        raise ValueError(
            f"Player feature '{feature}' must end with '{suffix}' or be listed "
            f"in PLAYER_SOURCE_OVERRIDES."
        )
    numerator = feature[: -len(suffix)]
    prefix = numerator.split("_")[0]
    return numerator, f"{prefix}_tries"


PLAYER_PERCENTAGE_SOURCES = {f: _derive_source(f) for f in PLAYER_FEATURE_CONFIG}

home_player_cols = [
    f"home_{c}_{i}" for c in player_feature_cols for i in range(1, N_PLAYERS + 1)
]
away_player_cols = [
    f"away_{c}_{i}" for c in player_feature_cols for i in range(1, N_PLAYERS + 1)
]
