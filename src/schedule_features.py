"""Pregame schedule information from the collected matches and venue towns."""

from collections import Counter, defaultdict, deque
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fetch_fmi_weather import distance_km


SCHEDULE_COLUMNS = (
    "home_rest_days", "away_rest_days", "rest_days_diff",
    "away_travel_km", "away_origin_town", "venue_town",
)
NEUTRAL_ORIGINS = {"espa\u00f1a", "\u00e5land"}


def schedule_features(matches, coordinates_file):
    """Use earlier local match days only and estimate travel from the away club's home town."""
    coordinates = json.loads(Path(coordinates_file).read_text(encoding="utf-8"))["town_coordinates"]
    fixtures = matches[["game_id", "date", "home", "away", "town", "year"]].copy()
    if fixtures["game_id"].duplicated().any():
        raise ValueError("Schedule features require unique fixture IDs.")
    fixtures["day"] = pd.to_datetime(fixtures["date"], utc=True).dt.tz_convert(
        "Europe/Helsinki"
    ).dt.tz_localize(None).dt.normalize()
    fixtures["venue_town"] = fixtures["town"].fillna("").str.strip().str.casefold()
    previous_days = {}
    home_history = defaultdict(lambda: deque(maxlen=16))
    season_towns = defaultdict(Counter)
    rows = []
    for day, batch in fixtures.groupby("day", sort=True):
        games = list(batch.itertuples(index=False))
        for game in games:
            home_recent = previous_days.get(game.home)
            away_recent = previous_days.get(game.away)
            home_rest = (day - home_recent).days - 1 if home_recent is not None else np.nan
            away_rest = (day - away_recent).days - 1 if away_recent is not None else np.nan
            current = season_towns.get((game.away, game.year))
            most_common = current.most_common(1) if current else []
            if not most_common or most_common[0][1] < 2:
                recent = home_history.get(game.away, ())
                most_common = Counter(reversed(recent)).most_common(1)
            origin = most_common[0][0] if most_common else None
            venue = game.venue_town
            travel = distance_km(coordinates[origin], coordinates[venue]) if (
                origin in coordinates and venue in coordinates
            ) else np.nan
            rows.append((game.game_id, home_rest, away_rest, home_rest - away_rest,
                         travel, origin, venue or None))
        for game in games:
            previous_days[game.home] = previous_days[game.away] = day
            venue = game.venue_town
            if venue in coordinates and venue not in NEUTRAL_ORIGINS:
                home_history[game.home].append(venue)
                season_towns[game.home, game.year][venue] += 1
    return pd.DataFrame.from_records(rows, columns=["game_id", *SCHEDULE_COLUMNS])
