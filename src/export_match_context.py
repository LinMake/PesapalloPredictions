"""Export schedule and observed weather from locally trusted season pickles."""

import argparse
import pickle
import re
from pathlib import Path

import pandas as pd


class GameRecord:
    """Load historical Game attributes without importing the source project."""


class SeasonUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "Game" and module in {"game", "__main__"}:
            return GameRecord
        return super().find_class(module, name)


def observations(value):
    tokens = {str(token).strip().lower() for token in value} if isinstance(value, (list, tuple, set)) else set()
    if not tokens or not tokens <= {"calm", "rainy", "windy"}:
        return None, None
    return int("rainy" in tokens), int("windy" in tokens)


def export(game_dir, matches):
    wanted = set(matches["game_id"])
    rows = []
    for path in sorted(game_dir.glob("game_info_*_*.pickle")):
        name = re.fullmatch(r"game_info_(\d+)_(\d+)\.pickle", path.name)
        if name is None:
            continue
        with path.open("rb") as stream:
            games = SeasonUnpickler(stream).load()
        for game in games:
            if game.id not in wanted:
                continue
            rain, wind = observations(getattr(game, "weather_obs", None))
            rows.append({
                "game_id": game.id, "date": game.date,
                "stadium": getattr(game, "stadium", None), "town": getattr(game, "town", None),
                "season_series": int(name[1]), "phase": int(name[2]),
                "observed_rain": rain, "observed_wind": wind,
            })
        del games

    if not rows:
        raise ValueError("No matching games found in the season pickle files.")
    context = pd.DataFrame(rows).drop_duplicates()
    context["date"] = pd.to_datetime(context["date"], utc=True)
    matches["date"] = pd.to_datetime(matches["date"], utc=True)
    context = context.merge(matches, on=["game_id", "date"], validate="one_to_one")
    return context.sort_values("game_id")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game-dir", type=Path, required=True, help="Local trusted pickle files only.")
    parser.add_argument("--matches", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    matches = pd.read_csv(args.matches, usecols=["game_id", "date"])
    context = export(args.game_dir, matches)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    context.to_csv(args.output, index=False)
    print(f"Matched {len(context)}/{len(matches)} games. Phase counts: {context['phase'].value_counts().to_dict()}")
    print(f"Stadiums: {context['stadium'].nunique()}. Weather observations: {context['observed_rain'].count()}.")


if __name__ == "__main__":
    main()
