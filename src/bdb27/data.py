"""Load the competition CSVs.

Point DATA_DIR at the folder holding the Kaggle files. On Kaggle it is
/kaggle/input/nfl-big-data-bowl-2027; locally it defaults to data/raw.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

KAGGLE_DIR = Path("/kaggle/input/nfl-big-data-bowl-2027")
LOCAL_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
DATA_DIR = Path(os.environ.get("BDB27_DATA", KAGGLE_DIR if KAGGLE_DIR.exists() else LOCAL_DIR))

TRACKING_SEASONS = (2023, 2024, 2025)


def _read(name: str, **kwargs) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / name, **kwargs)


def players() -> pd.DataFrame:
    return _read("players.csv")


def combine_results() -> pd.DataFrame:
    return _read("combine_results.csv")


def combine_tracking(drill_types: list[str] | None = None, players_only: bool = True) -> pd.DataFrame:
    """Combine drill tracking at 10 Hz, optionally filtered to drill types."""
    df = _read("combine_tracking.csv", parse_dates=["time"])
    if players_only:
        df = df[df["entity_type"] == "PLAYER"]
    if drill_types:
        df = df[df["drill_type"].isin(drill_types)]
    return df.sort_values(["event_id", "time"]).reset_index(drop=True)


def career() -> pd.DataFrame:
    return _read("player_career_successes.csv")


def player_play() -> pd.DataFrame:
    return _read("player_play.csv")


def games() -> pd.DataFrame:
    return _read("games.csv")


def game_tracking(season: int, usecols: list[str] | None = None, chunksize: int | None = None):
    """In-game tracking for one season. Large: pass usecols and/or chunksize."""
    if season not in TRACKING_SEASONS:
        raise ValueError(f"season must be one of {TRACKING_SEASONS}")
    return _read(f"game_tracking_{season}.csv", usecols=usecols, chunksize=chunksize)
