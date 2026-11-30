"""In-game outcomes for the WR/CB study.

Receivers: separation from the nearest defender when the ball is thrown,
per route run (targeted or not, where recorded). This is the cleanest
play-level link from route-running movement to on-field results.

Corners: the competition only tracks the rookie cohort, so a rookie
corner's coverage partner is usually not in the data and "separation
allowed" cannot be computed directly. Instead we score the corner's own
movement: the same cut metrics measured on the corner's in-game reactions
between the snap and the throw (see `game_route_cuts`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .cuts import cuts_by_group

WR_ALIGNMENTS = {"WR", "SWR", "LWR", "RWR", "SLOTWR"}
DB_ALIGNMENTS = {"CB", "LCB", "RCB", "SCB", "DB", "NB"}


def season_from_game_id(game_id: pd.Series) -> pd.Series:
    """game_id is YYYYMMDD##; games in Jan-Feb belong to the prior season."""
    gid = game_id.astype("int64").astype(str)
    year = gid.str[:4].astype(int)
    month = gid.str[4:6].astype(int)
    return np.where(month <= 2, year - 1, year)


def wr_routes(player_play: pd.DataFrame, players: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per rookie-receiver route with a recorded separation."""
    pp = player_play
    is_wr = pp["lined_up_position"].isin(WR_ALIGNMENTS)
    if players is not None:
        wr_ids = set(players.loc[players["nfl_position"] == "WR", "nfl_id"])
        is_wr = is_wr | pp["nfl_id"].isin(wr_ids)
    keep = (
        is_wr
        & pp["route_ran"].notna()
        & pp["separation_at_pass_forward"].notna()
        & (pp["play_nullified_by_penalty"].fillna("N") != "Y")
    )
    cols = [
        "game_id", "play_id", "nfl_id", "route_ran", "separation_at_pass_forward",
        "cushion", "pass_length", "target", "team_coverage_man_zone",
        "team_coverage_type", "down", "yards_to_go", "in_motion_at_ball_snap",
        "receiver_alignment", "expected_points_added",
    ]
    out = pp.loc[keep, [c for c in cols if c in pp.columns]].copy()
    out = out.rename(columns={"separation_at_pass_forward": "separation"})
    out["season"] = season_from_game_id(out["game_id"])
    out["is_man"] = (out["team_coverage_man_zone"] == "MAN_COVERAGE").astype(int)
    return out.reset_index(drop=True)


def db_coverage_snaps(player_play: pd.DataFrame, players: pd.DataFrame | None = None) -> pd.DataFrame:
    """Rookie corners' pass-coverage snaps (not blitzing), with assignment."""
    pp = player_play
    is_db = pp["lined_up_position"].isin(DB_ALIGNMENTS)
    if players is not None:
        cb_ids = set(players.loc[players["nfl_position"].isin(["CB", "DB"]), "nfl_id"])
        is_db = is_db | pp["nfl_id"].isin(cb_ids)
    keep = is_db & pp["pass_result"].notna() & (pp["blitzing"].fillna(False) == False)  # noqa: E712
    cols = ["game_id", "play_id", "nfl_id", "coverage_assignment", "coverage_assignment_at_snap",
            "team_coverage_man_zone", "pass_result", "pass_length", "expected_points_added"]
    out = pp.loc[keep, [c for c in cols if c in pp.columns]].copy()
    out["season"] = season_from_game_id(out["game_id"])
    return out.reset_index(drop=True)


def snap_to_throw(tracking: pd.DataFrame) -> pd.DataFrame:
    """Keep each player-play's frames from ball_snap through pass_forward."""
    t = tracking.sort_values(["game_id", "play_id", "nfl_id", "time"])
    ev = t["event"].fillna("")
    snap = ev.eq("ball_snap").groupby([t["game_id"], t["play_id"], t["nfl_id"]]).cumsum() > 0
    thrown = ev.eq("pass_forward").groupby([t["game_id"], t["play_id"], t["nfl_id"]]).cumsum()
    # include the pass_forward frame itself, drop everything after it
    after = thrown.groupby([t["game_id"], t["play_id"], t["nfl_id"]]).shift(fill_value=0) > 0
    return t[snap & ~after]


def game_route_cuts(tracking: pd.DataFrame, **kwargs) -> pd.DataFrame:
    """Cuts made between snap and throw, one row per cut per player-play."""
    return cuts_by_group(snap_to_throw(tracking), ["game_id", "play_id", "nfl_id"], **kwargs)
