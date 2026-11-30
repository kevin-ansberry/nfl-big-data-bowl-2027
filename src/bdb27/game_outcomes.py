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


def snap_to_throw(tracking: pd.DataFrame, post_throw_frames: int = 0) -> pd.DataFrame:
    """Keep each player-play's frames from ball_snap through pass_forward,
    plus `post_throw_frames` frames after the throw (stop routes are often
    thrown on the break, so the break can finish after pass_forward)."""
    t = tracking.sort_values(["game_id", "play_id", "nfl_id", "time"])
    keys = [t["game_id"], t["play_id"], t["nfl_id"]]
    ev = t["event"].fillna("")
    snap = ev.eq("ball_snap").groupby(keys).cumsum() > 0
    thrown = ev.eq("pass_forward").groupby(keys).cumsum() > 0
    # frames since (and including) the pass_forward frame: 1, 2, ...
    since = thrown.astype(int).groupby(keys).cumsum()
    return t[snap & (since <= 1 + post_throw_frames)]


def game_route_cuts(tracking: pd.DataFrame, **kwargs) -> pd.DataFrame:
    """Cuts made between snap and throw, one row per cut per player-play."""
    return cuts_by_group(snap_to_throw(tracking), ["game_id", "play_id", "nfl_id"], **kwargs)


PLAY_KEYS = ["game_id", "play_id", "nfl_id"]
TRACKING_COLS = PLAY_KEYS + ["time", "x", "y", "event"]
# Routes whose break is a hard stop: the in-game analog of the Combine
# curl/comeback drills. The play-by-play has no CURL/COMEBACK label; those
# are folded into HITCH.
STOP_ROUTES = ["HITCH", "OUT"]


def filter_tracking_chunks(chunks, keys: pd.DataFrame) -> pd.DataFrame:
    """Concatenate only the rows of (game_id, play_id, nfl_id) in `keys`.

    `chunks` is any iterable of tracking DataFrames (e.g. pd.read_csv with
    chunksize), so a 1 GB season never sits in memory whole. Filtering
    before snap_to_throw means a play split across chunks is reassembled.
    """
    want = pd.MultiIndex.from_frame(keys[PLAY_KEYS].drop_duplicates().astype("int64"))
    parts = []
    for chunk in chunks:
        chunk = chunk[chunk["nfl_id"].notna()]
        idx = pd.MultiIndex.from_frame(chunk[PLAY_KEYS].astype("int64"))
        parts.append(chunk[idx.isin(want)])
    if not parts:
        return pd.DataFrame(columns=TRACKING_COLS)
    out = pd.concat(parts, ignore_index=True)
    out[PLAY_KEYS] = out[PLAY_KEYS].astype("int64")
    return out


def route_breaks(tracking: pd.DataFrame, post_throw_frames: int = 0, **kwargs) -> pd.DataFrame:
    """The break of each route: its sharpest cut between snap and throw
    (plus `post_throw_frames` after it).

    One row per player-play that has a detectable cut. Adds:
      break_s       seconds from snap to the break
      post_frames   frames left in the window after the break; accel_out/
                    recover_time are truncated when this is under ~10 (1 s)
      n_cuts        cuts detected on the route
    """
    st = snap_to_throw(tracking, post_throw_frames)
    cuts = cuts_by_group(st, PLAY_KEYS, **kwargs)
    if cuts.empty:
        return cuts.assign(break_s=[], post_frames=[], n_cuts=[])
    n_frames = st.groupby(PLAY_KEYS).size().rename("n_frames")
    throw = (st["event"].fillna("").eq("pass_forward").groupby([st[k] for k in PLAY_KEYS]).cumsum() == 0)
    throw_frame = throw.groupby([st[k] for k in PLAY_KEYS]).sum().rename("throw_frame")
    n_cuts = cuts.groupby(PLAY_KEYS).size().rename("n_cuts")
    best = cuts.loc[cuts.groupby(PLAY_KEYS)["turn_deg"].idxmax()]
    best = best.join(n_cuts, on=PLAY_KEYS).join(n_frames, on=PLAY_KEYS).join(throw_frame, on=PLAY_KEYS)
    best["break_s"] = best["frame"] / 10.0
    best["break_vs_throw_s"] = (best["frame"] - best["throw_frame"]) / 10.0
    best["post_frames"] = best["n_frames"] - 1 - best["frame"]
    return best.drop(columns=["n_frames", "throw_frame"]).reset_index(drop=True)


def player_break_profile(
    breaks: pd.DataFrame,
    metrics: tuple[str, ...] = ("speed_retained", "decel_in", "accel_out"),
    by: str = "route_ran",
    min_breaks: int = 1,
) -> pd.DataFrame:
    """Per-player in-game break quality, z-scored within route type.

    Mirrors combine_features.drill_adjusted_profile so the Combine and game
    numbers are on the same footing. Returns game_adj_<metric> and
    game_n_breaks.
    """
    b = breaks.copy()
    cols = []
    for m in metrics:
        g = b.groupby(by)[m]
        b[f"game_adj_{m}"] = (b[m] - g.transform("mean")) / g.transform("std")
        cols.append(f"game_adj_{m}")
    prof = b.groupby("nfl_id")[cols].mean()
    prof["game_n_breaks"] = b.groupby("nfl_id").size()
    return prof[prof["game_n_breaks"] >= min_breaks].reset_index()


def split_half_reliability(values: pd.DataFrame, col: str, seed: int = 0, n_splits: int = 50) -> float:
    """Spearman-Brown split-half reliability of a per-player mean of `col`.

    Each player's rows are randomly split in two; the correlation of the
    half means across players is stepped up to full length. Averaged over
    n_splits random splits.
    """
    rng = np.random.default_rng(seed)
    v = values[["nfl_id", col]].dropna()
    v = v[v.groupby("nfl_id")[col].transform("size") >= 2]
    rs = []
    for _ in range(n_splits):
        half = v.groupby("nfl_id")[col].transform(lambda s: rng.permutation(len(s)) % 2)
        m = v.groupby(["nfl_id", half])[col].mean().unstack()
        if m.shape[1] < 2 or len(m) < 3:
            return np.nan
        r = m[0].corr(m[1])
        rs.append(2 * r / (1 + r))
    return float(np.mean(rs))
