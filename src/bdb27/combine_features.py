"""Per-player change-of-direction profiles from Combine tracking.

Uses the position drills for receivers and defensive backs plus the two
agility drills every prospect runs (3-cone and short shuttle).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .cuts import cuts_by_group

WR_CB_DRILLS = ["SKILL_DRILLS_WR", "SKILL_DRILLS_DB", "SKILL_DRILLS_TE"]
AGILITY_DRILLS = ["THREE_CONE_DRILL", "SHORT_SHUTTLE"]
METRICS = ["speed_retained", "decel_in", "accel_out", "recover_time", "entry_speed"]

# Sharp cuts (comebacks, curls, outs at 90+ degrees) stress deceleration far
# more than rounded breaks, so they are summarized separately.
SHARP_DEG = 90.0


def combine_cuts(tracking: pd.DataFrame, drill_types: list[str] | None = None) -> pd.DataFrame:
    """One row per detected cut, keyed by player, drill and attempt."""
    drill_types = drill_types or WR_CB_DRILLS + AGILITY_DRILLS
    frames = tracking[(tracking["entity_type"] == "PLAYER") & tracking["drill_type"].isin(drill_types)]
    keys = ["nfl_id", "draft_year", "drill_type", "drill_name", "event_id", "attempt"]
    return cuts_by_group(frames, keys)


def player_profiles(cuts: pd.DataFrame, min_cuts: int = 3) -> pd.DataFrame:
    """Aggregate cuts to one row per player.

    Medians (typical cut) and an 80th-percentile "best" for speed retained,
    overall and for sharp cuts only, plus the cut count so thin profiles can
    be filtered or down-weighted.
    """
    if cuts.empty:
        return pd.DataFrame()
    c = cuts.copy()
    c["sharp"] = c["turn_deg"] >= SHARP_DEG

    def summarize(g: pd.DataFrame) -> pd.Series:
        s = {f"cod_{m}_med": g[m].median() for m in METRICS}
        s["cod_speed_retained_p80"] = g["speed_retained"].quantile(0.8)
        sharp = g[g["sharp"]]
        for m in ["speed_retained", "decel_in", "accel_out"]:
            s[f"cod_sharp_{m}_med"] = sharp[m].median() if len(sharp) else np.nan
        s["cod_n_cuts"] = len(g)
        s["cod_n_sharp"] = len(sharp)
        s["cod_n_attempts"] = g["event_id"].nunique()
        return pd.Series(s)

    prof = c.groupby("nfl_id").apply(summarize, include_groups=False).reset_index()
    return prof[prof["cod_n_cuts"] >= min_cuts].reset_index(drop=True)


def drill_adjusted_profile(
    cuts: pd.DataFrame,
    drill_names: list[str] | None = None,
    metrics: tuple[str, ...] = ("speed_retained", "decel_in", "accel_out"),
    min_cuts: int = 2,
    first_cut_only: bool = True,
) -> pd.DataFrame:
    """Per-player cut quality relative to everyone who ran the same route.

    Each cut's metric is z-scored within its drill_name (a comeback and a
    curl stress the break differently), then averaged per player. With
    first_cut_only, only the first cut of each rep is used: in route drills
    that is the break itself, while later "cuts" are slow turns after the
    catch. Returns cod_adj_<metric> columns and cod_adj_n_cuts.
    """
    c = cuts if drill_names is None else cuts[cuts["drill_name"].isin(drill_names)]
    c = c.copy()
    if first_cut_only:
        c = c[c.groupby("event_id").cumcount() == 0]
    cols = []
    for m in metrics:
        g = c.groupby("drill_name")[m]
        c[f"cod_adj_{m}"] = (c[m] - g.transform("mean")) / g.transform("std")
        cols.append(f"cod_adj_{m}")
    prof = c.groupby("nfl_id")[cols].mean()
    prof["cod_adj_n_cuts"] = c.groupby("nfl_id").size()
    return prof[prof["cod_adj_n_cuts"] >= min_cuts].reset_index()


def straight_line_profile(tracking: pd.DataFrame) -> pd.DataFrame:
    """Top speed and peak acceleration from the 40-yard dash tracking."""
    f = tracking[(tracking["entity_type"] == "PLAYER") & (tracking["drill_type"] == "FORTY_YARD_DASH")]
    if f.empty:
        return pd.DataFrame(columns=["nfl_id", "forty_top_speed", "forty_peak_accel"])
    rows = []
    for (pid, eid), g in f.sort_values("time").groupby(["nfl_id", "event_id"]):
        s = g["s"].to_numpy(float)
        a = np.gradient(s, 0.1) if len(s) > 2 else np.array([np.nan])
        rows.append({"nfl_id": pid, "top": np.nanmax(s), "acc": np.nanmax(a)})
    r = pd.DataFrame(rows).groupby("nfl_id").max()
    return r.rename(columns={"top": "forty_top_speed", "acc": "forty_peak_accel"}).reset_index()
