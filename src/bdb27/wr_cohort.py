"""The WR cohort table shared by the analysis scripts: one row per drafted or
signed receiver with draft capital, stopwatch results and Combine cut
profiles."""
from __future__ import annotations

import pandas as pd

from . import data
from .combine_features import (
    AGILITY_DRILLS, WR_CB_DRILLS, combine_cuts, drill_adjusted_profile, player_profiles,
)
from .model import draft_capital

# Hard-stop routes every WR runs at the Combine; most detected cuts come from these.
BREAK_DRILLS = ["CURL_ROUTE_RIGHT", "COMEBACK_ROUTE_RIGHT", "SLOT_STRIKE_ROUTE_LEFT"]


def build_wr_cohort(players: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (cohort, combine cuts) for every WR in players."""
    wr = players[players["nfl_position"] == "WR"]
    tracking = data.combine_tracking(WR_CB_DRILLS + AGILITY_DRILLS)
    tracking = tracking[tracking["nfl_id"].isin(wr["nfl_id"])]
    cuts = combine_cuts(tracking)
    prof = player_profiles(cuts).merge(drill_adjusted_profile(cuts, BREAK_DRILLS), on="nfl_id", how="left")

    combine = data.combine_results()[["nfl_id", "forty", "three_cone", "short_shuttle", "ngs_athleticism_score"]]
    cohort = wr[["nfl_id", "display_name"]].merge(draft_capital(players), on="nfl_id")
    cohort = cohort.merge(combine, on="nfl_id", how="left").merge(prof, on="nfl_id", how="left")
    cohort["forty_missing"] = cohort["forty"].isna().astype(int)
    cohort["forty_filled"] = cohort["forty"].fillna(cohort["forty"].median())
    return cohort, cuts
