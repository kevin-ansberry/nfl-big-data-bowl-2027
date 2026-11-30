"""End-to-end WR analysis: Combine cut quality -> in-game separation.

    python scripts/run_wr_analysis.py            # uses data/raw or BDB27_DATA
    python scripts/run_wr_analysis.py --boot 1000

Writes tables to reports/ and prints the headline effect.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from bdb27 import data
from bdb27.combine_features import (
    WR_CB_DRILLS, AGILITY_DRILLS, combine_cuts, drill_adjusted_profile, player_profiles,
)
from bdb27.game_outcomes import wr_routes
from bdb27.model import (
    cluster_bootstrap, design_matrix, draft_capital, fit_separation,
    selection_weights, shrunk_player_effects,
)

REPORTS = Path(__file__).resolve().parents[1] / "reports"
FEATURE = "cod_adj_speed_retained"
# Hard-stop routes every WR runs at the Combine; most detected cuts come from these.
BREAK_DRILLS = ["CURL_ROUTE_RIGHT", "COMEBACK_ROUTE_RIGHT", "SLOT_STRIKE_ROUTE_LEFT"]
# 3-cone/shuttle are left out on purpose: ~70% of receivers skip them, while
# every receiver has route-drill tracking. Forty is imputed with a flag.
CONTROLS = ["log_pick", "undrafted", "forty_filled", "forty_missing", "cushion", "pass_length", "is_man"]
CATEGORICAL = ["route_ran", "season"]
MIN_ROUTES = 50


def main(n_boot: int) -> None:
    REPORTS.mkdir(exist_ok=True)
    players = data.players()
    wr = players[players["nfl_position"] == "WR"]

    print("Combine: detecting cuts ...")
    tracking = data.combine_tracking(WR_CB_DRILLS + AGILITY_DRILLS)
    tracking = tracking[tracking["nfl_id"].isin(wr["nfl_id"])]
    cuts = combine_cuts(tracking)
    cuts.to_csv(REPORTS / "wr_combine_cuts.csv", index=False)
    prof = player_profiles(cuts).merge(drill_adjusted_profile(cuts, BREAK_DRILLS), on="nfl_id", how="left")
    print(f"  {len(cuts):,} cuts, {len(prof)} receivers with a profile")

    combine = data.combine_results()[["nfl_id", "forty", "three_cone", "short_shuttle", "ngs_athleticism_score"]]
    cohort = wr[["nfl_id", "display_name"]].merge(draft_capital(players), on="nfl_id")
    cohort = cohort.merge(combine, on="nfl_id", how="left").merge(prof, on="nfl_id", how="left")
    cohort["forty_missing"] = cohort["forty"].isna().astype(int)
    cohort["forty_filled"] = cohort["forty"].fillna(cohort["forty"].median())

    print("Games: building route table ...")
    routes = wr_routes(data.player_play(), players)
    n_routes = routes.groupby("nfl_id").size()
    cohort["routes"] = cohort["nfl_id"].map(n_routes).fillna(0).astype(int)
    in_sample = (cohort["routes"] >= MIN_ROUTES) & cohort[FEATURE].notna()
    cohort["ipw"] = selection_weights(cohort, in_sample, ["log_pick", "undrafted", "forty_filled", "ngs_athleticism_score"])
    print(f"  {int(in_sample.sum())} of {len(cohort)} receivers have >= {MIN_ROUTES} routes and a Combine profile")
    cohort.to_csv(REPORTS / "wr_cohort.csv", index=False)

    d = routes.merge(cohort[in_sample], on="nfl_id")
    fit_fn = lambda x: fit_separation(x, FEATURE, CONTROLS, CATEGORICAL)  # noqa: E731
    naive = fit_separation(d, FEATURE, [], ["route_ran"], weight_col=None)
    fit = fit_fn(d)
    table = fit.table
    table.to_csv(REPORTS / "wr_separation_model.csv")

    boot = cluster_bootstrap(d, fit_fn, FEATURE, n_boot=n_boot)
    lo, hi = np.percentile(boot, [2.5, 97.5])

    # Player leaderboard: separation beyond what draft slot, speed and usage predict
    dd = d.dropna(subset=["separation", FEATURE] + CONTROLS).copy()
    dd[FEATURE] = (dd[FEATURE] - dd[FEATURE].mean()) / dd[FEATURE].std(ddof=0)
    X = design_matrix(dd, [FEATURE] + CONTROLS, CATEGORICAL)
    dd["resid"] = dd["separation"] - X.to_numpy() @ fit.coef[X.columns].to_numpy()
    board = shrunk_player_effects(dd).merge(cohort[["nfl_id", "display_name", FEATURE]], on="nfl_id")
    board.sort_values("effect", ascending=False).to_csv(REPORTS / "wr_player_effects.csv", index=False)

    print("\nSeparation (yards) per 1 SD of Combine speed retained through breaks (route-adjusted)")
    print(f"  naive (routes only):        {naive.coef[FEATURE]:+.3f}  (SE {naive.se[FEATURE]:.3f})")
    print(f"  adjusted + IPW:             {fit.coef[FEATURE]:+.3f}  (SE {fit.se[FEATURE]:.3f})")
    print(f"  player bootstrap 95% CI:    [{lo:+.3f}, {hi:+.3f}]  ({len(boot)} draws)")
    print(f"  {fit.n_obs:,} routes, {fit.n_clusters} receivers")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=500)
    main(ap.parse_args().boot)
