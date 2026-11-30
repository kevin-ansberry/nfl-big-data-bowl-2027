"""Drill translation: does a receiver's Combine break show up in his routes?

    python scripts/run_game_breaks.py              # cached game breaks if present
    python scripts/run_game_breaks.py --rebuild    # re-read the game tracking (slow)

Measures the same break metrics (cuts.detect_cuts) on every rookie WR route
between snap and throw, keeps the sharpest cut as the route's break, then
asks, on stop routes (HITCH/OUT), whether Combine break metrics predict the
in-game ones. Writes tables to reports/.
"""
from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from bdb27 import data
from bdb27.game_outcomes import (
    STOP_ROUTES, TRACKING_COLS, filter_tracking_chunks, route_breaks, split_half_reliability, wr_routes,
)
from bdb27.model import cluster_bootstrap, fit_separation, selection_weights
from bdb27.wr_cohort import build_wr_cohort

REPORTS = Path(__file__).resolve().parents[1] / "reports"
BREAKS_CSV = REPORTS / "wr_game_breaks.csv"
METRICS = ["speed_retained", "decel_in", "accel_out"]
CONTROLS = ["log_pick", "undrafted", "forty_filled", "forty_missing"]
CATEGORICAL = ["route_ran", "season"]
MIN_BREAK_DEG = 60.0  # outs are often rounded (median turn ~75 deg), hitches ~100
# Stop routes are thrown on the break, so the break often finishes after
# pass_forward; keep 1 s after the throw (2023 HITCH detection: 22% -> 72%).
POST_THROW_FRAMES = 10
MIN_POST_FRAMES = 10  # accel_out needs the full 1 s after the break inside the window
MIN_STOP_BREAKS = 10
# Some bootstrap resamples give a non-PSD cluster covariance (NaN SE); only the coefficient is used.
warnings.filterwarnings("ignore", "invalid value encountered in sqrt", RuntimeWarning)


def build_breaks(routes: pd.DataFrame, chunksize: int) -> pd.DataFrame:
    out = []
    for season in data.TRACKING_SEASONS:
        keys = routes[routes["season"] == season]
        t0 = time.time()
        chunks = data.game_tracking(season, usecols=TRACKING_COLS, chunksize=chunksize)
        frames = filter_tracking_chunks(chunks, keys)
        b = route_breaks(frames, post_throw_frames=POST_THROW_FRAMES)
        print(f"  {season}: {len(keys):,} routes -> {len(b):,} with a break ({time.time() - t0:.0f}s)")
        out.append(b)
    return pd.concat(out, ignore_index=True)


def zscore_within(df: pd.DataFrame, col: str, by: str = "route_ran") -> pd.Series:
    g = df.groupby(by)[col]
    return (df[col] - g.transform("mean")) / g.transform("std")


def main(rebuild: bool, n_boot: int, chunksize: int) -> None:
    REPORTS.mkdir(exist_ok=True)
    players = data.players()
    routes = wr_routes(data.player_play(), players)

    if rebuild or not BREAKS_CSV.exists():
        print(f"Games: detecting route breaks (snap -> throw + {POST_THROW_FRAMES / 10:.1f} s) ...")
        breaks = build_breaks(routes, chunksize)
        breaks.to_csv(BREAKS_CSV, index=False)
    else:
        breaks = pd.read_csv(BREAKS_CSV)
        print(f"Games: {len(breaks):,} cached route breaks from {BREAKS_CSV.name}")
    b = breaks.merge(routes, on=["game_id", "play_id", "nfl_id"])

    print("\nBreak found, by route type (share of routes; median turn, decel, break time):")
    found = b.groupby("route_ran").agg(
        breaks=("turn_deg", "size"), turn=("turn_deg", "median"),
        decel=("decel_in", "median"), break_s=("break_s", "median"),
        vs_throw=("break_vs_throw_s", "median"),
    )
    found["share"] = found["breaks"] / routes.groupby("route_ran").size()
    print(found.sort_values("breaks", ascending=False).round(2).to_string())

    # Stop routes, real breaks only; accel_out only where the throw didn't cut it off.
    s = b[b["route_ran"].isin(STOP_ROUTES) & (b["turn_deg"] >= MIN_BREAK_DEG)].copy()
    s.loc[s["post_frames"] < MIN_POST_FRAMES, "accel_out"] = np.nan
    for m in METRICS:
        s[f"game_z_{m}"] = zscore_within(s, m)
    q = s["break_vs_throw_s"].quantile([0.1, 0.5, 0.9]).round(1).tolist()
    print(f"\nStop routes: break minus throw time (s), 10/50/90th pct: {q}")
    print(f"Stop routes: {len(s):,} breaks >= {MIN_BREAK_DEG:.0f} deg from {s['nfl_id'].nunique()} receivers")

    print("Combine: detecting cuts ...")
    cohort, _ = build_wr_cohort(players)
    n_stop = s.groupby("nfl_id").size()
    cohort["stop_breaks"] = cohort["nfl_id"].map(n_stop).fillna(0).astype(int)
    has_combine = cohort[[f"cod_adj_{m}" for m in METRICS]].notna().all(axis=1)
    in_sample = (cohort["stop_breaks"] >= MIN_STOP_BREAKS) & has_combine
    cohort["ipw"] = selection_weights(cohort, in_sample, ["log_pick", "undrafted", "forty_filled", "ngs_athleticism_score"])
    print(f"  {int(in_sample.sum())} of {len(cohort)} receivers have >= {MIN_STOP_BREAKS} stop-route breaks and a Combine profile")

    d = s.merge(cohort[in_sample], on="nfl_id")

    # Reliability of each in-game metric as a per-player mean (Combine side is ~0.4).
    rel = {m: split_half_reliability(d, f"game_z_{m}") for m in METRICS}

    rows = []
    for m in METRICS:
        feat, out = f"cod_adj_{m}", f"game_z_{m}"
        fit_fn = lambda x, feat=feat, out=out: fit_separation(x, feat, CONTROLS, CATEGORICAL, outcome=out)  # noqa: E731
        naive = fit_separation(d, feat, [], CATEGORICAL, weight_col=None, outcome=out)
        fit = fit_fn(d)
        boot = cluster_bootstrap(d, fit_fn, feat, n_boot=n_boot)
        lo, hi = np.percentile(boot, [2.5, 97.5]) if len(boot) else (np.nan, np.nan)
        # player-level correlation of Combine vs. game metric
        pl = d.groupby("nfl_id").agg(game=(out, "mean"), combine=(feat, "first"))
        rows.append({
            "metric": m, "naive": naive.coef[feat], "adjusted": fit.coef[feat], "se": fit.se[feat],
            "boot_lo": lo, "boot_hi": hi, "player_r": pl["game"].corr(pl["combine"]),
            "game_reliability": rel[m], "routes": fit.n_obs, "receivers": fit.n_clusters,
        })
    res = pd.DataFrame(rows)
    res.to_csv(REPORTS / "wr_drill_translation.csv", index=False)

    # Does the in-game break matter? Separation on the same stop routes vs. that route's break.
    sep = []
    for m in METRICS:
        f = fit_separation(d, f"game_z_{m}", [], CATEGORICAL, weight_col=None)
        sep.append({"metric": m, "coef": f.coef[f"game_z_{m}"], "se": f.se[f"game_z_{m}"], "routes": f.n_obs})
    sep = pd.DataFrame(sep)
    sep.to_csv(REPORTS / "wr_break_vs_separation.csv", index=False)

    print("\nIn-game break metric (SD, within route type) per 1 SD of the Combine metric, stop routes")
    for r in res.itertuples():
        print(f"  {r.metric:15s} naive {r.naive:+.3f}  adjusted+IPW {r.adjusted:+.3f} "
              f"[{r.boot_lo:+.3f}, {r.boot_hi:+.3f}]  player r {r.player_r:+.2f}  "
              f"game reliability {r.game_reliability:.2f}")
    print(f"  {res['routes'].iloc[0]:,} routes, {res['receivers'].iloc[0]} receivers, {n_boot} bootstrap draws")
    print("\nSeparation (yd) per 1 SD of that route's in-game break metric (route + season FE, no player controls)")
    for r in sep.itertuples():
        print(f"  {r.metric:15s} {r.coef:+.3f}  (SE {r.se:.3f}, {r.routes:,} routes)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--chunksize", type=int, default=2_000_000)
    a = ap.parse_args()
    main(a.rebuild, a.boot, a.chunksize)
