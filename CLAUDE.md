# CLAUDE.md — NFL Big Data Bowl 2027 entry

Kevin's Open Track entry. Deadline **Jan 6, 2027, 11:59 PM UTC**. Writeup ≤ 2,000 words, < 10 figures/tables, attached public Kaggle notebook, must link Combine tracking to regular-season performance. Judged by NFL team analysts: Football 30 / Data Science 30 / Writeup 20 / Viz 20.

## Environment

- Windows. Use the conda env `bdb27` (Python 3.12): `conda activate bdb27`. Don't install into `base` — it's old.
- Data: `data/raw/nfl-big-data-bowl-2027/*.csv` (git-ignored, CC BY-NC, never commit). Set `BDB27_DATA` to that folder, e.g. PowerShell: `$env:BDB27_DATA = "data\raw\nfl-big-data-bowl-2027"`.
- Kaggle token lives in `~/.kaggle/access_token`. Never read, print or commit it.
- Tests: `pytest` (synthetic data, no CSVs needed). Run before every commit.
- Main run: `python scripts/run_wr_analysis.py --boot 500` → tables in `reports/` (git-ignored).

## Code map

- `src/bdb27/cuts.py` — cut detection from x/y at 10 Hz; same code for Combine drills and in-game routes.
- `src/bdb27/combine_features.py` — `combine_cuts`, `player_profiles`, `drill_adjusted_profile` (first cut per rep only, z-scored within drill).
- `src/bdb27/game_outcomes.py` — `wr_routes` (separation per route), `db_coverage_snaps`, `snap_to_throw`, `game_route_cuts`.
- `src/bdb27/model.py` — draft-capital controls, selection IPW, WLS with player-clustered SEs, cluster bootstrap, shrunk player effects. Pure numpy/sklearn (statsmodels may be unavailable).

## Data facts learned

- 510 players; 106 WR, 60 CB. Combine WR drills: gauntlet + ~14 routes; most detectable cuts come from CURL_ROUTE_RIGHT, COMEBACK_ROUTE_RIGHT, SLOT_STRIKE_ROUTE_LEFT.
- In curl/comeback reps the 2nd detected cut is the post-catch turn (entry ≈ 3.5 yd/s) — use only the first cut per rep.
- ~70% of WRs skipped the 3-cone and ~64% the shuttle; don't require them as controls (forty is imputed + `forty_missing` flag).
- Separation at throw: mean 3.1 yd, SD 2.1. 76 WRs have ≥ 50 routes and a Combine profile (~32K routes).
- Game tracking files are large (2023: 335 MB, 2024: 718 MB, 2025: 1.0 GB) — read with `usecols` + `chunksize`.

## Results so far (WR, adjusted + IPW, per 1 SD of Combine metric)

| Metric | All routes | Stop routes (hitch/curl/comeback/out) |
| --- | --- | --- |
| Speed retained through break | −0.025 [−0.066, 0.015] | −0.030 [−0.076, 0.016] |
| Deceleration into break | +0.015 [−0.029, 0.059] | **+0.047 [−0.000, 0.094]** |
| Acceleration out | +0.005 [−0.031, 0.041] | −0.014 [−0.060, 0.032] |

- Faster 40 → more separation, even after draft capital.
- Combine break metrics have split-half reliability ≈ 0.4 (≈ 3 break reps per WR), which caps predictive power.
- Treat the decel/stop-route signal as a hypothesis (one of ~12 tests), not a finding.

## Drill translation (scripts/run_game_breaks.py → reports/wr_drill_translation.csv)

- Play-by-play route labels have no CURL/COMEBACK (folded into HITCH); stop routes = HITCH, OUT.
- Stop routes are thrown on the break: snap→throw is ~2.7 s median and the break lands ~0.3 s *after* `pass_forward`. Break window = snap → throw + 1.0 s (HITCH detection 22% → 70%). Outs are rounded (median turn ~67°), so break cutoff is 60°.
- 4,401 stop-route breaks; 73 WRs with ≥ 10 breaks + Combine profile. Game decel split-half reliability ≈ 0.48; game speed retained ≈ 0.08 (not a stable trait in games).
- Combine → game, per 1 SD, adjusted + IPW: decel +0.041 SD [−0.011, +0.100] (player r +0.08); speed retained +0.038 [−0.009, +0.084]; accel out −0.027 [−0.092, +0.062]. All null.
- Harder in-game decel goes with *less* separation (−0.21 yd/SD), but separation is measured at `pass_forward`, usually before the break ends, so that link is not causal evidence either way.

## Next step (agreed direction)

Drill translation: measure the same break metrics on in-game routes (`game_route_cuts` on snap→throw frames, by route type) and test whether Combine decel predicts in-game decel on stop routes. Larger N per player, less confounded than separation. Then decide the writeup's headline. CB side uses in-game cut metrics too (rookie CBs' opponents aren't tracked).

## Conventions

- Commit small, descriptive messages; push to `origin main`.
- Keep outputs reproducible from scripts; notebooks for exploration and the final public Kaggle notebook.
- Report effects with intervals and say plainly when something is null.
