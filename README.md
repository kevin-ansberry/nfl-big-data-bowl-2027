# NFL Big Data Bowl 2027 — Combine Tracking to NFL Performance

Kevin Ansberry's entry for the [NFL Big Data Bowl 2027](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027) (Open Track).

**Challenge:** link 10 Hz NFL Scouting Combine sensor tracking to regular-season NFL game performance, with insights coaches, scouts and front offices can act on.

**Deadline:** January 6, 2027, 11:59 PM UTC

## Submission requirements

- Kaggle Writeup: at most 2,000 words and fewer than 10 tables or figures
- Attached public Kaggle notebook
- Must use the player tracking data and explicitly link Combine tracking to regular-season performance (pass/fail)

Judged by NFL team analysts: Football 30% · Data Science 30% · Writeup 20% · Data Visualization 20%.

## Data

First accept the competition rules on the [Kaggle data page](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027/data) and save a Kaggle API token (Kaggle → Settings → API → Create New Token) to `~/.kaggle/access_token` or the `KAGGLE_API_TOKEN` environment variable — never commit it. The loaders then fetch and cache the files on first use with `kagglehub`; or copy the CSVs into `data/raw/`, or point `BDB27_DATA` at any folder holding them. The data is licensed CC BY-NC 4.0 and is **not** committed to this repo.

| File | Contents |
| --- | --- |
| `players.csv` | 510 rookie prospects (2023–2025 drafts): position, college, draft slot |
| `combine_results.csv` | Measurements, drill times, NGS athleticism/production scores |
| `combine_tracking.csv` | 10 Hz tracking of ~6,310 Combine drill attempts |
| `player_career_successes.csv` | Career snaps, games, starts, All-Pro and Pro Bowl honors |
| `player_play.csv` | ~316K player-play records with NGS metrics (separation, pressure, get-off, EPA, coverage) |
| `games.csv` | 1,002 games, 2023–2025 |
| `game_tracking_{2023,2024,2025}.csv` | 10 Hz in-game tracking for the rookie cohort |

## Layout

```
data/raw/          competition CSVs (git-ignored)
data/processed/    derived features (git-ignored)
notebooks/         exploration and the public submission notebook
src/bdb27/         reusable code
  data.py            loaders (work on Kaggle or locally)
  cuts.py            cut detection, shared by Combine drills and in-game routes
  combine_features.py per-player change-of-direction profiles
  game_outcomes.py   WR route separation, DB coverage snaps, in-game cuts
  model.py           draft-capital controls, IPW, clustered WLS, bootstrap, shrinkage
scripts/           end-to-end runs (run_wr_analysis.py)
tests/             synthetic-data tests (pytest)
reports/           output tables (git-ignored) and figures
writeup/           writeup drafts (Markdown)
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest                                   # synthetic-data tests
python scripts/run_wr_analysis.py        # needs the CSVs in data/raw/
```

## Current angle: WR/CB change of direction

**Question:** do receivers who keep their speed through cuts in Combine drills create more separation in NFL games, beyond what draft slot and stopwatch times already say?

- **Combine metric:** cuts detected in WR/DB position drills and agility drills; per cut we measure speed retained through the break, deceleration in, acceleration out and time to recover to 90% of entry speed.
- **Outcome:** separation from the nearest defender at the throw, per route.
- **Corners:** rookie CBs' coverage partners usually aren't tracked, so their outcome is the same cut metrics measured on their own in-game reactions between snap and throw.

## Method notes

- Derive movement features from Combine tracking (acceleration, deceleration, change-of-direction, first-step burst) for a focused position group and drill.
- Link them to play-level in-game outcomes for the same players.
- Correct for opportunity/selection bias — higher draft picks get more snaps and easier usage — using draft capital controls and inverse-probability weighting, so results show what tracking adds beyond draft slot and stopwatch times.
- Report uncertainty (bootstrap intervals, player-level shrinkage) given ~150–200 players per position group.
