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

Download the competition CSVs from the [Kaggle data page](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027/data) (rules must be accepted first) into `data/raw/`. The data is licensed CC BY-NC 4.0 and is **not** committed to this repo.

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
src/bdb27/         reusable code: loading, Combine features, game outcomes, models
reports/figures/   charts for the writeup
writeup/           writeup drafts (Markdown)
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Analysis approach (working)

- Derive movement features from Combine tracking (acceleration, deceleration, change-of-direction, first-step burst) for a focused position group and drill.
- Link them to play-level in-game outcomes for the same players.
- Correct for opportunity/selection bias — higher draft picks get more snaps and easier usage — using draft capital controls and inverse-probability weighting, so results show what tracking adds beyond draft slot and stopwatch times.
- Report uncertainty (bootstrap intervals, player-level shrinkage) given ~150–200 players per position group.
