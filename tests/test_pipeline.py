import numpy as np
import pandas as pd
import pytest

from bdb27.cuts import detect_cuts
from bdb27.combine_features import combine_cuts, player_profiles
from bdb27.game_outcomes import season_from_game_id, snap_to_throw, wr_routes
from bdb27.model import cluster_bootstrap, fit_separation, selection_weights, wls_cluster

HZ = 10


def path_with_cut(entry=8.0, apex=3.0, exit_=7.0, turn_deg=90.0, seed=None):
    """Run along +x, slow into a cut, turn by turn_deg, speed back up."""
    speeds = np.concatenate([
        np.full(15, entry),
        np.linspace(entry, apex, 6),
        np.linspace(apex, exit_, 8),
        np.full(12, exit_),
    ])
    turn_at = 15 + 6
    heading = np.where(np.arange(len(speeds)) < turn_at, 0.0, np.radians(turn_deg))
    dx = speeds * np.cos(heading) / HZ
    dy = speeds * np.sin(heading) / HZ
    x, y = np.cumsum(dx), np.cumsum(dy)
    if seed is not None:
        rng = np.random.default_rng(seed)
        x, y = x + rng.normal(0, 0.01, len(x)), y + rng.normal(0, 0.01, len(y))
    return x, y


def test_single_sharp_cut_found_and_measured():
    x, y = path_with_cut()
    cuts = detect_cuts(x, y)
    assert len(cuts) == 1
    c = cuts.iloc[0]
    assert 70 <= c.turn_deg <= 100
    assert c.entry_speed == pytest.approx(8.0, abs=0.6)
    assert c.speed_retained < 0.75
    assert c.decel_in > 0 and c.accel_out > 0


def test_better_cut_retains_more_speed():
    tight = detect_cuts(*path_with_cut(apex=5.5)).iloc[0]
    sloppy = detect_cuts(*path_with_cut(apex=2.5)).iloc[0]
    assert tight.speed_retained > sloppy.speed_retained


def test_straight_line_and_noise_have_no_cuts():
    t = np.arange(40) / HZ
    assert detect_cuts(8 * t, np.zeros_like(t)).empty
    x, y = path_with_cut(turn_deg=0.0, seed=1)
    assert detect_cuts(x, y).empty


def test_season_from_game_id_handles_january_playoffs():
    s = season_from_game_id(pd.Series([2023091001, 2024011400, 2024090800]))
    assert list(s) == [2023, 2023, 2024]


def _tracking_frame(pid, event_id, x, y, drill="SKILL_DRILLS_WR"):
    n = len(x)
    return pd.DataFrame({
        "draft_year": 2024, "event_id": event_id, "nfl_id": pid, "entity_type": "PLAYER",
        "time": pd.date_range("2024-03-01", periods=n, freq="100ms"),
        "drill_type": drill, "drill_name": "WR_GAUNTLET", "attempt": 1, "x": x, "y": y,
    })


def test_combine_profiles_rank_players_by_cut_quality():
    frames = []
    for pid, apex in [(1, 5.5), (2, 2.5)]:
        for k in range(3):
            frames.append(_tracking_frame(pid, f"{pid}-{k}", *path_with_cut(apex=apex, seed=k)))
    prof = player_profiles(combine_cuts(pd.concat(frames)), min_cuts=3).set_index("nfl_id")
    assert prof.loc[1, "cod_speed_retained_med"] > prof.loc[2, "cod_speed_retained_med"]
    assert prof.loc[1, "cod_n_cuts"] == 3


def test_snap_to_throw_keeps_snap_through_pass_forward():
    ev = [None, "ball_snap", None, None, "pass_forward", None, "pass_arrived"]
    t = pd.DataFrame({"game_id": 1, "play_id": 1, "nfl_id": 7,
                      "time": pd.date_range("2024-09-08", periods=7, freq="100ms"),
                      "x": range(7), "y": 0.0, "event": ev})
    kept = snap_to_throw(t)
    assert list(kept["event"].fillna("")) == ["ball_snap", "", "", "pass_forward"]


def test_wr_routes_filters_and_renames():
    pp = pd.DataFrame({
        "game_id": [2024090800] * 3, "play_id": [1, 2, 3], "nfl_id": [10, 10, 11],
        "lined_up_position": ["WR", "WR", "CB"], "route_ran": ["SLANT", None, None],
        "separation_at_pass_forward": [2.1, 3.0, None], "play_nullified_by_penalty": ["N"] * 3,
        "team_coverage_man_zone": ["MAN_COVERAGE"] * 3, "cushion": [5, 5, 5], "pass_length": [8, 8, 8],
    })
    r = wr_routes(pp)
    assert len(r) == 1 and r.loc[0, "separation"] == 2.1 and r.loc[0, "is_man"] == 1


def _synthetic_routes(n_players=120, routes_each=40, effect=0.4, seed=0):
    rng = np.random.default_rng(seed)
    pid = np.repeat(np.arange(n_players), routes_each)
    cod = rng.normal(0, 1, n_players)
    log_pick = rng.uniform(0, np.log(260), n_players)
    player_re = rng.normal(0, 0.3, n_players)
    sep = 2.5 + effect * cod[pid] - 0.1 * log_pick[pid] + player_re[pid] + rng.normal(0, 1, len(pid))
    return pd.DataFrame({"nfl_id": pid, "separation": sep, "cod": cod[pid], "log_pick": log_pick[pid],
                         "route_ran": rng.choice(["GO", "SLANT", "OUT"], len(pid)), "ipw": 1.0})


def test_wls_cluster_recovers_effect_with_honest_se():
    d = _synthetic_routes()
    fit = fit_separation(d, "cod", ["log_pick"], ["route_ran"])
    t = fit.table.loc["cod"]
    assert t.ci_low < 0.4 < t.ci_high
    # clustered SE must be wider than the naive iid one
    naive = wls_cluster(d["separation"].to_numpy(), fit_X(d), np.ones(len(d)), np.arange(len(d)))
    assert fit.se["cod"] > naive.se["cod"]


def fit_X(d):
    from bdb27.model import design_matrix
    d = d.copy()
    d["cod"] = (d["cod"] - d["cod"].mean()) / d["cod"].std(ddof=0)
    return design_matrix(d, ["cod", "log_pick"], ["route_ran"])


def test_bootstrap_centers_on_effect():
    d = _synthetic_routes(n_players=60, routes_each=20)
    draws = cluster_bootstrap(d, lambda x: fit_separation(x, "cod", ["log_pick"], ["route_ran"]), "cod", n_boot=60)
    assert len(draws) >= 50 and 0.15 < np.median(draws) < 0.65


def test_selection_weights_upweight_underrepresented_players():
    rng = np.random.default_rng(0)
    cohort = pd.DataFrame({"log_pick": rng.uniform(0, 5.5, 400)})
    in_sample = pd.Series(rng.uniform(size=400) < 1 / (1 + np.exp(cohort["log_pick"] - 3)))
    w = selection_weights(cohort, in_sample, ["log_pick"])
    assert w[~in_sample].isna().all()
    late = w[in_sample & (cohort["log_pick"] > 4)].mean()
    early = w[in_sample & (cohort["log_pick"] < 2)].mean()
    assert late > early


def _game_play(pid, play_id, x, y, pre=5, throw_after=None):
    """Tracking for one route: `pre` stationary pre-snap frames, then the path."""
    n = len(x)
    xs = np.concatenate([np.full(pre, x[0]), x])
    ys = np.concatenate([np.full(pre, y[0]), y])
    ev = [None] * (pre + n)
    ev[pre] = "ball_snap"
    ev[pre + (throw_after if throw_after is not None else n - 1)] = "pass_forward"
    return pd.DataFrame({"game_id": 2024090800, "play_id": play_id, "nfl_id": pid,
                         "time": pd.date_range("2024-09-08", periods=pre + n, freq="100ms"),
                         "x": xs, "y": ys, "event": ev})


def test_route_breaks_picks_sharpest_cut_and_times_it():
    from bdb27.game_outcomes import route_breaks
    x, y = path_with_cut(turn_deg=150.0)
    b = route_breaks(_game_play(7, 1, x, y))
    assert len(b) == 1
    r = b.iloc[0]
    assert r.turn_deg > 120 and r.nfl_id == 7
    assert 1.5 <= r.break_s <= 2.5  # cut is ~2.1 s after the snap
    assert r.post_frames == len(x) - 1 - r.frame


def test_filter_tracking_chunks_reassembles_split_plays():
    from bdb27.game_outcomes import filter_tracking_chunks
    x, y = path_with_cut()
    t = pd.concat([_game_play(7, 1, x, y), _game_play(8, 1, x, y), _game_play(7, 2, x, y)])
    t = pd.concat([t, t.iloc[:3].assign(nfl_id=np.nan)])  # football rows
    chunks = [t.iloc[i:i + 17] for i in range(0, len(t), 17)]
    keys = pd.DataFrame({"game_id": [2024090800], "play_id": [1], "nfl_id": [7]})
    out = filter_tracking_chunks(chunks, keys)
    assert len(out) == len(x) + 5 and set(out["nfl_id"]) == {7}


def test_player_break_profile_ranks_harder_stoppers():
    from bdb27.game_outcomes import player_break_profile, route_breaks
    plays = []
    for pid, apex in [(1, 1.0), (2, 4.0)]:
        for k in range(4):
            plays.append(_game_play(pid, 10 * pid + k, *path_with_cut(apex=apex, turn_deg=150, seed=k)))
    b = route_breaks(pd.concat(plays)).assign(route_ran="HITCH")
    prof = player_break_profile(b).set_index("nfl_id")
    assert prof.loc[1, "game_adj_decel_in"] > prof.loc[2, "game_adj_decel_in"]
    assert prof.loc[1, "game_n_breaks"] == 4


def test_split_half_reliability_high_for_stable_trait():
    from bdb27.game_outcomes import split_half_reliability
    rng = np.random.default_rng(0)
    trait = rng.normal(0, 1, 80)
    d = pd.DataFrame({"nfl_id": np.repeat(np.arange(80), 20)})
    d["v"] = trait[d["nfl_id"]] + rng.normal(0, 1, len(d))
    assert split_half_reliability(d, "v") > 0.85  # true value 20/21
    d["v"] = rng.normal(0, 1, len(d))
    assert abs(split_half_reliability(d, "v")) < 0.3
