"""Change-of-direction ("cut") detection for 10 Hz tracking.

The same code scores a Combine drill attempt and an in-game route, so the
Combine metric and its on-field counterpart are measured identically.

A cut is a local peak in how sharply the velocity vector turns. Around each
cut we measure:

    entry_speed     peak speed in the second before the cut (yd/s)
    apex_speed      slowest speed through the cut (yd/s)
    exit_speed      peak speed in the second after the cut (yd/s)
    speed_retained  apex_speed / entry_speed (higher = less speed bled)
    decel_in        (entry - apex) / time from entry peak to apex (yd/s^2)
    accel_out       (exit - apex) / time from apex to exit peak (yd/s^2)
    recover_time    seconds from apex until speed is back to 90% of entry
                    (NaN if it never gets there in the window)
    turn_deg        angle between the velocity 0.3 s before and after

Velocity is computed from x/y positions rather than the `dir` and `s`
columns, so it does not depend on angle conventions that can differ
between the Combine and game feeds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HZ = 10.0
CUT_COLUMNS = [
    "frame",
    "turn_deg",
    "entry_speed",
    "apex_speed",
    "exit_speed",
    "speed_retained",
    "decel_in",
    "accel_out",
    "recover_time",
]


def _smooth(v: np.ndarray, window: int = 3) -> np.ndarray:
    if len(v) < window:
        return v.astype(float)
    kernel = np.ones(window) / window
    padded = np.pad(v.astype(float), (window // 2, window // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def velocity(x: np.ndarray, y: np.ndarray, hz: float = HZ) -> tuple[np.ndarray, np.ndarray]:
    """Smoothed velocity components (yd/s) from positions."""
    dt = 1.0 / hz
    vx = _smooth(np.gradient(np.asarray(x, float), dt))
    vy = _smooth(np.gradient(np.asarray(y, float), dt))
    return vx, vy


def turn_angle(vx: np.ndarray, vy: np.ndarray, k: int = 3) -> np.ndarray:
    """Angle (degrees) between velocity k frames before and k frames after each frame."""
    n = len(vx)
    out = np.full(n, np.nan)
    if n < 2 * k + 1:
        return out
    ax, ay = vx[: n - 2 * k], vy[: n - 2 * k]
    bx, by = vx[2 * k :], vy[2 * k :]
    dot = ax * bx + ay * by
    norm = np.hypot(ax, ay) * np.hypot(bx, by)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.clip(dot / norm, -1.0, 1.0)
    out[k : n - k] = np.degrees(np.arccos(cos))
    return out


def detect_cuts(
    x: np.ndarray,
    y: np.ndarray,
    hz: float = HZ,
    min_turn_deg: float = 45.0,
    min_entry_speed: float = 2.0,
    min_gap_s: float = 1.0,
    window_s: float = 1.0,
) -> pd.DataFrame:
    """Find cuts in one continuous trajectory and measure each one."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    vx, vy = velocity(x, y, hz)
    speed = np.hypot(vx, vy)
    turn = turn_angle(vx, vy)
    n = len(speed)
    w = int(round(window_s * hz))
    gap = int(round(min_gap_s * hz))

    # Candidate frames: local maxima of turn angle above the threshold.
    cand = [
        i
        for i in range(1, n - 1)
        if np.isfinite(turn[i])
        and turn[i] >= min_turn_deg
        and turn[i] >= np.nan_to_num(turn[i - 1], nan=-1)
        and turn[i] >= np.nan_to_num(turn[i + 1], nan=-1)
    ]
    # Keep the sharpest cut within each min_gap window.
    cand.sort(key=lambda i: -turn[i])
    chosen: list[int] = []
    for i in cand:
        if all(abs(i - j) >= gap for j in chosen):
            chosen.append(i)
    chosen.sort()

    rows = []
    for c in chosen:
        lo, hi = max(0, c - w), min(n - 1, c + w)
        half = max(1, w // 2)
        a_lo, a_hi = max(0, c - half), min(n - 1, c + half)
        apex = a_lo + int(np.argmin(speed[a_lo : a_hi + 1]))
        entry = lo + int(np.argmax(speed[lo : apex + 1]))
        exit_ = apex + int(np.argmax(speed[apex : hi + 1]))
        entry_speed, apex_speed, exit_speed = speed[entry], speed[apex], speed[exit_]
        if entry_speed < min_entry_speed:
            continue
        decel_in = (entry_speed - apex_speed) * hz / (apex - entry) if apex > entry else np.nan
        accel_out = (exit_speed - apex_speed) * hz / (exit_ - apex) if exit_ > apex else np.nan
        target = 0.9 * entry_speed
        after = np.nonzero(speed[apex : hi + 1] >= target)[0]
        recover_time = after[0] / hz if len(after) else np.nan
        rows.append(
            {
                "frame": c,
                "turn_deg": turn[c],
                "entry_speed": entry_speed,
                "apex_speed": apex_speed,
                "exit_speed": exit_speed,
                "speed_retained": apex_speed / entry_speed,
                "decel_in": decel_in,
                "accel_out": accel_out,
                "recover_time": recover_time,
            }
        )
    return pd.DataFrame(rows, columns=CUT_COLUMNS)


def cuts_by_group(
    frames: pd.DataFrame,
    keys: list[str],
    time_col: str = "time",
    **kwargs,
) -> pd.DataFrame:
    """Run detect_cuts on each trajectory (one group of `keys`), frames in time order."""
    out = []
    for key, g in frames.sort_values(keys + [time_col]).groupby(keys, sort=False):
        if len(g) < 10:
            continue
        cuts = detect_cuts(g["x"].to_numpy(), g["y"].to_numpy(), **kwargs)
        if cuts.empty:
            continue
        key = key if isinstance(key, tuple) else (key,)
        for k, v in zip(keys, key):
            cuts[k] = v
        out.append(cuts)
    if not out:
        return pd.DataFrame(columns=keys + CUT_COLUMNS)
    return pd.concat(out, ignore_index=True)[keys + CUT_COLUMNS]
