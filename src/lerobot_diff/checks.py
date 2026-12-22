"""The checks themselves: plain arrays in, findings out, no file access.

Every check compares B with A. Something odd that A has too is not a regression.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

MIN_FREEZE = 8  # frames
MAX_ERROR = 0.05  # of a dimension's range
MOVED = 0.01  # of a dimension's range; less than this is standing still
CLOCK_TOLERANCE = 1e-4  # seconds; LeRobot's own default when it syncs video with rows
MAX_LAG = 15  # frames
SAME_RECORDING = 0.9  # correlation


@dataclass
class Finding:
    check: str
    message: str
    episode: int | None = None
    feature: str | None = None
    frame_start: int | None = None
    frame_end: int | None = None
    count: int | None = None
    lag_frames: int | None = None
    dimensions: list[int] | None = None
    episode_b: int | None = None
    episodes: list[int] | None = None


def runs(mask: np.ndarray) -> Iterator[tuple[int, int]]:
    """[start, end) of every stretch of True."""
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    yield from zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True)


# -- lining up frames ------------------------------------------------------------------------


def align(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """For each row of the shorter b, the row of a it came from, assuming a only lost rows.

    Finds the cheapest path where the offset between the two can only grow. Every change of
    offset has a price, so one long gap is preferred over many short ones.
    """
    n, extra = len(b), len(a) - len(b)
    a, b = np.nan_to_num(a), np.nan_to_num(b)
    if extra == 0:
        return np.arange(n)
    price = 0.05
    choice = np.zeros((n, extra + 1), dtype=np.int32)
    offsets = np.arange(extra + 1)
    cost = np.full(extra + 1, price)
    cost[0] = 0.0
    for i in range(n):
        if i:
            lowest = np.minimum.accumulate(cost)
            source = np.maximum.accumulate(np.where(cost <= lowest, offsets, 0))
            jump = lowest + price
            choice[i] = np.where(jump < cost, source, offsets)
            cost = np.minimum(cost, jump)
        cost = cost + np.abs(a[i : i + extra + 1] - b[i]).mean(axis=1)
    cost[:-1] += price  # rows lost at the very end are a gap too
    offset = int(np.argmin(cost))
    path = np.empty(n, dtype=np.int64)
    for i in range(n - 1, -1, -1):
        path[i] = i + offset
        offset = int(choice[i, offset])
    return path


def gaps(path: np.ndarray, total: int) -> list[tuple[int, int]]:
    """(position, how many rows were skipped) for each jump in an alignment."""
    steps = np.diff(np.r_[-1, path, total]) - 1
    return [(int(i), int(steps[i])) for i in np.flatnonzero(steps > 0)]


def correlation(a: np.ndarray, b: np.ndarray, scale: np.ndarray) -> float | None:
    """Median correlation of the moving dimensions at the best lag; None if nothing moves."""
    a, b = np.nan_to_num(a), np.nan_to_num(b)
    moving = (np.ptp(a, axis=0) > MOVED * scale) & (np.ptp(b, axis=0) > 0)
    if len(a) < 2 * MAX_LAG or not moving.any():
        return None
    best = -1.0
    for lag in range(-MAX_LAG, MAX_LAG + 1):
        x, y = _lagged(a[:, moving], b[:, moving], lag)
        x, y = x - x.mean(0), y - y.mean(0)
        size = np.sqrt((x**2).sum(0) * (y**2).sum(0))
        best = max(best, float(np.median((x * y).sum(0) / np.where(size > 0, size, np.inf))))
    return best


def _lagged(a: np.ndarray, b: np.ndarray, lag: int) -> tuple[np.ndarray, np.ndarray]:
    """Rows where b would equal a if b were a delayed by lag frames."""
    return (a[: len(a) - lag], b[lag:]) if lag >= 0 else (a[-lag:], b[:lag])


# -- signals (action, state) -------------------------------------------------------------------


def frozen_signal(a: np.ndarray, b: np.ndarray, scale: np.ndarray) -> list[tuple[int, int]]:
    """Stretches where b repeats one value exactly while a keeps moving."""
    found = []
    for start, end in runs(np.all(np.diff(b, axis=0) == 0, axis=1)):
        end += 1  # n equal steps join n + 1 frames
        moved = np.nan_to_num(np.ptp(a[start:end], axis=0)) > MOVED * scale
        if end - start >= MIN_FREEZE and moved.any():
            found.append((start, end))
    return found


@dataclass
class Divergence:
    frames: np.ndarray  # which frames are off
    dimensions: list[int]
    worst: float  # as a fraction of the dimension's range
    lag: int | None


def divergence(
    a: np.ndarray, b: np.ndarray, scale: np.ndarray, ignore: np.ndarray
) -> Divergence | None:
    """Values that are off by MAX_ERROR of their own dimension's range, or a consistent delay."""
    error = np.nan_to_num(np.abs(b - a) / scale)
    error[ignore] = 0
    limit = MAX_ERROR * (1 - 1e-3)  # float32 rounding must not decide the borderline
    lag = _lag(a, b, scale, ignore)
    over = error >= limit
    if not over.any():
        if lag is None:
            return None
        over = error > 1e-3  # a delay in slow motion: small errors, but systematic
    dims = np.flatnonzero(over.any(axis=0)).tolist()
    return Divergence(over.any(axis=1), dims, float(error.max()), lag)


def _lag(a: np.ndarray, b: np.ndarray, scale: np.ndarray, ignore: np.ndarray) -> int | None:
    if ignore.any() or len(a) < 4 * MAX_LAG or np.isnan(a).any() or np.isnan(b).any():
        return None
    a, b = a / scale, b / scale
    errors = {}
    for lag in range(-MAX_LAG, MAX_LAG + 1):
        x, y = _lagged(a, b, lag)
        errors[lag] = float(np.abs(x - y).mean())
    best = min(errors, key=lambda k: errors[k])
    if best and errors[0] > 1e-4 and errors[best] < 0.25 * errors[0]:
        return best
    return None


def not_finite(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per frame and dimension: b is NaN or infinite where a is a number."""
    return np.asarray(~np.isfinite(b) & np.isfinite(a))


# -- clock -----------------------------------------------------------------------------------


def clock_faults(ts: np.ndarray, fps: float) -> np.ndarray:
    """Per frame: it has no time, or the step that leads to it is not 1/fps."""
    on_time = np.abs(np.diff(ts) - 1 / fps) <= _tolerance(ts)[1:]
    return np.asarray(np.r_[~np.isfinite(ts[:1]), ~on_time])


def clock_offset(ts: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """Seconds away from where the clock should be; 0 when close enough.

    Steps that are each a hair too long pass clock_faults, but they add up.
    """
    off = ts - expected
    return np.asarray(np.where(np.abs(off) > 10 * _tolerance(ts), off, 0.0))


def _tolerance(ts: np.ndarray) -> np.ndarray:
    """Float32 seconds get coarser as an episode gets longer."""
    return np.asarray(CLOCK_TOLERANCE + np.spacing(np.abs(ts).astype(np.float32)))


# -- cameras ---------------------------------------------------------------------------------

STILL = 0.5  # grey levels between neighbouring frames, in the block that changed most
CHANGED = 4.0  # grey levels across a whole stretch


def frozen_video(a: np.ndarray, b: np.ndarray) -> list[tuple[int, int]]:
    """Stretches where b's picture stands still while a's changes. Inputs: (frames, blocks)."""
    found = []
    for start, end in still_video(b):
        a_change = np.abs(a[start:end] - a[start]).max()
        b_change = np.abs(b[start:end] - b[start]).max()
        if a_change > CHANGED and a_change > 4 * b_change:
            found.append((start, end))
    return found


def still_video(x: np.ndarray) -> list[tuple[int, int]]:
    step = np.abs(np.diff(x, axis=0)).max(axis=1)
    return [(s, e + 1) for s, e in runs(step < STILL) if e + 1 - s >= MIN_FREEZE]
