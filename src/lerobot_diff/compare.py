"""Pair the episodes of two datasets, run the checks and collect a report."""

from __future__ import annotations

import json
import os
import warnings
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from typing import Any

import numpy as np

from lerobot_diff import checks
from lerobot_diff.checks import Finding
from lerobot_diff.source import (
    BOOKKEEPING,
    Dataset,
    DatasetError,
    EpisodeData,
    EpisodeMeta,
    is_connection_problem,
)

HUB_SAMPLE = 20
MOTION = ("action", "observation")  # signals that follow the robot, used to line up frames
BLOCKS = (16, 12)  # each frame is reduced to this grid of average brightness
Pair = tuple[EpisodeMeta, EpisodeMeta]


@dataclass
class Report:
    a: Dataset
    b: Dataset
    pairs: list[Pair]
    compared: list[Pair]
    cameras: list[str]
    signals: list[str]
    findings: list[Finding] = field(default_factory=list)
    notes: list[Finding] = field(default_factory=list)
    alignment: dict[int, list[int]] = field(default_factory=dict)  # A's episode -> A row per B row

    @property
    def inspected(self) -> list[Pair]:
        """The chosen pairs whose data could be read on both sides."""
        return [p for p in self.compared if p[0].index in self.alignment]

    def as_dict(self) -> dict[str, Any]:
        def side(d: Dataset) -> dict[str, Any]:
            return {"source": d.spec, "version": d.version, "fps": d.fps}

        return {
            "a": side(self.a),
            "b": side(self.b),
            "coverage": {
                "episodes_a": len(self.a.episodes),
                "episodes_b": len(self.b.episodes),
                "episodes_compared": len(self.inspected),
                "cameras_compared": len(self.cameras),
                "signals_compared": self.signals,
                "compared": [a.index for a, _ in self.inspected],
            },
            "findings": [asdict(f) for f in self.findings],
            "notes": [asdict(f) for f in self.notes],
        }


def compare(
    a: Dataset,
    b: Dataset,
    max_episodes: int | None = None,
    video: bool = True,
    progress: Callable[[str], None] = lambda _: None,
) -> Report:
    pairs, missing, extra = pair_episodes(a, b)
    sample = pairs
    if max_episodes is not None and max_episodes < len(pairs):
        chosen = np.linspace(0, len(pairs) - 1, max_episodes).round().astype(int)
        sample = [pairs[i] for i in chosen]
    cameras = [c for c in a.cameras if c in b.cameras] if video else []
    report = Report(a, b, pairs, sample, cameras, shared_signals(a, b))

    _compare_metadata(report, missing, extra)
    workers = min(8, os.cpu_count() or 4)
    unreadable: list[DatasetError] = []
    with ThreadPoolExecutor(workers) as pool:
        scales = _scales(report, pool)
        done = 0
        for result in pool.map(lambda p: _try_pair(report, p, scales), sample):
            report.findings += result.findings
            report.notes += result.notes
            if result.error:
                unreadable.append(result.error)
            else:
                report.alignment[result.episode] = result.path
            done += 1
            progress(f"compared {done} of {len(sample)} episodes")
    if unreadable and len(unreadable) == len(sample):
        raise unreadable[0]
    report.findings = _merge(report.findings)
    report.notes = _merge(report.notes)
    return report


# -- pairing ---------------------------------------------------------------------------------


def pair_episodes(
    a: Dataset, b: Dataset
) -> tuple[list[Pair], list[EpisodeMeta], list[EpisodeMeta]]:
    """Match episodes that are the same recording, even if they were renumbered or changed."""
    lengths_a = [e.length for e in a.episodes]
    lengths_b = [e.length for e in b.episodes]
    in_order = list(zip(a.episodes, b.episodes, strict=False))
    if lengths_a == lengths_b and len(set(lengths_a)) == len(lengths_a):
        return in_order, [], []  # equal lengths that never repeat already prove the order
    signals = [s for s in shared_signals(a, b) if s.startswith(MOTION)]
    if not signals:  # nothing to recognise an episode by
        shared = len(in_order)
        return in_order, a.episodes[shared:], b.episodes[shared:]
    if len(lengths_a) * len(lengths_b) > 4e7:  # too many to compare all with all
        signals = []
    signs_a = a.signatures(signals) if signals else None
    signs_b = b.signatures(signals) if signs_a is not None else None
    usable = signs_a is not None and signs_b is not None and signs_a.shape[1] == signs_b.shape[1]
    if usable:
        assert signs_a is not None and signs_b is not None
        chosen = _nearest(np.c_[lengths_a, signs_a], np.c_[lengths_b, signs_b])
        # If one signal was changed everywhere, another one alone may still identify an episode.
        ends = np.cumsum([2 * int(np.prod(a.features[s]["shape"])) for s in signals])
        for start, end in zip([0, *ends[:-1]], ends, strict=True):
            used = set(chosen.values())
            for i, j in _nearest(signs_a[:, start:end], signs_b[:, start:end]).items():
                if i not in chosen and j not in used:
                    chosen[i] = j
    elif lengths_a == lengths_b:
        return in_order, [], []
    else:
        chosen = {}
        matcher = SequenceMatcher(None, lengths_a, lengths_b, autojunk=False)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                chosen |= zip(range(i1, i2), range(j1, j2), strict=True)
    # What is left was changed beyond recognition or replaced: prefer equal lengths, then order.
    taken = set(chosen.values())
    left = [i for i in range(len(lengths_a)) if i not in chosen]
    right = [j for j in range(len(lengths_b)) if j not in taken]
    for i in list(left):
        if twin := next((j for j in right if lengths_b[j] == lengths_a[i]), None):
            chosen[i] = twin
            left.remove(i)
            right.remove(twin)
    shared = min(len(left), len(right))
    chosen |= zip(left[:shared], right[:shared], strict=True)
    pairs = [(a.episodes[i], b.episodes[j]) for i, j in sorted(chosen.items())]
    return pairs, [a.episodes[i] for i in left[shared:]], [b.episodes[j] for j in right[shared:]]


def _nearest(a: np.ndarray, b: np.ndarray) -> dict[int, int]:
    """Rows of a and b that are clearly each other's best match."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a statistic that is NaN everywhere
        spread = np.maximum(np.nanstd(a, axis=0), 1e-9 + 1e-6 * np.nanmax(np.abs(a), axis=0))
    a, b = a / spread, b / spread

    def best(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        index, sure = np.empty(len(x), dtype=int), np.empty(len(x), dtype=bool)
        for i, row in enumerate(x):
            # Each number counts at most 1, so one broken joint cannot outvote the others.
            distance = np.minimum(np.nan_to_num(np.abs(y - row), nan=1), 1).mean(axis=1)
            index[i] = np.argmin(distance)
            nearest = distance[index[i]]
            others = np.delete(distance, index[i])
            sure[i] = nearest < 0.5 and (not len(others) or nearest < 0.5 * others.min())
        return index, sure

    to_b, sure_a = best(a, b)
    to_a, sure_b = best(b, a)
    rows = range(len(a))
    return {i: int(to_b[i]) for i in rows if sure_a[i] and sure_b[to_b[i]] and to_a[to_b[i]] == i}


def _spans(episodes: list[EpisodeMeta]) -> list[list[int]]:
    spans: list[list[int]] = []
    for e in episodes:
        if spans and spans[-1][-1] == e.index - 1:
            spans[-1].append(e.index)
        else:
            spans.append([e.index])
    return spans


# -- metadata: covers every episode, sampled or not --------------------------------------------


def _compare_metadata(report: Report, missing: list[EpisodeMeta], extra: list[EpisodeMeta]) -> None:
    a, b = report.a, report.b
    if a.fps != b.fps:
        message = f"A is {a.fps:g} fps, B is {b.fps:g} fps"
        report.findings.append(Finding("fps_mismatch", message))
    for span in _spans(missing):
        message = "in A but not in B"
        report.findings.append(
            Finding("missing_episode", message, span[0], count=len(span), episodes=span)
        )
    for span in _spans(extra):
        message = "in B but not in A (B's numbering)"
        report.notes.append(
            Finding("extra_episode", message, episode_b=span[0], count=len(span), episodes=span)
        )
    order = [y.index for _, y in report.pairs]
    if order != sorted(order):
        report.notes.append(Finding("episode_order", "B holds the episodes in another order"))
    _compare_features(report)

    inspected = {x.index for x, _ in report.compared}
    for x, y in report.pairs:
        if x.index in inspected:
            continue
        if x.length != y.length and a.fps == b.fps:
            report.findings.append(_length_finding(x, y, "metadata only, frames not inspected"))
        if sorted(x.tasks) != sorted(y.tasks):
            lost = not any(y.tasks) and any(x.tasks)
            check = "language_missing" if lost else "language_changed"
            message = f"{_short(x.tasks)} -> {_short(y.tasks)}"
            report.findings.append(Finding(check, message, x.index, "task", episode_b=y.index))


def _length_finding(x: EpisodeMeta, y: EpisodeMeta, why: str) -> Finding:
    check = "dropped_frames" if y.length < x.length else "extra_frames"
    message = f"A has {x.length} frames, B has {y.length} ({why})"
    count = abs(x.length - y.length)
    return Finding(check, message, x.index, count=count, episode_b=y.index)


def _compare_features(report: Report) -> None:
    a, b = report.a.features, report.b.features
    for name, feature in a.items():
        if name in BOOKKEEPING and name != "subtask_index":
            continue
        annotation = _is_annotation(name, feature)
        if name not in b:
            check = "language_missing" if annotation else "schema_mismatch"
            report.findings.append(Finding(check, "column is missing from B", feature=name))
        elif not annotation and sorted(feature["shape"] or [1]) != sorted(b[name]["shape"] or [1]):
            message = f"shape {list(feature['shape'])} in A, {list(b[name]['shape'])} in B"
            report.findings.append(Finding("schema_mismatch", message, feature=name))
        elif feature["dtype"] != b[name]["dtype"]:
            message = f"stored as {feature['dtype']} in A, {b[name]['dtype']} in B"
            report.notes.append(Finding("dtype_changed", message, feature=name))
    for name, feature in b.items():
        if name not in a and name not in BOOKKEEPING - {"subtask_index"}:
            check = "language_added" if _is_annotation(name, feature) else "feature_added"
            report.notes.append(Finding(check, "column is only in B", feature=name))


def _is_annotation(name: str, feature: dict[str, Any]) -> bool:
    return feature["dtype"] in ("language", "string") or name == "subtask_index"


# -- one pair of episodes ----------------------------------------------------------------------


def shared_signals(a: Dataset, b: Dataset) -> list[str]:
    """Every numeric column that both have in the same width."""
    names = []
    for name, feature in a.features.items():
        numeric = feature["dtype"].startswith(("float", "int", "uint", "bool"))
        if name in b.features and name not in BOOKKEEPING and numeric:
            if np.prod(feature["shape"]) == np.prod(b.features[name]["shape"]):
                names.append(name)
    return names


def _check_for(signal: str) -> str:
    if signal.startswith("action"):
        return "action_divergence"
    return "state_drift" if signal.startswith("observation.state") else "signal_drift"


def _scales(report: Report, pool: ThreadPoolExecutor) -> dict[str, np.ndarray]:
    """Per signal, the size that 100% error stands for in each dimension: A's range."""
    scales: dict[str, np.ndarray] = {}
    episodes: list[EpisodeData | None] | None = None
    first = next(filter(None, (_readable(report.a, x) for x, _ in report.compared)), None)
    for name in report.signals:
        if first is None or name not in first.columns:
            message = "listed in A's metadata but absent from its data, so not compared"
            report.notes.append(Finding("not_compared", message, feature=name))
            continue
        size = first.columns[name].shape[1]  # what is stored counts, not what metadata claims
        span = report.a.ranges(name)
        if span is None or span.shape != (size,) or not np.isfinite(span).all():
            if episodes is None:
                step = max(1, len(report.compared) // 50)
                episodes = list(
                    pool.map(lambda p: _readable(report.a, p[0]), report.compared[::step])
                )
            parts = [
                e.columns[name]
                for e in episodes
                if e and name in e.columns and e.columns[name].shape[1] == size
            ]
            values = np.concatenate(parts)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # a column of only NaN
                span = np.nan_to_num(np.nanmax(values, axis=0) - np.nanmin(values, axis=0))
        # A dimension that never moves in A has no range; fall back to a small absolute size.
        scales[name] = np.maximum(span, 1e-3)
    return scales


def _readable(data: Dataset, ep: EpisodeMeta) -> EpisodeData | None:
    try:
        return data.load(ep)
    except DatasetError as e:
        if is_connection_problem(e, data):
            raise
        return None


@dataclass
class PairResult:
    episode: int
    path: list[int] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    notes: list[Finding] = field(default_factory=list)
    error: DatasetError | None = None


def _try_pair(report: Report, pair: Pair, scales: dict[str, np.ndarray]) -> PairResult:
    """One unreadable episode is a finding of its own; the others still get compared."""
    x, y = pair
    out = PairResult(x.index)
    loaded = []
    for data, ep, found in ((report.a, x, out.notes), (report.b, y, out.findings)):
        try:
            loaded.append(data.load(ep))
        except DatasetError as e:
            if is_connection_problem(e, data):
                raise
            out.error = e
            message = str(e).removeprefix(f"{data.spec}: ")
            found.append(Finding("unreadable_episode", message, x.index, episode_b=y.index))
    if out.error is None:
        _compare_pair(report, pair, loaded[0], loaded[1], scales, out)
    return out


def _compare_pair(
    report: Report,
    pair: Pair,
    a: EpisodeData,
    b: EpisodeData,
    scales: dict[str, np.ndarray],
    out: PairResult,
) -> None:
    x, y = pair
    notes = out.notes

    def add(check: str, message: str, feature: str | None = None, **where: Any) -> None:
        out.findings.append(Finding(check, message, x.index, feature, episode_b=y.index, **where))

    signals = []
    for name, scale in scales.items():
        if name not in a.columns or a.columns[name].shape[1] != len(scale):
            message = "A stores this episode differently from its others, so not compared"
            notes.append(Finding("not_compared", message, x.index, name))
            continue
        if name not in b.columns:
            add("schema_mismatch", "listed in B's metadata but absent from its data", name)
        elif b.columns[name].shape[1] != len(scale):
            width = b.columns[name].shape[1]
            message = f"B's data has {width} values per frame, A's has {len(scale)}"
            add("schema_mismatch", message, name)
        else:
            signals.append(name)

    for name in a.skipped:
        message = "neither numbers nor text, so not compared"
        notes.append(Finding("not_compared", message, x.index, name))
    if y.length != len(b) and x.length == len(a):
        message = f"B's metadata says {y.length} frames, its data has {len(b)}"
        add("wrong_metadata", message, "length")

    motion = [s for s in signals if s.startswith(MOTION)] or signals
    rows_a, rows_b, lost, gained = _line_up(report, a, b, motion, scales)
    if _miscounted(b) and not _miscounted(a) and not lost:  # dropped rows leave a gap anyway
        add("wrong_metadata", "B's frame_index does not count 0, 1, 2, ...", "frame_index")
    out.path = np.interp(np.arange(len(b)), rows_b, rows_a).round().astype(int).tolist()

    matches = [
        checks.correlation(a.columns[s][rows_a], b.columns[s][rows_b], scales[s]) for s in motion
    ]
    known = [m for m in matches if m is not None]
    if known:
        same = max(known) >= checks.SAME_RECORDING
    else:  # nothing moves, or no signal in common: only the length is left to go by
        same = bool(signals) or len(a) == len(b)
    if not same:
        message = "motion does not match, so frames and freezes could not be compared"
        add("different_recording", message)
    else:
        for start, count in lost:
            message = f"{count} frames of A are missing here"
            add("dropped_frames", message, frame_start=start, frame_end=start, count=count)
        for start, count in gained:
            message = f"{count} frames that A does not have"
            end = start + count
            add("extra_frames", message, frame_start=start, frame_end=end, count=count)
        for name in signals:
            left, right = a.columns[name][rows_a], b.columns[name][rows_b]
            target = left
            if report.a.fps != report.b.fps and len(a) != len(b):
                target = _closest(a.columns[name], right, rows_a, report.a.fps / report.b.fps)
            _compare_signal(add, name, left, right, scales[name], rows_b, target)
    _compare_clock(report, x, y, a, b, rows_a, rows_b, same, add, notes)
    # Renumbering after a drop may move label times by as much as was dropped.
    slack = 0.02 + sum(count for _, count in lost + gained) / report.b.fps
    _compare_text(x, a, b, rows_a, rows_b, same, slack, add, notes)
    for camera in report.cameras:
        _compare_camera(report, pair, camera, a, b, rows_a, rows_b, same, bool(lost), add, notes)


def _miscounted(data: EpisodeData) -> bool:
    return data.frame_index is not None and not np.array_equal(
        data.frame_index, np.arange(len(data))
    )


def _line_up(
    report: Report,
    a: EpisodeData,
    b: EpisodeData,
    signals: list[str],
    scales: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]], list[tuple[int, int]]]:
    """Matching row numbers in A and B, then the rows A lost and the rows B gained."""
    na, nb = len(a), len(b)
    base = np.arange(na)
    ratio = report.b.fps / report.a.fps
    if ratio != 1 and abs(na * ratio - nb) < abs(na - nb):  # B was resampled to a new rate
        base = np.floor(np.arange(round(na * ratio)) / ratio + 0.5).astype(int)
        base = np.minimum(base, na - 1)
        if abs(len(base) - nb) == 1:  # which end frame survives is a matter of rounding
            shared = np.arange(min(len(base), nb))
            return base[shared], shared, [], []
    n = len(base)
    if n == nb:
        return base, np.arange(nb), [], []
    if not signals or abs(n - nb) > 2000:
        shared = np.arange(min(n, nb))
        lost, gained = [(nb, n - nb)] * (n > nb), [(n, nb - n)] * (nb > n)
        return base[shared], shared, lost, gained
    left = np.hstack([a.columns[s][base] / scales[s] for s in signals])
    right = np.hstack([b.columns[s] / scales[s] for s in signals])
    if n > nb:
        path = checks.align(left, right)
        return base[path], np.arange(nb), checks.gaps(path, n), []
    path = checks.align(right, left)
    skipped = checks.gaps(path, nb)
    before = np.cumsum([0, *[c for _, c in skipped]])
    gained = [(i + int(before[k]), c) for k, (i, c) in enumerate(skipped)]
    return base, path, [], gained


def _closest(a: np.ndarray, b: np.ndarray, rows: np.ndarray, step: float) -> np.ndarray:
    """b, limited to the values A has around the same moment.

    Resampling may pick the frame before or after, or blend them, and all of those are fine.
    """
    around = range(-1, int(np.ceil(step)) + 1)
    near = np.stack([a[np.clip(rows + k, 0, len(a) - 1)] for k in around])
    low, high = near.min(axis=0), near.max(axis=0)
    return np.asarray(np.where(np.isfinite(b), np.clip(b, low, high), a[rows]))


def _compare_signal(
    add: Callable[..., None],
    name: str,
    a: np.ndarray,
    b: np.ndarray,
    scale: np.ndarray,
    rows_b: np.ndarray,
    target: np.ndarray,
) -> None:
    def where(start: int, end: int) -> dict[str, int]:
        return {"frame_start": int(rows_b[start]), "frame_end": int(rows_b[end - 1]) + 1}

    check = _check_for(name)
    explained = np.zeros(len(b), dtype=bool)
    for start, end in checks.frozen_signal(a, b, scale):
        explained[start:end] = True
        message = f"value repeats for {end - start} frames while A moves"
        add("frozen_frames", message, name, count=end - start, **where(start, end))

    bad = checks.not_finite(a, b)
    if bad.any():
        hit = np.flatnonzero(bad.any(axis=1))
        dims = np.flatnonzero(bad.any(axis=0)).tolist()
        message = f"{len(hit)} frames are NaN or infinite"
        span = where(hit[0], hit[-1] + 1)
        add(check, message, name, count=len(hit), dimensions=dims, **span)

    off = checks.divergence(a, b, scale, explained, target)
    if off:
        hit = np.flatnonzero(off.frames)
        message = f"off by up to {off.worst:.1%} of range in {len(hit)} of {len(b)} frames"
        if off.lag:
            late = "later" if off.lag > 0 else "earlier"
            message = f"runs {abs(off.lag)} frames {late} than A; " + message
        add(
            check,
            message,
            name,
            count=len(hit),
            dimensions=off.dimensions,
            lag_frames=off.lag,
            **where(hit[0], hit[-1] + 1),
        )


def _compare_clock(
    report: Report,
    x: EpisodeMeta,
    y: EpisodeMeta,
    a: EpisodeData,
    b: EpisodeData,
    rows_a: np.ndarray,
    rows_b: np.ndarray,
    same: bool,
    add: Callable[..., None],
    notes: list[Finding],
) -> None:
    faults = checks.clock_faults(b.timestamp, report.b.fps)
    shared = np.zeros(len(b), dtype=bool)
    if same and report.a.fps == report.b.fps:
        # A step that equals the matching step in A is inherited, or is where rows were dropped.
        steps_a, steps_b = np.diff(a.timestamp[rows_a]), np.diff(b.timestamp[rows_b])
        equal = np.abs(steps_a - steps_b) <= checks.CLOCK_TOLERANCE
        equal |= np.isnan(steps_a) & np.isnan(steps_b)
        adjacent = np.diff(rows_b) == 1
        in_a = checks.clock_faults(a.timestamp, report.a.fps)
        shared[rows_b[1:][equal & adjacent]] = True
        inherited = np.zeros(len(b), dtype=bool)
        inherited[rows_b[1:]] = in_a[rows_a[1:]] & equal & adjacent & (np.diff(rows_a) == 1)
        if (hit := np.flatnonzero(faults & inherited)).size:
            message = f"{len(hit)} irregular steps, the same in A"
            span: dict[str, Any] = {"frame_start": int(hit[0]), "frame_end": int(hit[-1]) + 1}
            notes.append(
                Finding(
                    "timestamp_jitter", message, x.index, count=len(hit), episode_b=y.index, **span
                )
            )
    hit = np.flatnonzero(faults & ~shared)
    if hit.size:
        steps = np.diff(b.timestamp)[hit[hit > 0] - 1]
        untimed = int(np.count_nonzero(np.isnan(b.timestamp)))
        message = f"{untimed} frames have no usable timestamp"
        if not untimed:
            worst = steps[np.argmax(np.abs(steps - 1 / report.b.fps))]
            message = (
                f"{len(hit)} irregular steps; the worst is {worst * 1000:.4g} ms"
                f" instead of {1000 / report.b.fps:.4g} ms"
            )
        add(
            "timestamp_jitter",
            message,
            "timestamp",
            count=len(hit),
            frame_start=int(hit[0]),
            frame_end=int(hit[-1]) + 1,
        )
        return
    # Every step is fine, but the clock may still start late or slowly run away.
    regular = np.arange(len(b)) / report.b.fps
    off = checks.clock_offset(b.timestamp, regular + (0 if same else b.timestamp[0]))[rows_b]
    if same:  # rows that kept A's times are right too, whatever was dropped around them
        kept = checks.clock_offset(b.timestamp[rows_b], a.timestamp[rows_a])
        off = np.where(np.abs(kept) < np.abs(off), kept, off)
    wrong = np.flatnonzero(off)
    if wrong.size:
        worst = off[np.argmax(np.abs(off))]
        message = f"the clock is off by up to {worst * 1000:.4g} ms, though each step looks regular"
        first, last = int(rows_b[wrong[0]]), int(rows_b[wrong[-1]])
        span = {"frame_start": first, "frame_end": last + 1}
        add("timestamp_jitter", message, "timestamp", count=len(wrong), **span)


def _compare_text(
    x: EpisodeMeta,
    a: EpisodeData,
    b: EpisodeData,
    rows_a: np.ndarray,
    rows_b: np.ndarray,
    same: bool,
    slack: float,
    add: Callable[..., None],
    notes: list[Finding],
) -> None:
    """Labels are compared frame by frame, so one that moves or stops halfway is noticed too."""
    for name in sorted(a.text.keys() | b.text.keys()):
        before = [_labels(c) for c in a.text.get(name, [None] * len(a))]
        after = [_labels(c) for c in b.text.get(name, [None] * len(b))]
        old, new = _distinct(before), _distinct(after)
        if not old and not new:
            continue
        where: dict[str, int] = {}
        if same:
            pairs = [(before[i], after[j]) for i, j in zip(rows_a, rows_b, strict=True)]
            lost = [k for k, (p, q) in enumerate(pairs) if p and not q]
            changed = [k for k, (p, q) in enumerate(pairs) if p and q and p != q]
            gained = [k for k, (p, q) in enumerate(pairs) if q and not p]
            hit = lost + changed
            if hit and len(hit) < sum(bool(p) for p, _ in pairs):  # only part of the episode
                first, last = int(rows_b[min(hit)]), int(rows_b[max(hit)])
                where = {"frame_start": first, "frame_end": last + 1}
            if hit:
                old = _distinct([pairs[k][0] for k in hit])
                new = _distinct([pairs[k][1] for k in hit])
            elif vanished := [t for t in old if t not in new]:  # it sat on a dropped frame
                old, new = vanished, []
            elif gained:
                message = _short(_distinct([pairs[k][1] for k in gained]))
                notes.append(Finding("language_added", message, x.index, name))
                continue
            else:
                cells = [
                    (a.text[name][i], b.text[name][j]) for i, j in zip(rows_a, rows_b, strict=True)
                ]
                moved = max((_moved(p, q) for p, q in cells), default=0.0)
                if moved > slack:
                    message = f"{_short(old)}: start times moved by up to {moved:.2f} s"
                    add("language_changed", message, name)
                continue
        elif old == new:
            continue
        if not new:
            add("language_missing", f"{_short(old)} is gone", name, **where)
        elif not old:
            notes.append(Finding("language_added", _short(new), x.index, name))
        else:
            gone, fresh = [t for t in old if t not in new], [t for t in new if t not in old]
            message = f"{_short(gone or old)} -> {_short(fresh or new)}"
            add("language_changed", message, name, **where)


def _moved(before: Any, after: Any) -> float:
    """How far the start times inside two otherwise equal language_persistent cells differ."""
    if before is after or not isinstance(before, list) or not isinstance(after, list):
        return 0.0
    gaps = [
        abs((p.get("timestamp") or 0.0) - (q.get("timestamp") or 0.0))
        for p, q in zip(before, after, strict=False)
        if isinstance(p, dict) and isinstance(q, dict)
    ]
    return max(gaps, default=0.0)


def _labels(cell: Any) -> tuple[str, ...]:
    """The labels on one frame, whatever form the column has."""
    found = []
    for row in cell if isinstance(cell, list) else [cell]:
        if isinstance(row, dict):
            known = {k: v for k, v in row.items() if v is not None and k != "timestamp"}
            found.append(json.dumps(known, sort_keys=True, default=str))
        elif row:
            found.append(str(row))
    return tuple(found)


def _distinct(frames: list[tuple[str, ...]]) -> list[str]:
    return list(dict.fromkeys(label for frame in frames for label in frame))


def _short(labels: list[str]) -> str:
    def text(label: str) -> str:
        try:
            parsed = json.loads(label)
        except ValueError:
            return label
        return str(parsed.get("content", label)) if isinstance(parsed, dict) else label

    shown = ", ".join(repr(text(t)[:60]) for t in labels[:2]) or "nothing"
    return shown + (f" and {len(labels) - 2} more" if len(labels) > 2 else "")


def _thumbnails(data: Dataset, ep: EpisodeMeta, camera: str) -> np.ndarray:
    """(frames, blocks): coarse brightness, enough to see whether the picture changes."""
    width, height = BLOCKS
    rows = []
    for frame in data.frames(ep, camera):
        small = frame.reformat(width=width * 4, height=height * 4, format="gray").to_ndarray()
        rows.append(small.reshape(height, 4, width, 4).mean(axis=(1, 3), dtype=np.float32).ravel())
    if not rows:
        raise ValueError("no frames")
    return np.stack(rows)


def _compare_camera(
    report: Report,
    pair: Pair,
    camera: str,
    a: EpisodeData,
    b: EpisodeData,
    rows_a: np.ndarray,
    rows_b: np.ndarray,
    same: bool,
    trimmed: bool,
    add: Callable[..., None],
    notes: list[Finding],
) -> None:
    pictures: list[np.ndarray] = []
    broken = []
    for data, ep in ((report.a, pair[0]), (report.b, pair[1])):
        try:
            pictures.append(_thumbnails(data, ep, camera))
        except Exception as e:
            if is_connection_problem(e, data):
                raise DatasetError(f"{data.spec}: lost the connection while reading video") from e
            broken.append(("A" if data is report.a else "B", f"{type(e).__name__}: {e}"[:160]))
    if broken:
        sides = " and ".join(side for side, _ in broken)
        message = f"video of {sides} cannot be read, not compared ({broken[-1][1]})"
        if sides == "B":
            add("unreadable_video", message, camera)
        else:
            notes.append(Finding("unreadable_video", message, pair[0].index, camera))
        return
    left, right = pictures
    surplus_a, surplus_b = len(left) - len(a), len(right) - len(b)
    if surplus_b != surplus_a and surplus_b and not (surplus_b > 0 and trimmed):
        message = f"video has {len(right)} pictures for {len(b)} rows"
        check = "dropped_frames" if surplus_b < 0 else "extra_frames"
        add(check, message, camera, count=abs(surplus_b))
    if not same:
        return
    left = left[video_rows(a, len(left), report.a.fps)[rows_a]]
    right = right[video_rows(b, len(right), report.b.fps)[rows_b]]
    frozen = np.zeros(len(right), dtype=bool)
    for start, end in checks.frozen_video(left, right):
        message = f"picture stands still for {end - start} frames while A's changes"
        span = {"frame_start": int(rows_b[start]), "frame_end": int(rows_b[end - 1]) + 1}
        add("frozen_frames", message, camera, count=end - start, **span)
        frozen[start:end] = True

    if len(left) - np.count_nonzero(frozen) < checks.MIN_PICTURES:
        message = f"fewer than {checks.MIN_PICTURES} pictures, too few to check camera sync"
        notes.append(Finding("not_compared", message, pair[0].index, camera))
    fault = checks.picture_fault(left, right, frozen)
    if fault is None:
        return
    span = {"frame_start": int(rows_b[fault.start]), "frame_end": int(rows_b[fault.end - 1]) + 1}
    if not fault.lags:
        message = "pictures match no nearby moment of A's (wrong episode, or heavy quality loss)"
        add("wrong_pictures", message, camera, **span)
        return
    lag = max(fault.lags, key=abs)
    size = abs(lag)
    late = "behind" if lag > 0 else "ahead of"
    amount = f"{size} frame{'s' * (size != 1)}" if len(fault.lags) == 1 else f"up to {size} frames"
    message = f"pictures run {amount} {late} the robot data, compared with A"
    add("camera_out_of_sync", message, camera, lag_frames=lag, **span)


def video_rows(data: EpisodeData, frames: int, fps: float) -> np.ndarray:
    """The video frame that belongs to each row."""
    if frames == len(data):
        return np.arange(frames)
    at = np.nan_to_num(data.timestamp * fps).round().astype(int)
    return np.asarray(np.clip(at, 0, frames - 1))


def _merge(found: list[Finding]) -> list[Finding]:
    """One entry, not hundreds, when the same thing is wrong with a column or many episodes."""
    whole = {(f.check, f.feature) for f in found if f.episode is None and f.feature}
    kept: list[Finding] = []
    alike: dict[tuple[str, str | None, str], Finding] = {}
    for f in found:
        if f.episode is None or f.frame_start is not None or f.episodes:
            kept.append(f)
        elif (f.check, f.feature) in whole:
            continue
        elif first := alike.get((f.check, f.feature, f.message)):
            first.episodes = sorted({*(first.episodes or [first.episode or 0]), f.episode})
            first.episode, first.episode_b = first.episodes[0], None
        else:
            alike[f.check, f.feature, f.message] = f
            kept.append(f)
    return kept


__all__ = ["HUB_SAMPLE", "DatasetError", "Report", "compare"]
