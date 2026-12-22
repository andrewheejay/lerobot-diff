"""Pair the episodes of two datasets, run the checks and collect a report."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from typing import Any

import numpy as np

from lerobot_diff import checks
from lerobot_diff.checks import Finding
from lerobot_diff.source import BOOKKEEPING, Dataset, DatasetError, EpisodeData, EpisodeMeta

SIGNALS = {"action": "action_divergence", "observation.state": "state_drift"}
HUB_SAMPLE = 20
BLOCKS = (16, 12)  # each frame is reduced to this grid of average brightness
Pair = tuple[EpisodeMeta, EpisodeMeta]


@dataclass
class Report:
    a: Dataset
    b: Dataset
    pairs: list[Pair]
    compared: list[Pair]
    cameras: list[str]
    findings: list[Finding] = field(default_factory=list)
    notes: list[Finding] = field(default_factory=list)
    alignment: dict[int, list[int]] = field(default_factory=dict)  # A's episode -> A row per B row

    def as_dict(self) -> dict[str, Any]:
        def side(d: Dataset) -> dict[str, Any]:
            return {"source": d.spec, "version": d.version, "fps": d.fps}

        return {
            "a": side(self.a),
            "b": side(self.b),
            "coverage": {
                "episodes_a": len(self.a.episodes),
                "episodes_b": len(self.b.episodes),
                "episodes_compared": len(self.compared),
                "cameras_compared": len(self.cameras),
                "compared": [a.index for a, _ in self.compared],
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
    report = Report(a, b, pairs, sample, cameras)

    _compare_metadata(report, missing, extra)
    workers = min(8, os.cpu_count() or 4)
    with ThreadPoolExecutor(workers) as pool:
        scales = _scales(report, pool)
        done = 0
        for found, notes, episode, path in pool.map(
            lambda p: _compare_pair(report, p, scales), sample
        ):
            report.findings += found
            report.notes += notes
            report.alignment[episode] = path
            done += 1
            progress(f"compared {done} of {len(sample)} episodes")
    report.findings = _merge(report.findings)
    report.notes = _merge(report.notes)
    return report


# -- pairing ---------------------------------------------------------------------------------


def pair_episodes(
    a: Dataset, b: Dataset
) -> tuple[list[Pair], list[EpisodeMeta], list[EpisodeMeta]]:
    """Match episodes that are the same recording even if deletions renumbered them."""
    keys_a: list[Any] = [e.length for e in a.episodes]
    keys_b: list[Any] = [e.length for e in b.episodes]
    # Equal, varied lengths already prove the order. Otherwise look at the contents as well.
    if keys_a != keys_b or len(set(keys_a)) < 2:
        signs_a = a.signatures()
        signs_b = b.signatures() if signs_a is not None else None
        if signs_a is not None and signs_b is not None:
            keys_a = list(zip(keys_a, signs_a, strict=True))
            keys_b = list(zip(keys_b, signs_b, strict=True))
    pairs: list[Pair] = []
    missing: list[EpisodeMeta] = []
    extra: list[EpisodeMeta] = []
    if keys_a == keys_b:
        return list(zip(a.episodes, b.episodes, strict=True)), missing, extra
    matcher = SequenceMatcher(None, keys_a, keys_b, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        left, right = a.episodes[i1:i2], b.episodes[j1:j2]
        # Nothing tells changed episodes apart from replaced ones, so pair them in order.
        shared = min(len(left), len(right))
        pairs += zip(left[:shared], right[:shared], strict=True)
        if tag != "equal":
            missing += left[shared:]
            extra += right[shared:]
    return pairs, missing, extra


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
    _compare_features(report)

    inspected = {x.index for x, _ in report.compared}
    for x, y in report.pairs:
        if x.index in inspected:
            continue
        if x.length != y.length and a.fps == b.fps:
            report.findings.append(_length_finding(x, y, "metadata only, frames not inspected"))
        if x.tasks != y.tasks:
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


def _shared_signals(report: Report) -> list[str]:
    a, b = report.a.features, report.b.features
    return [
        s for s in SIGNALS if s in a and s in b and np.prod(a[s]["shape"]) == np.prod(b[s]["shape"])
    ]


def _scales(report: Report, pool: ThreadPoolExecutor) -> dict[str, np.ndarray]:
    """Per signal, the size that 100% error stands for in each dimension: A's range."""
    scales: dict[str, np.ndarray] = {}
    episodes: list[EpisodeData] | None = None
    for name in _shared_signals(report):
        size = int(np.prod(report.a.features[name]["shape"]))
        span = report.a.ranges(name)
        if span is None or span.shape != (size,) or not np.isfinite(span).all():
            if episodes is None:
                step = max(1, len(report.compared) // 50)
                episodes = list(pool.map(lambda p: report.a.load(p[0]), report.compared[::step]))
            parts = [e.columns[name] for e in episodes if name in e.columns]
            if not parts:
                continue
            values = np.concatenate(parts)
            span = np.nan_to_num(np.nanmax(values, axis=0) - np.nanmin(values, axis=0))
        # A dimension that never moves in A has no range; fall back to a small absolute size.
        scales[name] = np.maximum(span, 1e-3)
    return scales


def _compare_pair(
    report: Report, pair: Pair, scales: dict[str, np.ndarray]
) -> tuple[list[Finding], list[Finding], int, list[int]]:
    x, y = pair
    a, b = report.a.load(x), report.b.load(y)
    findings: list[Finding] = []
    notes: list[Finding] = []

    def add(check: str, message: str, feature: str | None = None, **where: Any) -> None:
        findings.append(Finding(check, message, x.index, feature, episode_b=y.index, **where))

    signals = []
    for name in scales:
        if name in a.columns and name in b.columns:
            signals.append(name)
        elif name in a.columns:
            add("schema_mismatch", "listed in B's metadata but absent from its data", name)

    rows_a, rows_b, lost, gained = _line_up(report, a, b, signals, scales)
    n = len(rows_b)
    path = np.interp(np.arange(len(b)), rows_b, rows_a).round().astype(int).tolist() if n else []

    matches = [
        checks.correlation(a.columns[s][rows_a], b.columns[s][rows_b], scales[s]) for s in signals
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
            add(
                "dropped_frames",
                f"{count} frames of A are missing here",
                frame_start=start,
                frame_end=start,
                count=count,
            )
        for start, count in gained:
            add(
                "extra_frames",
                f"{count} frames that A does not have",
                frame_start=start,
                frame_end=start + count,
                count=count,
            )
        for name in signals:
            _compare_signal(
                add, name, a.columns[name][rows_a], b.columns[name][rows_b], scales[name], rows_b
            )
    _compare_clock(report, x, y, a, b, rows_a, rows_b, same, add, notes)
    _compare_text(x, y, a, b, add, notes)
    for camera in report.cameras:
        _compare_camera(report, pair, camera, a, b, rows_a, rows_b, same, add, notes)
    return findings, notes, x.index, path


def _line_up(
    report: Report,
    a: EpisodeData,
    b: EpisodeData,
    signals: list[str],
    scales: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]], list[tuple[int, int]]]:
    """Matching row numbers in A and B, then the rows A lost and the rows B gained."""
    na, nb = len(a), len(b)
    ratio = report.b.fps / report.a.fps
    if ratio != 1 and na != nb and abs(nb / na / ratio - 1) < 0.05:  # resampled to a new rate
        rows = np.minimum((np.arange(nb) / ratio).round().astype(int), na - 1)
        return rows, np.arange(nb), [], []
    if na == nb:
        return np.arange(na), np.arange(nb), [], []
    if not signals or abs(na - nb) > 2000:
        shared = np.arange(min(na, nb))
        lost, gained = [(nb, na - nb)] * (na > nb), [(na, nb - na)] * (nb > na)
        return shared, shared, lost, gained
    left = np.hstack([a.columns[s] / scales[s] for s in signals])
    right = np.hstack([b.columns[s] / scales[s] for s in signals])
    if na > nb:
        path = checks.align(left, right)
        return path, np.arange(nb), checks.gaps(path, na), []
    path = checks.align(right, left)
    skipped = checks.gaps(path, nb)
    before = np.cumsum([0, *[c for _, c in skipped]])
    gained = [(i + int(before[k]), c) for k, (i, c) in enumerate(skipped)]
    return np.arange(na), path, [], gained


def _compare_signal(
    add: Callable[..., None],
    name: str,
    a: np.ndarray,
    b: np.ndarray,
    scale: np.ndarray,
    rows_b: np.ndarray,
) -> None:
    def where(start: int, end: int) -> dict[str, int]:
        return {"frame_start": int(rows_b[start]), "frame_end": int(rows_b[end - 1]) + 1}

    check = SIGNALS[name]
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

    off = checks.divergence(a, b, scale, explained)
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
        steps = np.diff(b.timestamp)[hit - 1]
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


def _compare_text(
    x: EpisodeMeta,
    y: EpisodeMeta,
    a: EpisodeData,
    b: EpisodeData,
    add: Callable[..., None],
    notes: list[Finding],
) -> None:
    for name in sorted(a.text.keys() | b.text.keys()):
        before, after = _labels(a.text.get(name, [])), _labels(b.text.get(name, []))
        if before == after:
            continue
        if not after:
            add("language_missing", f"{_short(before)} is gone", name)
        elif not before:
            notes.append(Finding("language_added", f"{_short(after)}", x.index, name))
        else:
            old = [t for t in before if t not in after] or before
            new = [t for t in after if t not in before] or after
            add("language_changed", f"{_short(old)} -> {_short(new)}", name)


def _labels(cells: list[Any]) -> list[str]:
    """The distinct labels of an episode in order, whatever form the column has."""
    seen: dict[str, None] = {}
    for cell in cells:
        for row in cell if isinstance(cell, list) else [cell]:
            if isinstance(row, dict):
                known = {k: v for k, v in row.items() if v is not None}
                if "timestamp" in known:
                    known["timestamp"] = round(known["timestamp"], 2)
                seen[json.dumps(known, sort_keys=True, default=str)] = None
            elif row:
                seen[str(row)] = None
    return list(seen)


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
    add: Callable[..., None],
    notes: list[Finding],
) -> None:
    pictures = []
    for side, data, ep in (("A", report.a, pair[0]), ("B", report.b, pair[1])):
        try:
            pictures.append(_thumbnails(data, ep, camera))
        except Exception as e:
            message = f"{side}'s video cannot be read: {type(e).__name__}: {e}"[:200]
            if side == "B":
                add("unreadable_video", message, camera)
            else:
                notes.append(Finding("unreadable_video", message, pair[0].index, camera))
            return
    left, right = pictures
    short_a, short_b = len(a) - len(left), len(b) - len(right)
    if short_b > 0 and short_b > short_a:
        message = f"video has {len(right)} frames for {len(b)} rows"
        add("dropped_frames", message, camera, count=short_b)
    if not same:
        return
    left = left[video_rows(a, len(left), report.a.fps)[rows_a]]
    right = right[video_rows(b, len(right), report.b.fps)[rows_b]]
    for start, end in checks.frozen_video(left, right):
        message = f"picture stands still for {end - start} frames while A's changes"
        span = {"frame_start": int(rows_b[start]), "frame_end": int(rows_b[end - 1]) + 1}
        add("frozen_frames", message, camera, count=end - start, **span)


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
            first.count = len(first.episodes)
        else:
            alike[f.check, f.feature, f.message] = f
            kept.append(f)
    return kept


__all__ = ["HUB_SAMPLE", "DatasetError", "Report", "compare"]
