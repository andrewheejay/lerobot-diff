"""The lerobot-diff command."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
from pathlib import Path

from lerobot_diff.checks import Finding
from lerobot_diff.compare import HUB_SAMPLE, Report, compare
from lerobot_diff.source import Dataset, DatasetError

SHOWN = 5  # findings listed per check


def _episode_limit(text: str) -> int | None:
    if text == "all":
        return None
    if not text.isdigit() or int(text) < 1:
        raise argparse.ArgumentTypeError("use a positive number or 'all'")
    return int(text)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="lerobot-diff",
        description="Compare two LeRobot datasets (v2.x or v3.x) and flag regressions in B.",
        epilog="Exit codes: 0 no regressions, 1 regressions found, 2 could not compare.",
    )
    where = "folder or Hub id; add @revision (Hub) or #split, #0:50 to narrow it"
    p.add_argument("a", metavar="dataset_a", help=f"the reference: {where}")
    p.add_argument("b", metavar="dataset_b", help="the dataset to judge")
    p.add_argument("--json", type=Path, metavar="FILE", help="also write the full report here")
    p.add_argument(
        "--max-episodes",
        type=_episode_limit,
        default=0,
        metavar="N",
        help=f"inspect N evenly spaced episodes, or 'all' "
        f"(default: all for folders, {HUB_SAMPLE} if either side is on the Hub)",
    )
    p.add_argument("--no-video", action="store_true", help="skip the cameras (much faster)")
    p.add_argument("--view", action="store_true", help="open the result in a local browser view")
    p.add_argument("--port", type=int, default=8765, help="port for --view (0: any free port)")
    p.add_argument("--no-open", action="store_true", help="with --view, do not open a browser")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    live = sys.stderr.isatty()

    def progress(text: str) -> None:
        if live:
            print(f"\r\033[K{text}", end="", file=sys.stderr, flush=True)

    try:
        if args.json and not args.json.parent.is_dir():
            raise OSError(f"--json: no such folder: {args.json.parent}")
        progress("reading metadata")
        with ThreadPoolExecutor(2) as pool:
            a, b = pool.map(Dataset, (args.a, args.b))
        limit = args.max_episodes
        if limit == 0:
            limit = HUB_SAMPLE if a.is_hub or b.is_hub else None
        report = compare(a, b, limit, not args.no_video, progress)
        progress("")
        if args.json:
            args.json.write_text(json.dumps(report.as_dict(), indent=2) + "\n")
    except (DatasetError, OSError) as e:
        progress("")
        print(f"lerobot-diff: could not compare: {e}", file=sys.stderr)
        return 2
    print(render(report))
    if args.view:
        from lerobot_diff.viewer import serve

        serve(report, args.port, open_browser=not args.no_open)
    return 1 if report.findings else 0


def render(report: Report) -> str:
    a, b = report.a, report.b
    lines = [
        f"A  {a.spec}  ({a.version}, {len(a.episodes)} episodes, {a.fps:g} fps)",
        f"B  {b.spec}  ({b.version}, {len(b.episodes)} episodes, {b.fps:g} fps)",
        "",
    ]
    done, total = len(report.inspected), len(report.pairs)
    cameras = f"{len(report.cameras)} camera{'s' * (len(report.cameras) != 1)}"
    lines.append(f"Inspected {done} of {total} episodes frame by frame, {cameras}.")
    if len(report.compared) < total:
        lines.append(
            "The rest were checked by metadata only. Use --max-episodes all for every one."
        )
    if not report.cameras and a.cameras:
        lines.append("Camera pictures were not checked.")
    if not report.signals:
        lines.append("The two have no numeric column in common, so no motion was compared.")
    lines.append("")
    if report.findings:
        lines.append(f"REGRESSIONS in B: {len(report.findings)}")
        lines += _grouped(report.findings)
        strangers = sum(
            len(f.episodes or [0]) for f in report.findings if f.check == "different_recording"
        )
        if done and strangers >= done / 2:
            lines += [
                "",
                "Most pairs are different recordings: these look like two unrelated datasets,",
            ]
            lines.append("not two versions of one.")
    else:
        lines.append(
            "No regressions found" + (" in the inspected sample." if done < total else ".")
        )
    if report.notes:
        lines += ["", f"Notes (not regressions): {len(report.notes)}", *_grouped(report.notes)]
    return "\n".join(lines)


def _grouped(findings: list[Finding]) -> list[str]:
    lines = []
    for check, group in groupby(sorted(findings, key=lambda f: f.check), lambda f: f.check):
        items = list(group)
        title = check.replace("_", " ")
        lines += [f"  {title:<20} {_describe(f)}" for f in items[:SHOWN]]
        if len(items) > SHOWN:
            lines.append(
                f"  {'':<20} ... and {len(items) - SHOWN} more (all of them are in --json)"
            )
    return lines


def _describe(f: Finding) -> str:
    place = []
    if f.episodes and len(f.episodes) > 1:
        unbroken = f.episodes[-1] - f.episodes[0] == len(f.episodes) - 1
        listed = ",".join(map(str, f.episodes[:8])) + ("..." if len(f.episodes) > 8 else "")
        place.append(
            f"episodes {f.episodes[0]}-{f.episodes[-1]}" if unbroken else f"episodes {listed}"
        )
    elif f.episode is not None or f.episode_b is not None:
        place.append(f"episode {f.episode if f.episode is not None else f.episode_b}")
    if f.frame_start is not None and f.frame_end is not None:
        last = max(f.frame_start, f.frame_end - 1)
        many = last > f.frame_start
        place.append(f"frames {f.frame_start}-{last}" if many else f"frame {f.frame_start}")
    if f.feature:
        dims = f" dim {','.join(map(str, f.dimensions))}" if f.dimensions else ""
        place.append(f.feature + dims)
    return ", ".join(place) + (": " if place else "") + f.message
