"""How the tests talk to the tool. This is the public contract the tests hold it to.

Exit code   0 = no regressions in B, 1 = regressions found, 2 = could not compare.
--json F    {"coverage": {"episodes_a", "episodes_b", "episodes_compared", "cameras_compared"},
             "findings": [...],   regressions: these cause exit 1
             "notes": [...]}      worth knowing (e.g. the same flaw is in A): never cause exit 1
Finding     {"check", "episode", "feature", "frame_start", "frame_end", "message", ...}
            episode is A's number; frames are B's, and frame_end is exclusive.
            Fields that do not apply are null.
"""

import json
from types import SimpleNamespace

import pytest


def compare(a, b, out, *args):
    from lerobot_diff.cli import main

    report = out / "report.json"
    report.unlink(missing_ok=True)
    code = main([str(a), str(b), "--json", str(report), *map(str, args)])
    data = json.loads(report.read_text()) if report.exists() else {}
    found = [SimpleNamespace(**f) for f in data.get("findings", [])]
    return SimpleNamespace(
        code=code,
        findings=found,
        notes=[SimpleNamespace(**f) for f in data.get("notes", [])],
        coverage=data.get("coverage"),
        checks={f.check for f in found},
        of=lambda check: [f for f in found if f.check == check],
    )


@pytest.fixture
def diff(tmp_path):
    return lambda a, b, *args: compare(a, b, tmp_path, *args)
