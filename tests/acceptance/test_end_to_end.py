"""The installed command, the browser view, and a dataset far too big to download."""

import io
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

import av
import numpy as np
import pytest
from synthetic import CAMERA, make_episodes, write

COMMAND = Path(sys.executable).with_name("lerobot-diff")


@pytest.fixture
def frozen_pair(tmp_path):
    a = write(tmp_path / "a", make_episodes(video=True), "v2.1")
    episodes = make_episodes(video=True)
    episodes[1].video[30:50] = episodes[1].video[30]
    return a, write(tmp_path / "b", episodes)


def test_terminal_summary_names_the_problem(tmp_path, frozen_pair):
    report = tmp_path / "report.json"
    run = subprocess.run(
        [COMMAND, *frozen_pair, "--json", report], capture_output=True, text=True, timeout=60
    )

    assert run.returncode == 1, run.stderr
    assert re.search(r"frozen.*episode 1\b", run.stdout, re.IGNORECASE)
    assert json.loads(report.read_text())["findings"][0]["check"] == "frozen_frames"


def test_viewer_shows_the_right_frames_from_both_sides(frozen_pair):
    """A viewer that shows a neighbouring episode, or swaps A and B, still looks convincing."""
    server = subprocess.Popen(
        [COMMAND, *frozen_pair, "--view", "--port", "0", "--no-open"],
        stdout=subprocess.PIPE,
        text=True,
        env=os.environ | {"PYTHONUNBUFFERED": "1"},
    )
    try:
        url = next(
            m[0] for line in server.stdout if (m := re.search(r"http://127.0.0.1:\d+", line))
        )
        assert "<html" in urlopen(url).read().decode().lower()

        episode = json.load(urlopen(f"{url}/api/episodes/1"))
        expected = make_episodes()[1]
        for side in "ab":
            assert np.allclose(episode[side]["action"], expected.action, atol=1e-3)

        # Episode 1 has background 90. Its bar is at x=45, except B froze it at x=30.
        for side, bar in [("a", 45), ("b", 30)]:
            image = urlopen(f"{url}/api/frame/{side}/1/45?camera={CAMERA}").read()
            grey = next(av.open(io.BytesIO(image)).decode(video=0)).to_ndarray(format="gray")
            assert abs(int(grey[:24].mean()) - 90) < 8
            assert abs(int(np.argmax(grey[64] > 170)) - bar) <= 1
    finally:
        server.terminate()
        server.wait(10)


@pytest.mark.hub
def test_a_415_gb_hub_dataset_is_sampled_not_downloaded(tmp_path):
    """DROID's episode metadata alone is 0.7 GB, so even that has to be read selectively."""
    report, cache = tmp_path / "report.json", tmp_path / "cache"
    droid = "lerobot/droid_1.0.1"
    began = time.monotonic()
    run = subprocess.run(
        [COMMAND, f"{droid}@v3.0", f"{droid}@main", "--max-episodes", "3", "--json", report],
        env=os.environ | {"HF_HOME": str(cache), "TMPDIR": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert run.returncode in (0, 1), run.stderr
    coverage = json.loads(report.read_text())["coverage"]
    assert (coverage["episodes_compared"], coverage["episodes_a"]) == (3, 95658)
    assert sum(f.stat().st_size for f in tmp_path.rglob("*") if f.is_file()) < 300e6
    assert time.monotonic() - began < 180
