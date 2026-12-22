---
name: verify
description: Run lerobot-diff end to end on real LeRobot datasets and check the results. Use after changing the checks, the Hub reader or the viewer, or when asked to show that the tool works.
---

# Verify lerobot-diff on real data

Run from the repo root. The four Hub commands do not depend on each other, so run them together.

## 1. Real conversions must come back clean (exit 0, about 15 s each)

    uv run lerobot-diff lerobot/pusht@v2.1 lerobot/pusht@v3.0
    uv run lerobot-diff lerobot/svla_so101_pickplace@v2.1 lerobot/svla_so101_pickplace@v3.0

A finding here is most likely a false alarm. Look at it in the viewer before touching a threshold.

## 2. Unrelated datasets must say so (exit 1, about 5 s)

    uv run lerobot-diff lerobot/pusht lerobot/svla_so101_pickplace --max-episodes 5

Expect `different recording`, `fps mismatch`, `schema mismatch` and the "two unrelated datasets" line.

## 3. A huge dataset must stream (about 1 minute)

    uv run pytest -m hub

## 4. Injected defects must be found (exit 1)

Download once (82 MB), then damage a copy (about 15 s):

    uv run python -c "from huggingface_hub import snapshot_download as d; d('lerobot/svla_so101_pickplace', repo_type='dataset', revision='v3.0', local_dir='.data/original')"
    uv run python scripts/inject_defects.py .data/original .data/damaged
    uv run lerobot-diff .data/original .data/damaged --json .data/report.json

The injector prints what it did. Expect exactly these seven findings and nothing in other episodes:

| Episode | Finding | Where |
|---|---|---|
| 1 | frozen frames, `observation.images.up` | frames 60-99 |
| 2 | action divergence, 5 frames later | most of the episode |
| 3 | timestamp jitter | frame 80 |
| 4 | frozen frames, `observation.state` | frames 60-99 |
| 5 | dropped frames, 12 | frame 70 |
| 6 | camera out of sync, `observation.images.side`, 4 frames behind | whole episode |
| 7 | wrong pictures, `observation.images.side` | most of the episode |

## 5. Look at the viewer

    uv run lerobot-diff .data/original .data/damaged --view

Open episode 1. While playing frames 60-99, A must move and B must stand still. Episode 5 must show
A jumping 12 frames ahead of B at frame 70. Check the keys too: Space, arrows, Home, End, J and K. For a picture without a window:

    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless --window-size=1400,1000 \
      --virtual-time-budget=8000 --screenshot=.data/viewer.png http://127.0.0.1:8765

Report the exit codes and the real output, and say what was slow or could not be checked.
