# lerobot-diff

Compares two LeRobot datasets, or two versions of one, and flags what got worse: actions that no
longer match, state drift, frozen or dropped frames, irregular timestamps, and lost or changed
language labels.

It runs on a laptop without a GPU. Hub datasets are streamed, not downloaded: comparing two
versions of the 415 GB `lerobot/droid_1.0.1` takes about a minute.

## Use

Needs [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer.

    git clone <this repo> && cd lerobot-diff && uv sync
    uv run lerobot-diff lerobot/pusht@v2.1 lerobot/pusht@v3.0
    uv run lerobot-diff ./before ./after --json report.json
    uv run lerobot-diff ./before ./after --view

A is the reference and B is judged against it. Each can be a folder or a Hub id, in LeRobot format
v2.x or v3.x. Add `@revision` to pick a Hub version, and `#train` or `#0:50` to pick a split or a
range of episodes.

Exit codes: `0` no regressions, `1` regressions found, `2` could not compare.

In the viewer, Space plays, the arrow keys step (Shift: 10 frames), Home and End jump, and J and K
change episode.

## How much is checked

Episode counts, lengths, tasks, fps and columns are compared for every episode. Frame by frame,
folders are checked in full, and Hub datasets at 20 evenly spaced episodes. `--max-episodes 100` or
`--max-episodes all` changes that, and `--no-video` skips the cameras. The report says how many
episodes were inspected.

## What counts as a regression

| Finding | Meaning |
|---|---|
| `action_divergence`, `state_drift` | A value is off by 5% of its joint's range or more, is NaN, or runs late |
| `signal_drift` | The same, for any other numeric column |
| `frozen_frames` | A signal or camera repeats for 8 frames or more while A's moves |
| `camera_out_of_sync` | The pictures run ahead of or behind the robot data, compared with A |
| `wrong_pictures` | The pictures do not match A's, as when they come from another episode |
| `dropped_frames`, `extra_frames` | Rows are missing or added, even if timestamps were renumbered |
| `timestamp_jitter` | A step differs from 1/fps by more than 0.1 ms, or the clock starts late or runs away, and A's does not |
| `language_missing`, `language_changed` | A task, subtask or other label is gone or different |
| `missing_episode`, `fps_mismatch`, `schema_mismatch` | The datasets are built differently |
| `wrong_metadata` | B's metadata contradicts its own rows |
| `different_recording` | The motion does not match at all, so frames cannot be compared |
| `unreadable_video`, `unreadable_episode` | B's video or rows cannot be read |

Flaws that A already has, and things only B has, are listed as notes and do not affect the exit code.

## Limits

- Two different sets of demonstrations, such as a train and a test split, share no recordings. The
  tool says so and compares only their structure, labels and clocks.
- Drift below 5% of a joint's range is not reported unless it is a constant delay.
- Camera sync is judged against A, so a delay that A has too is not noticed. Neither is one in a
  picture that hardly moves. Delays over 30 frames show up as `wrong_pictures`, and so
  does very heavy compression. Episodes under 20 frames are not checked for sync, and a note says so.
- When fps differs, values between A's neighbouring frames are accepted, so an error that small is
  not noticed.

## Develop

`scripts/check.sh` runs lint, types and tests. `--hub` adds a streaming test that needs the network.

Apache-2.0.
