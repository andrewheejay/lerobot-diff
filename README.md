# lerobot-diff

![The viewer on a damaged dataset: A moves while B is frozen](docs/viewer.png)

Compares two LeRobot datasets, or two versions of one, and flags what got worse: actions that no
longer match, state drift, frozen or dropped frames, cameras out of sync, irregular timestamps, and
lost or changed language labels.

With [uv](https://docs.astral.sh/uv/) installed, this checks a Hub dataset's v3.0 conversion:

    uvx --from git+https://github.com/andrewheejay/lerobot-diff lerobot-diff lerobot/pusht@v2.1 lerobot/pusht@v3.0

Here it is on a copy of
[`lerobot/svla_so101_pickplace`](https://huggingface.co/datasets/lerobot/svla_so101_pickplace) that
was damaged on purpose in seven places (`scripts/inject_defects.py`). It takes about 16 seconds on
an M5 Max MacBook:

    $ lerobot-diff original damaged
    A  original  (v3.0, 50 episodes, 30 fps)
    B  damaged  (v3.0, 50 episodes, 30 fps)

    Inspected 50 of 50 episodes frame by frame, 2 cameras.

    REGRESSIONS in B: 7
      action divergence    episode 2, frames 27-201, action dim 0,1,2,3,4,5: runs 5 frames later than A; off by up to 79.2% of range in 147 of 230 frames
      camera out of sync   episode 6, frames 0-223, observation.images.side: pictures run 4 frames behind the robot data, compared with A
      dropped frames       episode 5, frame 70: 12 frames of A are missing here
      frozen frames        episode 1, frames 60-99, observation.images.up: picture stands still for 40 frames while A's changes
      frozen frames        episode 4, frames 60-99, observation.state: value repeats for 40 frames while A moves
      timestamp jitter     episode 3, frame 80, timestamp: 1 irregular steps; the worst is 233.3 ms instead of 33.33 ms
      wrong pictures       episode 7, frames 15-202, observation.images.side: pictures match no nearby moment of A's (wrong episode, or heavy quality loss)

It runs on a laptop without a GPU. Hub datasets are streamed, not downloaded: comparing two
versions of the 415 GB `lerobot/droid_1.0.1` takes about a minute.

## Use

Needs Python 3.11 or newer; uv fetches one if you have none.

    uv tool install git+https://github.com/andrewheejay/lerobot-diff
    lerobot-diff ./before ./after --view
    lerobot-diff ./before ./after --json report.json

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

Clone the repo and run `uv sync`. `scripts/check.sh` runs lint, types and tests. `--hub` adds a
streaming test that needs the network.

Apache-2.0.
