"""Damage one episode in a known way; the tool must name the defect, the episode and the place."""

import tempfile
from pathlib import Path

import numpy as np
import pytest
from conftest import compare
from hypothesis import given, settings
from hypothesis import strategies as st
from synthetic import FPS, RANGES, make_episodes, path, write

BAD = 1  # always damage the middle episode, so an off-by-one episode is caught
few = settings(max_examples=15, deadline=None, derandomize=True)
start_frame = st.integers(10, 50)


def damaged(damage, video=False):
    """Compare good data with a copy whose episode BAD went through damage(episode)."""
    with tempfile.TemporaryDirectory() as tmp:
        a = write(Path(tmp, "a"), make_episodes(video=video))
        episodes = make_episodes(video=video)
        damage(episodes[BAD])
        b = write(Path(tmp, "b"), episodes)
        result = compare(a, b, Path(tmp))
    assert result.code == 1
    assert {f.episode for f in result.findings} == {BAD}
    return result


@few
@given(start=start_frame, length=st.integers(8, 25), what=st.sampled_from(["state", "action"]))
def test_stuck_signal_is_reported_as_frozen(start, length, what):
    """From 8 frames (about 1/4 s at 30 fps), a value that stops while A moves is a freeze."""

    def freeze(ep):
        getattr(ep, what)[start : start + length] = getattr(ep, what)[start]

    [found] = damaged(freeze).of("frozen_frames")
    assert found.feature == {"state": "observation.state", "action": "action"}[what]
    assert abs(found.frame_start - start) <= 1
    assert abs(found.frame_end - (start + length)) <= 1


def test_frozen_camera_is_reported_when_the_robot_data_is_fine():
    """Only the pixels freeze. All v3.0 episodes share one video file, so offsets matter."""

    def freeze(ep):
        ep.video[30:50] = ep.video[30]

    result = damaged(freeze, video=True)
    assert result.checks == {"frozen_frames"}
    [found] = result.findings
    assert found.feature == "observation.images.top"
    assert abs(found.frame_start - 30) <= 1
    assert abs(found.frame_end - 50) <= 1


@few
@given(lag=st.integers(2, 10), start=st.sampled_from([0, 40]))
def test_camera_that_lags_behind_the_robot(lag, start):
    """The picture keeps moving, so nothing is frozen; it is just late, perhaps only from frame 40."""

    def delay(ep):
        for k in range(start, len(ep)):
            bar = (k - lag) % 88
            ep.video[k, 32:] = 90
            ep.video[k, 32:, bar : bar + 8] = 250

    [found] = damaged(delay, video=True).findings
    assert (found.check, found.feature) == ("camera_out_of_sync", "observation.images.top")
    assert found.lag_frames == lag
    assert found.frame_start <= start + 30
    assert start == 0 or found.frame_start >= start - 30  # good frames are not blamed


@pytest.mark.parametrize("wrong", ["other_episode", "same_scene_other_motion"])
def test_camera_that_shows_the_wrong_episode(wrong):
    """What a bad video offset does. In one scene the background matches and only motion differs."""

    def swap(ep):
        if wrong == "other_episode":
            ep.video = make_episodes(video=True)[2].video[: len(ep)]
        else:
            ep.video = ep.video[::-1].copy()

    [found] = damaged(swap, video=True).findings
    assert (found.check, found.feature) == ("wrong_pictures", "observation.images.top")


@few
@given(start=start_frame, count=st.integers(1, 12), renumbered=st.booleans())
def test_dropped_frames_are_not_mistaken_for_bad_actions(start, count, renumbered):
    """With renumbered timestamps B looks perfectly regular, just shorter and "diverged"."""

    def drop(ep):
        ep.drop(start, count)
        if renumbered:
            ep.timestamp = np.arange(len(ep)) / FPS

    result = damaged(drop)
    [found] = result.of("dropped_frames")
    assert found.count == count
    assert abs(found.frame_start - start) <= 1
    assert not result.checks & {"action_divergence", "state_drift"}


@few
@given(start=start_frame, seconds=st.floats(0.02, 2.0))
def test_timestamp_jump_is_located(start, seconds):
    """No rows are missing; the clock jumps."""

    def jump(ep):
        ep.timestamp[start:] += seconds

    result = damaged(jump)
    assert result.checks == {"timestamp_jitter"}
    assert abs(result.findings[0].frame_start - start) <= 1


@few
@given(lag=st.integers(1, 10))
def test_shifted_actions_report_the_lag(lag):
    """Each value is still plausible and barely moves, but actions no longer match the state."""

    def shift(ep):
        ep.action = path(BAD, np.arange(len(ep)) + 2 - lag)

    result = damaged(shift)
    assert result.checks == {"action_divergence"}
    assert result.findings[0].lag_frames == lag


@few
@given(
    joint=st.integers(0, 2),
    fraction=st.floats(0.05, 1.0),
    what=st.sampled_from(["action", "state"]),
)
def test_drift_in_one_joint_is_not_averaged_away(joint, fraction, what):
    """5% of the gripper's range is 0.05 units, invisible next to joints that move 200 units."""

    def offset(ep):
        getattr(ep, what)[:, joint] += fraction * RANGES[joint]

    result = damaged(offset)
    assert result.checks == {{"action": "action_divergence", "state": "state_drift"}[what]}
    assert result.findings[0].dimensions == [joint]


@pytest.mark.parametrize(
    ("what", "check"), [("action", "action_divergence"), ("state", "state_drift")]
)
def test_nan_values_are_not_silently_equal(what, check):
    """Every comparison with NaN is false, so "difference > limit" quietly passes."""

    def poison(ep):
        getattr(ep, what)[20:25, 0] = np.nan

    assert check in damaged(poison).checks
