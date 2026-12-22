"""Structural differences are reported, never ignored and never a crash."""

import numpy as np
import pytest
from synthetic import FPS, make_episodes, write


def test_fps_mismatch(tmp_path, diff):
    a = write(tmp_path / "a", make_episodes())
    episodes = make_episodes()
    for ep in episodes:
        ep.timestamp = ep.timestamp * FPS / 15
    b = write(tmp_path / "b", episodes, fps=15)

    result = diff(a, b)

    assert result.code == 1
    assert result.checks == {"fps_mismatch"}  # each clock is regular at its own rate


def test_a_deleted_episode_does_not_make_later_ones_look_wrong(tmp_path, diff):
    """LeRobot renumbers after a delete, so B's episode 1 is really A's episode 2."""
    episodes = make_episodes(4)
    a = write(tmp_path / "a", episodes)
    b = write(tmp_path / "b", [episodes[0], *episodes[2:]])

    result = diff(a, b)

    assert result.code == 1
    assert [(f.check, f.episode) for f in result.findings] == [("missing_episode", 1)]
    assert result.coverage["episodes_compared"] == 3


@pytest.mark.parametrize("change", ["fewer_joints", "no_state"])
def test_different_features(tmp_path, diff, change):
    """Two robots, or a lost column: say so, and still compare what the two do share."""
    a = write(tmp_path / "a", make_episodes())
    episodes = make_episodes()
    for ep in episodes:
        if change == "fewer_joints":
            ep.action = ep.action[:, :2]
            ep.state[:, 0] += 50
        else:
            ep.state = None
            ep.action[:, 0] += 50
    b = write(tmp_path / "b", episodes)

    result = diff(a, b)

    assert result.code == 1
    [schema] = result.of("schema_mismatch")
    assert schema.feature == {"fewer_joints": "action", "no_state": "observation.state"}[change]
    assert {"fewer_joints": "state_drift", "no_state": "action_divergence"}[change] in result.checks


@pytest.mark.parametrize("problem", ["no_such_path", "empty_folder", "corrupt_data"])
def test_cannot_compare_is_not_a_pass(tmp_path, diff, capsys, problem):
    a = write(tmp_path / "a", make_episodes())
    b = tmp_path / "b"
    if problem == "empty_folder":
        b.mkdir()
    if problem == "corrupt_data":
        write(b, make_episodes())
        (b / "data/chunk-000/file-000.parquet").write_bytes(b"not parquet")

    assert diff(a, b).code == 2
    assert str(b) in capsys.readouterr().err


SUBTASKS = [(0.0, "reach"), (1.0, "grasp")]


@pytest.mark.parametrize(
    ("a_language", "b_language", "expected"),
    [
        # (task, subtasks) for A, then for episode 1 of B
        (("pick", None), ("pick", None), set()),
        (("pick", SUBTASKS), ("pick", SUBTASKS), set()),
        (("pick", SUBTASKS), ("pick", None), {"language_missing"}),
        (("pick", SUBTASKS), ("pick", [(0.0, "reach"), (1.0, "push")]), {"language_changed"}),
        (("pick", None), ("pick", SUBTASKS), set()),  # B gained labels: a note, not a regression
        (("pick", None), ("place", None), {"language_changed"}),
        (("pick", None), ("", None), {"language_missing"}),
    ],
)
def test_language_annotations(tmp_path, diff, a_language, b_language, expected):
    a, b = make_episodes(), make_episodes()
    for ep in [*a, *b]:
        ep.task, ep.subtasks = a_language
    b[1].task, b[1].subtasks = b_language
    if b_language[1] is None:  # the column is dropped from the whole of B, as a converter would
        for ep in b:
            ep.subtasks = None

    result = diff(write(tmp_path / "a", a), write(tmp_path / "b", b))

    assert result.checks == expected
    assert result.code == (1 if expected else 0)
    if a_language[1] is None and b_language[1] is not None:
        assert "language_added" in {n.check for n in result.notes}


def test_flaws_already_in_a_are_notes_not_regressions(tmp_path, diff):
    """If A has the same clock jump, B did not get worse, but the user should still hear it."""
    episodes = make_episodes()
    episodes[1].timestamp[30:] += np.float32(0.5)

    result = diff(write(tmp_path / "a", episodes), write(tmp_path / "b", episodes))

    assert result.code == 0
    assert [(n.check, n.episode) for n in result.notes] == [("timestamp_jitter", 1)]
