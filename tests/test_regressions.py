"""Cases found in review where damaged data once passed, or good data was flagged."""

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).parent / "acceptance"))
from conftest import compare
from synthetic import FPS, make_episodes, path, write

DATA = "data/chunk-000/file-000.parquet"
META = "meta/episodes/chunk-000/file-000.parquet"


@pytest.fixture
def pair(tmp_path):
    return write(tmp_path / "a", make_episodes()), write(tmp_path / "b", make_episodes())


def edit(root, column, change, file=DATA):
    """Rewrite one column; change(values, episode numbers) returns the new values."""
    table = pq.read_table(root / file)
    values = change(table[column].to_pylist(), table["episode_index"].to_pylist())
    at = table.schema.get_field_index(column)
    kind = table.schema.field(column).type
    pq.write_table(table.set_column(at, column, pa.array(values, kind)), root / file)


def in_episode_1(frames, new):
    """For edit(): put new(old value) into some frames of episode 1, which starts at row 80."""

    def change(values, _):
        for f in frames:
            values[80 + f] = new(values[80 + f])
        return values

    return change


@pytest.mark.parametrize(
    "change",
    [
        in_episode_1(range(20, 25), lambda t: None),
        in_episode_1(range(20, 25), lambda t: float("nan")),
        in_episode_1(range(87), lambda t: float("nan")),
        in_episode_1(range(87), lambda t: t + 5),
        in_episode_1(range(87), lambda t: t * 1.0025),
    ],
    ids=["null", "nan", "all_nan", "offset", "slow_drift"],
)
def test_broken_clock(tmp_path, pair, change):
    edit(pair[1], "timestamp", change)
    result = compare(*pair, tmp_path)
    assert [(f.check, f.episode) for f in result.findings] == [("timestamp_jitter", 1)]


def test_a_long_float32_clock_is_not_jitter(tmp_path):
    from lerobot_diff.checks import clock_faults, clock_offset

    exact = np.arange(45000) / FPS
    stored = exact.astype(np.float32).astype(np.float64)
    assert not clock_faults(stored, FPS).any()
    assert not clock_offset(stored, exact).any()


def test_labels_that_stop_or_move_within_an_episode(tmp_path):
    def labelled(name, change):
        episodes = make_episodes()
        for ep in episodes:
            ep.subtasks = [(0.0, "reach")]
        root = write(tmp_path / name, episodes)
        edit(root, "language_persistent", change)
        return root

    a = labelled("a", lambda v, _: v)
    lost = labelled("lost", in_episode_1(range(30, 87), lambda _: None))
    moved = labelled("moved", in_episode_1(range(30, 40), lambda v: [{**v[0], "content": "grasp"}]))

    [found] = compare(a, lost, tmp_path).findings
    assert (found.check, found.episode, found.frame_start) == ("language_missing", 1, 30)
    [found] = compare(a, moved, tmp_path).findings
    assert (found.check, found.frame_start, found.frame_end) == ("language_changed", 30, 40)


def test_a_task_index_that_points_nowhere(tmp_path, pair):
    edit(pair[1], "task_index", in_episode_1(range(5, 87), lambda _: -1))
    assert compare(*pair, tmp_path).checks == {"language_missing"}


@pytest.mark.parametrize("name", ["action.joints", "observation.effort"])
def test_other_numeric_columns_are_compared(tmp_path, pair, name):
    for root in pair:
        table = pq.read_table(root / DATA)
        pq.write_table(table.rename_columns({"action": name}), root / DATA)
        info = json.loads((root / "meta/info.json").read_text())
        info["features"][name] = info["features"].pop("action")
        (root / "meta/info.json").write_text(json.dumps(info))
    edit(pair[1], name, in_episode_1(range(87), lambda v: [0.0] * 3))
    result = compare(*pair, tmp_path)
    assert result.code == 1
    assert {(f.episode, f.feature) for f in result.findings} == {(1, name)}


@pytest.mark.parametrize("same_length", [True, False])
@pytest.mark.parametrize("change", ["noise", "late_actions"])
def test_deleting_an_episode_from_changed_data(tmp_path, same_length, change):
    def episodes():
        made = make_episodes(8)
        for i, ep in enumerate(made):
            n = 100 if same_length else len(ep)
            t = np.arange(n)
            ep.action, ep.state, ep.timestamp = path(i, t + 2), path(i, t), t / FPS
        return made

    changed = episodes()
    for i, ep in enumerate(changed):
        if change == "noise":
            ep.action += np.random.default_rng(i).normal(0, 1e-4, ep.action.shape) * np.ptp(
                ep.action, axis=0
            )
        else:
            ep.action = path(i, np.arange(len(ep)) - 1)
    result = compare(
        write(tmp_path / "a", episodes()), write(tmp_path / "b", changed[1:]), tmp_path
    )
    assert [f.episode for f in result.of("missing_episode")] == [0]
    others = [f for f in result.findings if f.check != "missing_episode"]
    if change == "noise":
        assert others == []
    else:
        assert {(f.check, f.lag_frames) for f in others} == {("action_divergence", 3)}
        assert len(others) == 7


def test_reordered_episodes_are_still_paired(tmp_path):
    episodes = make_episodes(4)
    a, b = write(tmp_path / "a", episodes), write(tmp_path / "b", episodes[::-1])
    result = compare(a, b, tmp_path)
    assert (result.findings, result.coverage["episodes_compared"]) == ([], 4)
    assert [n.check for n in result.notes] == ["episode_order"]


def test_one_unreadable_episode_does_not_hide_the_others(tmp_path):
    a = write(tmp_path / "a", make_episodes(), "v2.1")
    b = write(tmp_path / "b", make_episodes(), "v2.1")
    (b / "data/chunk-000/episode_000001.parquet").unlink()
    result = compare(a, b, tmp_path)
    assert result.code == 1
    assert [(f.check, f.episode) for f in result.findings] == [("unreadable_episode", 1)]
    assert result.coverage["episodes_compared"] == 2


def test_missing_action_rows_and_wrong_width(tmp_path, pair):
    edit(pair[1], "action", in_episode_1(range(20, 49), lambda _: None))
    result = compare(*pair, tmp_path)
    assert [(f.check, f.episode, f.count) for f in result.findings] == [
        ("action_divergence", 1, 29)
    ]

    table = pq.read_table(pair[1] / DATA)
    narrow = pa.array([[0.0, 0.0]] * len(table), pa.list_(pa.float32(), 2))
    pq.write_table(table.set_column(0, "action", narrow), pair[1] / DATA)
    assert compare(*pair, tmp_path).checks == {"schema_mismatch"}


def test_metadata_that_contradicts_the_rows(tmp_path, pair):
    edit(pair[1], "length", lambda v, _: [10] * len(v), META)
    result = compare(*pair, tmp_path)
    assert result.checks == {"wrong_metadata"}


def test_resampling_with_a_dropped_frame(tmp_path):
    a = write(tmp_path / "a", make_episodes())
    episodes = make_episodes()
    for ep in episodes:
        ep.action, ep.state = ep.action[::2], ep.state[::2]
        ep.timestamp = np.arange(len(ep.action)) / 15
    episodes[1].drop(20, 3)
    result = compare(a, write(tmp_path / "b", episodes, fps=15), tmp_path)
    assert result.checks <= {"fps_mismatch", "dropped_frames", "timestamp_jitter"}
    assert {f.episode for f in result.of("dropped_frames")} == {1}


def test_the_summary_states_the_verdict(tmp_path, pair, capsys):
    compare(*pair, tmp_path)
    assert "No regressions found." in capsys.readouterr().out
    others = make_episodes()
    for i, ep in enumerate(others):
        ep.action, ep.state = np.random.default_rng(i).normal(size=(2, len(ep), 3))
    compare(pair[0], write(tmp_path / "c", others), tmp_path)
    assert "two unrelated datasets" in capsys.readouterr().out


def test_a_colour_conversion_is_not_a_wrong_picture(tmp_path):
    episodes = make_episodes(video=True)
    a = write(tmp_path / "a", episodes)
    for ep in episodes:
        ep.video = (ep.video * 0.86 + 16).astype(np.uint8)  # full range to limited range
    assert compare(a, write(tmp_path / "b", episodes), tmp_path).findings == []
