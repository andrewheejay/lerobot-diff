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


def edit_info(root, change):
    file = root / "meta/info.json"
    info = json.loads(file.read_text())
    change(info["features"])
    file.write_text(json.dumps(info))


def add_column(root, name, values, dtype):
    table = pq.read_table(root / DATA)
    pq.write_table(table.append_column(name, values), root / DATA)
    edit_info(root, lambda f: f.update({name: {"dtype": dtype, "shape": [1], "names": None}}))


def test_wrong_width_in_both_metadata_files(tmp_path, pair):
    for root in pair:
        edit_info(root, lambda f: f["action"].update(shape=[7]))
    edit(pair[1], "action", in_episode_1(range(87), lambda _: [0.0] * 3))
    assert compare(*pair, tmp_path).code == 1


@pytest.mark.parametrize("kind", ["uint8", "subtask_index", "list_of_strings"])
def test_unusual_columns_are_compared(tmp_path, pair, kind):
    n = len(pq.read_table(pair[0] / DATA))
    good, bad, dtype, name = {
        "uint8": (
            pa.array(np.arange(n) % 200, pa.uint8()),
            pa.array([0] * n, pa.uint8()),
            "uint8",
            "force",
        ),
        "subtask_index": (
            pa.array(np.arange(n) // 40),
            pa.array([0] * n),
            "int64",
            "subtask_index",
        ),
        "list_of_strings": (
            pa.array([["go"]] * n),
            pa.array([[]] * n, pa.list_(pa.string())),
            "string",
            "say",
        ),
    }[kind]
    add_column(pair[0], name, good, dtype)
    add_column(pair[1], name, bad, dtype)
    result = compare(*pair, tmp_path)
    assert {f.feature for f in result.findings} == {name}


@pytest.mark.parametrize("length", [30, 40, 60])
@pytest.mark.parametrize("lag", [4, 12])
def test_camera_lag_in_short_episodes(tmp_path, length, lag):
    if length - lag < 20:
        pytest.skip("too little overlap to judge")

    def episodes():
        made = make_episodes(video=True)
        for ep in made:
            ep.action, ep.state, ep.timestamp = (
                ep.action[:length],
                ep.state[:length],
                ep.timestamp[:length],
            )
            ep.video = ep.video[:length]
        return made

    late = episodes()
    for k in range(length):
        bar = (k - lag) % 88
        late[1].video[k, 32:] = 90
        late[1].video[k, 32:, bar : bar + 8] = 250
    result = compare(write(tmp_path / "a", episodes()), write(tmp_path / "b", late), tmp_path)
    [found] = result.findings
    assert (found.check, found.episode, found.lag_frames) == ("camera_out_of_sync", 1, lag)
    assert "up to" not in found.message


def test_nan_stats_of_one_episode_do_not_break_pairing():
    from lerobot_diff.compare import _nearest

    a = np.random.default_rng(0).normal(size=(8, 6))
    b = a[1:].copy()
    b[3] = np.nan
    assert _nearest(a, b) == {i: i - 1 for i in range(1, 8) if i != 4}
    a[0] = np.nan
    assert _nearest(a, b) == {i: i - 1 for i in range(1, 8) if i != 4}


def test_swapped_episodes_of_equal_length(tmp_path):
    episodes = make_episodes(4)
    for i in (0, 1):
        t = np.arange(100)
        episodes[i].action, episodes[i].state = path(i, t + 2), path(i, t)
        episodes[i].timestamp = t / FPS
    a = write(tmp_path / "a", episodes)
    b = write(tmp_path / "b", [episodes[1], episodes[0], *episodes[2:]])
    result = compare(a, b, tmp_path)
    assert (result.findings, [n.check for n in result.notes]) == ([], ["episode_order"])


@pytest.mark.parametrize("how", ["floor", "interpolate"])
@pytest.mark.parametrize("rate", [15, 20, 60])
def test_undamaged_resampling_only_reports_the_rate(tmp_path, rate, how):
    episodes = make_episodes()
    a = write(tmp_path / "a", episodes)
    for ep in episodes:
        at = np.arange(int(len(ep) * rate / FPS)) * FPS / rate
        rows = np.arange(len(ep))
        for name in ("action", "state"):
            x = getattr(ep, name)
            smooth = np.stack([np.interp(at, rows, x[:, d]) for d in range(3)], axis=1)
            setattr(ep, name, x[at.astype(int)] if how == "floor" else smooth)
        ep.timestamp = np.arange(len(at)) / rate
    b = write(tmp_path / "b", episodes, fps=rate)
    assert compare(a, b, tmp_path).checks == {"fps_mismatch"}
    episodes[1].state[:, 0] += 40
    b = write(tmp_path / "c", episodes, fps=rate)
    assert compare(a, b, tmp_path).checks == {"fps_mismatch", "state_drift"}


def test_a_dropped_row_does_not_hide_a_moved_label(tmp_path):
    def labelled(start):
        episodes = make_episodes()
        for ep in episodes:
            ep.subtasks = [(0.0, "reach"), (1.0, "grasp")]
        episodes[1].subtasks = [(0.0, "reach"), (start, "grasp")]
        return episodes

    a = write(tmp_path / "a", labelled(1.0))
    kept, moved = labelled(1.0), labelled(2.5)
    for episodes in (kept, moved):
        episodes[1].drop(20, 1)
    assert compare(a, write(tmp_path / "b", kept), tmp_path).checks == {"dropped_frames"}
    result = compare(a, write(tmp_path / "c", moved), tmp_path)
    assert result.checks == {"dropped_frames", "language_changed"}
