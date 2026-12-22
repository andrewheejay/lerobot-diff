"""Good data must come back clean, and "clean" must mean it was actually checked."""

import numpy as np
import pytest
from synthetic import make_episodes, write


@pytest.mark.parametrize("version_a", ["v3.0", "v2.1"])
def test_same_data_is_clean_even_after_format_conversion(tmp_path, diff, version_a):
    """B is re-encoded at lower video quality, has float noise, and numbers its tasks differently.

    Episode 0 starts with the robot parked for 1.3 s in both, which is normal and not a freeze.
    """
    episodes = make_episodes(video=True)
    parked = episodes[0]
    for x in (parked.action, parked.state, parked.video):
        x[:40] = x[40]
    a = write(tmp_path / "a", episodes, version_a)
    for ep in episodes:
        ep.state = ep.state + np.random.default_rng(0).normal(0, 1e-6, ep.state.shape)
    b = write(tmp_path / "b", episodes, "v3.0", crf=30, first_task_index=5)

    result = diff(a, b)

    assert result.findings == []
    assert result.code == 0
    assert result.coverage["episodes_compared"] == 3
    assert result.coverage["cameras_compared"] == 1


def test_a_sampled_run_says_so(tmp_path, diff, capsys):
    """Checking 2 of 4 episodes must not read like a full pass."""
    a = write(tmp_path / "a", make_episodes(4))
    b = write(tmp_path / "b", make_episodes(4))

    result = diff(a, b, "--max-episodes", 2)

    assert result.code == 0
    assert result.coverage["episodes_compared"] == 2
    assert result.coverage["episodes_b"] == 4
    assert "2 of 4 episodes" in capsys.readouterr().out
