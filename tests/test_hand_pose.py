"""hand_pose.py's pure parts: the pose argument and the ramp. No hand, no bus."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "teleoperation"))

import hand_pose as hp  # noqa: E402


def test_poses_parse_and_bad_ones_are_refused(tmp_path):
    assert hp.parse_pose("open", None, None).tolist() == [0, 0, 0, 0, 0]
    assert hp.parse_pose("grasp", None, None)[0] == 0.82 and hp.parse_pose("0.1,0.2,0.3,0.4,0.5", None, None)[4] == 0.5
    for bad in ("0.1,0.2", "0.1,0.2,0.3,0.4,1.5", "closed", None):
        with pytest.raises(ValueError):
            hp.parse_pose(bad, None, None)
    rows = np.zeros((50, 14)); rows[:, 0] = np.linspace(0, 1, 50)
    np.savez(tmp_path / "steps.npz", t_host_ns=(np.arange(50) * 4e7).astype(np.int64), action=rows, state=rows, valid=np.ones(50, bool))
    assert hp.parse_pose(None, tmp_path, 1.0)[0] == pytest.approx(25 / 49)


def test_the_ramp_starts_and_ends_at_rest_and_never_overshoots():
    a, b = np.zeros(5), np.array([1.0, 0.5, 0.0, 0.2, 0.8])
    path = np.array([hp.ramp(a, b, f) for f in np.linspace(-0.2, 1.3, 76)])
    assert np.allclose(path[0], a) and np.allclose(path[-1], b)
    assert (np.diff(path[:, 0]) >= -1e-12).all() and path[:, 0].max() <= 1.0
    assert abs(hp.ramp(a, b, 0.02)[0]) < 0.002          # slow at the start
