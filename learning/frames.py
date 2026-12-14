"""The view0 fisheye's place on the glove and on the robot, and the per-camera crops (calibration/config/hand_frames.yaml).

The policy's arm actions are poses of the view0 fisheye's optical frame. The glove builder reaches it from SLAM's left
camera (`glove_camleft_to_fisheye`), the runner from the xArm's TCP (`robot_tcp_to_fisheye`). An unmeasured transform
is refused unless `allow_unmeasured` (code checks only). Numpy and PyYAML only.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "calibration" / "config" / "hand_frames.yaml"
STATUSES = ("unmeasured", "cad", "measured")


class UnmeasuredFrame(ValueError):
    pass


def load(path: Path | None = None) -> dict:
    import yaml
    path = Path(path or DEFAULT_PATH)
    cfg = yaml.safe_load(path.read_text())
    cfg["_path"] = str(path)
    return cfg


def transform(entry: dict, name: str, *, allow_unmeasured: bool = False) -> tuple[np.ndarray, dict]:
    """4x4 from one config entry, and its provenance. Refuses a non-orthonormal rotation, and an unmeasured entry
    unless allow_unmeasured."""
    status = entry.get("status")
    if status not in STATUSES:
        raise ValueError(f"{name}: status must be one of {STATUSES}, not {status!r}")
    if status == "unmeasured" and not allow_unmeasured:
        raise UnmeasuredFrame(f"{name} is unmeasured (calibration/config/hand_frames.yaml): fill it from the CAD first; "
                              "allowing it is for code checks only")
    R = np.asarray(entry["rotation_matrix"], float)
    t = np.asarray(entry["translation_m"], float)
    if R.shape != (3, 3) or t.shape != (3,):
        raise ValueError(f"{name}: rotation_matrix must be 3x3 and translation_m 3 values")
    if not np.allclose(R @ R.T, np.eye(3), atol=1e-3) or np.linalg.det(R) < 0.999:
        raise ValueError(f"{name}: rotation_matrix is not a rotation (R R^T = I, det 1, to 1e-3)")
    if np.linalg.norm(t) > 0.5:
        raise ValueError(f"{name}: translation {np.linalg.norm(t):.2f} m is not a hand-sized offset (metres?)")
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T, dict(name=name, status=status, source=entry.get("source", ""), T=T.round(6).tolist())


def glove_camleft_to_fisheye(cfg: dict, *, allow_unmeasured: bool = False) -> tuple[np.ndarray, dict]:
    return transform(cfg["glove"]["camleft_to_fisheye"], "glove.camleft_to_fisheye", allow_unmeasured=allow_unmeasured)


def robot_tcp_to_fisheye(cfg: dict, mount: str, *, allow_unmeasured: bool = False) -> tuple[np.ndarray, dict]:
    mounts = cfg["robot"]["mounts"]
    if mount not in mounts:
        raise ValueError(f"no robot transform for mount {mount!r} (have {sorted(mounts)})")
    T, info = transform(mounts[mount]["tcp_to_fisheye"], f"robot.mounts.{mount}.tcp_to_fisheye",
                        allow_unmeasured=allow_unmeasured)
    info["tcp_offset_mm"] = [float(v) for v in cfg["robot"]["tcp_offset_mm"]]
    return T, info


def crops(cfg: dict, side: str) -> dict[str, tuple[float, float, float] | None]:
    """{view: (centre x, centre y, half side) at 640 x 400, or None for the centred square} for 'glove' or 'robot'."""
    out = {}
    for view, value in (cfg[side].get("crops") or {}).items():
        if value is None:
            out[view] = None
            continue
        cx, cy, r = (float(v) for v in value)
        if not (0 < r <= 400 and 0 <= cx <= 640 and 0 <= cy <= 400):
            raise ValueError(f"{side} crop {view} {value} is not inside a 640 x 400 view")
        out[view] = (cx, cy, r)
    return out
