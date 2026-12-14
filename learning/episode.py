"""Aligned episode: one recording's steps on one clock, images cropped.

Teleop and glove recordings both end up in this format, so one exporter serves both. On disk,
one folder per episode:

    meta.json              source (teleop | glove | synthetic), task, fps, image size, crop per view,
                           clock reference, counts
    steps.npz              t_host_ns (N,), state (N, 14), action (N, 14), valid (N,); t_jetson_ns before 2026-11-03
    frames/view0/000000.jpg, frames/view1/...   cropped, resized views (valid steps only); meta["views"]
                                                lists the views an episode carries (both by default)

State and action follow learning.representation (hand travel fractions, TCP pose as position + 6D
rotation in the episode's frame). Every image is cropped and resized as the live runner does it.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from learning.poses import interpolate_poses, pose9_from_mat
from learning.representation import DIM

VIEWS = ("view0", "view1")


@dataclass
class Track:
    """Time-stamped values (N, D) on the recording host's clock; NaN marks unusable samples."""
    t_ns: np.ndarray
    values: np.ndarray

    def at(self, times_ns: np.ndarray, max_gap_ns: int) -> tuple[np.ndarray, np.ndarray]:
        times_ns = np.asarray(times_ns, np.int64)
        values = np.asarray(self.values, float).reshape(len(self.t_ns), -1)
        out = np.full((len(times_ns), values.shape[1]), np.nan)
        ok = np.ones(len(times_ns), bool)
        for d in range(values.shape[1]):
            good = np.isfinite(values[:, d])
            t, v = np.asarray(self.t_ns, np.int64)[good], values[good, d]
            if len(t) < 2:
                ok[:] = False
                continue
            nxt = np.clip(np.searchsorted(t, times_ns, side="left"), 0, len(t) - 1)
            prv = np.where(t[nxt] == times_ns, nxt, nxt - 1)
            inside = (prv >= 0) & (t[nxt] >= times_ns) & (t[np.maximum(prv, 0)] <= times_ns)
            ok &= inside & (t[nxt] - t[np.maximum(prv, 0)] <= max_gap_ns)
            out[:, d] = np.interp(times_ns, t, v)
        out[~ok] = np.nan
        return out, ok


@dataclass
class PoseTrack:
    """Time-stamped TCP poses (N, 4, 4) on the recording host's clock."""
    t_ns: np.ndarray
    T: np.ndarray

    def at(self, times_ns: np.ndarray, max_gap_ns: int) -> tuple[np.ndarray, np.ndarray]:
        t = np.asarray(self.t_ns, np.int64)
        times_ns = np.asarray(times_ns, np.int64)
        nxt = np.clip(np.searchsorted(t, times_ns, side="left"), 0, len(t) - 1)
        prv = np.where(t[nxt] == times_ns, nxt, nxt - 1)
        ok = (prv >= 0) & (t[nxt] >= times_ns) & (t[nxt] - t[np.maximum(prv, 0)] <= max_gap_ns)
        return interpolate_poses(times_ns.astype(float), t.astype(float), np.asarray(self.T, float)), ok


def crop_resize(img: np.ndarray, crop: tuple[float, float, float] | None, size: int) -> np.ndarray:
    """Square crop (centre x, centre y, half side, in view pixels; None = the centred square of
    the shorter side), padded with black where it leaves the image, then resized to size x size."""
    import cv2
    h, w = img.shape[:2]
    cx, cy, r = crop if crop is not None else (w / 2, h / 2, min(h, w) / 2)
    x0, y0, x1, y1 = int(round(cx - r)), int(round(cy - r)), int(round(cx + r)), int(round(cy + r))
    padded = cv2.copyMakeBorder(img, max(0, -y0), max(0, y1 - h), max(0, -x0), max(0, x1 - w), cv2.BORDER_CONSTANT, value=0)
    patch = padded[y0 + max(0, -y0):y1 + max(0, -y0), x0 + max(0, -x0):x1 + max(0, -x0)]
    return cv2.resize(patch, (size, size), interpolation=cv2.INTER_AREA)


def build_episode(out: Path, frame_times_ns: np.ndarray, read_view: Callable[[int, str], np.ndarray],
                  hand_state: Track, hand_target: Track, tcp: PoseTrack, *,
                  crops: dict | None = None, size: int = 224, fps: int = 25, source: str, task: str,
                  max_gap_ns: int = 50_000_000, extra_meta: dict | None = None, views: tuple[str, ...] = VIEWS) -> dict:
    """Write one aligned episode. A step is valid when every track covers its frame time (no gap
    over `max_gap_ns`) and every view in `views` reads; invalid steps keep their slot (the exporter splits there)."""
    import cv2
    views = tuple(views)
    if not views or set(views) - set(VIEWS):
        raise ValueError(f"views must be a non-empty subset of {VIEWS}, not {views}")
    out = Path(out)
    for v in views:
        (out / "frames" / v).mkdir(parents=True, exist_ok=True)
    times = np.asarray(frame_times_ns, np.int64)
    hs, ok_s = hand_state.at(times, max_gap_ns)
    ht, ok_t = hand_target.at(times, max_gap_ns)
    T, ok_p = tcp.at(times, max_gap_ns)
    valid = ok_s & ok_t & ok_p
    state = np.full((len(times), DIM), np.nan, np.float32)
    action = np.full((len(times), DIM), np.nan, np.float32)
    pose = pose9_from_mat(T)
    state[:, :5], state[:, 5:] = hs, pose
    action[:, :5], action[:, 5:] = ht, pose
    unreadable = 0
    for i in np.nonzero(valid)[0]:
        images = []
        for v in views:
            img = read_view(int(i), v)
            if img is None:
                break
            images.append(crop_resize(img, (crops or {}).get(v), size))
        if len(images) != len(views):
            valid[i] = False
            unreadable += 1
            continue
        for v, img in zip(views, images):
            cv2.imwrite(str(out / "frames" / v / f"{i:06d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    state[~valid] = np.nan
    action[~valid] = np.nan
    np.savez_compressed(out / "steps.npz", t_host_ns=times, state=state, action=action, valid=valid)
    meta = dict(
        format="echo aligned episode v1", source=source, task=task, fps=fps, image_size=size, views=list(views),
        crops={v: list((crops or {}).get(v)) if (crops or {}).get(v) is not None else "centred square" for v in views},
        clock="host_monotonic", steps=int(len(times)), valid_steps=int(valid.sum()),
        invalid=dict(hand_state=int((~ok_s).sum()), hand_target=int((~ok_t).sum()), tcp=int((~ok_p).sum()),
                     unreadable_images=unreadable),
        state_layout="hand joints (5, travel fraction), TCP pose (position + 6D rotation, episode frame)",
        action_layout="hand targets (5, travel fraction), TCP pose at that step (same frame)",
        **(extra_meta or {}))
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def load_episode(path: Path) -> tuple[dict, dict]:
    path = Path(path)
    meta = json.loads((path / "meta.json").read_text())
    with np.load(path / "steps.npz") as data:
        steps = {k: data[k] for k in data.files}
    if "t_jetson_ns" in steps and "t_host_ns" not in steps:      # aligned before 2026-11-03 (same clock, old name)
        steps["t_host_ns"] = steps.pop("t_jetson_ns")
    meta.setdefault("views", list(VIEWS))
    return meta, steps


def valid_runs(steps: dict, fps: int, min_len: int = 10) -> list[tuple[int, int]]:
    """[start, stop) runs of consecutive valid steps exactly one frame period apart (half a period
    of slack), at least `min_len` long: a LeRobot episode must be uniformly sampled."""
    valid = np.asarray(steps["valid"], bool)
    t = np.asarray(steps["t_host_ns"], np.int64)
    period = 1e9 / fps
    runs, start = [], None
    for i in range(len(valid)):
        joins = start is not None and valid[i] and abs((t[i] - t[i - 1]) - period) <= period / 2
        if valid[i] and start is None:
            start = i
        elif start is not None and not joins:
            if i - start >= min_len:
                runs.append((start, i))
            start = i if valid[i] else None
    if start is not None and len(valid) - start >= min_len:
        runs.append((start, len(valid)))
    return runs
