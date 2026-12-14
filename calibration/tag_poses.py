#!/usr/bin/env python3
"""Fisheye poses from ArUco tags in the scene: a tag map, then the camera's pose in every frame.

The tags (calibration/targets/make_tag_sheet.py: DICT_4X4_50, 60 mm black squares) are taped in the scene and do not
move during a session. Their relative poses are not measured: they come from frames that see two or more tags at
once. Every frame then gets the camera's pose in the map frame (the reference tag's frame: x right, y up the tag,
z out of the tag), so the glove fisheye during a demo and the robot fisheye during its replay are in one frame, in mm.

    # frames: a glove extraction folder (frames.csv + frames/view0/*.jpg, 640 x 400) or a runner --record-fisheye
    # folder (frames.csv + packed 2560 x 800 JPEGs)
    python calibration/tag_poses.py map    OUT/map.json  --unit glove --frames PROCESSED/glove [--frames ...]
    python calibration/tag_poses.py poses  OUT/glove_poses.csv --map OUT/map.json --unit glove --frames PROCESSED/glove
    python calibration/tag_poses.py poses  OUT/robot_poses.csv --map OUT/map.json --unit robot --frames LOG/policy_..._fisheye
    python calibration/tag_poses.py check  --unit robot --image FRAME.jpg     # which tags one frame sees, and where

Intrinsics come from calibration/config/fisheye_intrinsics.yaml (the `half` model; everything runs at 640 x 400).
Corners beyond --max-angle-deg from the lens axis (default 60: the calibration's corners reach ~65) are not used.
Poses are solved on undistorted, normalised corner coordinates (cv2.fisheye.undistortPoints), so the pinhole PnP
solvers apply.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DICTIONARY = "DICT_4X4_50"
VIEW = (640, 400)


# --------------------------------------------------------------------------- geometry (numpy only)

def tag_corners(size_m: float) -> np.ndarray:
    """A tag's corners in its own frame, ArUco order (top-left, top-right, bottom-right, bottom-left), z = 0."""
    h = size_m / 2
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], float)


def rodrigues(r: np.ndarray) -> np.ndarray:
    r = np.asarray(r, float).ravel(); a = np.linalg.norm(r)
    if a < 1e-12:
        return np.eye(3)
    k = r / a; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def to_T(R, t) -> np.ndarray:
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = np.ravel(t); return T


def inv(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    return to_T(R.T, -R.T @ t)


def mean_pose(Ts: list[np.ndarray]) -> np.ndarray:
    """Chordal rotation mean (SVD of the summed matrices) and median translation."""
    M = sum(T[:3, :3] for T in Ts)
    U, _, Vt = np.linalg.svd(M)
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    return to_T(R, np.median([T[:3, 3] for T in Ts], axis=0))


def angle_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


# --------------------------------------------------------------------------- intrinsics, detection, per-frame poses

def load_intrinsics(unit: str, view: str = "view0", path: Path | None = None):
    import yaml
    doc = yaml.safe_load((path or ROOT / "calibration" / "config" / "fisheye_intrinsics.yaml").read_text())
    r = doc[unit][view]
    h = r["half"]
    K = np.array([[h["fx"], 0, h["cx"]], [0, h["fy"], h["cy"]], [0, 0, 1]], float)
    return K, np.array(r["distortion"], float).reshape(4, 1)


def normalise(px: np.ndarray, K: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Pixels (N, 2) at 640 x 400 -> undistorted normalised image coordinates (N, 2)."""
    import cv2
    return cv2.fisheye.undistortPoints(np.asarray(px, float).reshape(1, -1, 2), K, D).reshape(-1, 2)


TAG_IDS = frozenset(range(6))            # the printed sheet (ids 0-5); other ids are false detections in clutter


def detect(image: np.ndarray, K, D, max_angle_deg: float = 60.0, ids_ok=TAG_IDS) -> dict[int, np.ndarray]:
    """{tag id: normalised corners (4, 2)} for our tags found with every corner within max_angle_deg of the axis."""
    import cv2
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.polygonalApproxAccuracyRate = 0.05
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICTIONARY)), params)
    corners, ids, _ = det.detectMarkers(gray)
    out = {}
    if ids is None:
        return out
    lim = np.tan(np.radians(max_angle_deg))
    for c, i in zip(corners, ids.ravel()):
        if ids_ok is not None and int(i) not in ids_ok:
            continue
        n = normalise(c.reshape(4, 2), K, D)
        if np.all(np.linalg.norm(n, axis=1) < lim):
            out[int(i)] = n
    return out


def tag_in_camera(norm: np.ndarray, size_m: float, f_px: float = 300.0, ratio: float = 3.0,
                  with_ambiguity: bool = False):
    """T_cam_tag from one tag's normalised corners (IPPE square, identity camera matrix). A square seen at an angle
    has two pose solutions; the pose is `clear` when the second explains the corners `ratio` x worse than the first
    (or both fit within 0.3 px and agree within 2 deg). With with_ambiguity: (T, clear)."""
    import cv2
    n, rs, ts, errs = cv2.solvePnPGeneric(tag_corners(size_m), norm.reshape(-1, 1, 2), np.eye(3), None,
                                          flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not n:
        return (None, False) if with_ambiguity else None
    e = np.ravel(errs) * f_px if errs is not None and len(np.ravel(errs)) else np.zeros(n)
    T = [to_T(rodrigues(r), t) for r, t in zip(rs, ts)]
    clear = n == 1 or e[1] > ratio * max(e[0], 0.05) or angle_deg(T[0][:3, :3].T @ T[1][:3, :3]) < 2.0
    return (T[0], bool(clear)) if with_ambiguity else T[0]


def camera_in_map(tags: dict[int, np.ndarray], tag_map: dict[int, np.ndarray], size_m: float, f_px: float):
    """(T_map_cam, rms px, tags used) from every mapped tag in view, or None."""
    import cv2
    used = [i for i in tags if i in tag_map]
    if not used:
        return None
    obj = np.concatenate([(tag_map[i] @ np.c_[tag_corners(size_m), np.ones(4)].T).T[:, :3] for i in used])
    img = np.concatenate([tags[i] for i in used])
    if len(used) == 1:
        T_ct = tag_in_camera(tags[used[0]], size_m)
        if T_ct is None:
            return None
        T_cm = T_ct @ inv(tag_map[used[0]])
    else:
        ok, r, t = cv2.solvePnP(obj, img.reshape(-1, 1, 2), np.eye(3), None, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            return None
        ok, r, t = cv2.solvePnP(obj, img.reshape(-1, 1, 2), np.eye(3), None, r, t, True, cv2.SOLVEPNP_ITERATIVE)
        T_cm = to_T(rodrigues(r), t)
    proj = (T_cm[:3, :3] @ obj.T).T + T_cm[:3, 3]
    err = proj[:, :2] / proj[:, 2:3] - img
    return inv(T_cm), float(np.sqrt(np.mean(np.sum(err ** 2, axis=1))) * f_px), used


# --------------------------------------------------------------------------- tag map

def robust_mean(Ts: list[np.ndarray], pos_m: float = 0.01, rot_deg: float = 3.0) -> tuple[np.ndarray, int]:
    """Medoid of the poses (least summed distance, position m + rotation/100 deg), then the mean of those within
    pos_m and rot_deg of it. Returns (pose, inliers)."""
    k = len(Ts)
    if k > 300:                                   # medoid on an even subsample, mean over all
        sub = [Ts[i] for i in np.linspace(0, k - 1, 300).astype(int)]
    else:
        sub = Ts
    P = np.array([T[:3, 3] for T in sub])
    dpos = np.linalg.norm(P[:, None] - P[None], axis=2)
    R = np.array([T[:3, :3] for T in sub])
    cos = np.clip((np.einsum("aij,bij->ab", R, R) - 1) / 2, -1, 1)
    med = sub[int(np.argmin((dpos + np.degrees(np.arccos(cos)) / 100).sum(1)))]
    inl = [T for T in Ts if np.linalg.norm(T[:3, 3] - med[:3, 3]) < pos_m and angle_deg(med[:3, :3].T @ T[:3, :3]) < rot_deg]
    return (mean_pose(inl) if inl else med), len(inl)


def build_map(observations: list[dict[int, np.ndarray]], ref: int | None = None, refine: int = 3,
              min_links: int = 5) -> tuple[dict[int, np.ndarray], dict]:
    """observations: per frame {tag id: T_cam_tag}, clear poses only. Pairwise T_tagA_tagB from frames that see both
    (robust mean); tags placed along the best-supported links (most inlier frames first, from the reference); then
    `refine` rounds of: each frame's camera from its tags in the map (robust mean of T_map_tag @ inv(T_cam_tag)),
    each tag from those cameras (robust mean of T_map_cam @ T_cam_tag). Returns ({id: T_ref_tag}, report)."""
    pairs: dict[tuple[int, int], list[np.ndarray]] = {}
    seen: dict[int, int] = {}
    for obs in observations:
        for i in obs:
            seen[i] = seen.get(i, 0) + 1
        for a in obs:
            for b in obs:
                if a < b:
                    pairs.setdefault((a, b), []).append(inv(obs[a]) @ obs[b])
    if not seen:
        raise ValueError("no tags seen")
    links = {}
    for (a, b), Ts in pairs.items():
        if len(Ts) >= min_links:
            m, n = robust_mean(Ts)
            if n >= min_links:
                links[(a, b)], links[(b, a)] = (m, n), (inv(m), n)
    support = {i: sum(n for (a, _), (_, n) in links.items() if a == i) for i in seen}
    ref = ref if ref is not None else max(seen, key=lambda i: (support[i], seen[i]))
    tag_map = {ref: np.eye(4)}
    tree = {}
    while True:                                   # Prim: the strongest link from the placed tags to a new one
        cand = [(n, a, b) for (a, b), (_, n) in links.items() if a in tag_map and b not in tag_map]
        if not cand:
            break
        n, a, b = max(cand)
        tag_map[b] = tag_map[a] @ links[(a, b)][0]
        tree[f"{a}->{b}"] = n
    for _ in range(refine):
        cams = []
        for obs in observations:
            est = [tag_map[i] @ inv(T) for i, T in obs.items() if i in tag_map]
            if len(est) >= 2:
                cams.append((robust_mean(est, 0.02, 5.0)[0], obs))
        for i in list(tag_map):
            if i == ref:
                continue
            est = [Tc @ obs[i] for Tc, obs in cams if i in obs]
            if len(est) >= min_links:
                tag_map[i] = robust_mean(est)[0]
    # consistency: each tag's spread over the frames that see it with another
    spread = {}
    for i in tag_map:
        est = []
        for obs in observations:
            others = [tag_map[j] @ inv(T) for j, T in obs.items() if j in tag_map and j != i]
            if i in obs and others:
                est.append(robust_mean(others, 0.02, 5.0)[0] @ obs[i])
        if est:
            d = [np.linalg.norm(T[:3, 3] - tag_map[i][:3, 3]) * 1000 for T in est]
            r = [angle_deg(tag_map[i][:3, :3].T @ T[:3, :3]) for T in est]
            spread[str(i)] = dict(frames=len(est), pos_mm_p50=round(float(np.median(d)), 1),
                                  pos_mm_p90=round(float(np.percentile(d, 90)), 1),
                                  rot_deg_p50=round(float(np.median(r)), 2), rot_deg_p90=round(float(np.percentile(r, 90)), 2))
    unmapped = sorted(set(seen) - set(tag_map))
    return tag_map, dict(reference=ref, frames_per_tag=seen, tree=tree, consistency=spread, unmapped=unmapped)


# --------------------------------------------------------------------------- frame sources

def frame_list(folder: Path) -> list[tuple[int, Path, bool]]:
    """[(host time ns, image path, packed)] from a glove extraction (view0 frames) or a runner recording."""
    folder = Path(folder)
    rows = list(csv.DictReader((folder / "frames.csv").open()))
    if rows and "frame_index" in rows[0]:
        return [(int(r["t_frame_host_ns"]), folder / "frames" / "view0" / f"{int(r['frame_index']):06d}.jpg", False) for r in rows]
    return [(int(r["t_frame_host_ns"]), folder / r["file"], True) for r in rows]


def read_view0(path: Path, packed: bool):
    import cv2
    if packed:
        img = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_2)
        return None if img is None else img[:, : img.shape[1] // 2]
    img = cv2.imread(str(path))
    if img is not None and img.shape[:2] != (VIEW[1], VIEW[0]):
        img = cv2.resize(img, VIEW, interpolation=cv2.INTER_AREA)
    return img


def observe(folders: list[Path], K, D, size_m, max_angle, every: int = 1):
    """[(t_ns, {id: normalised corners})] for frames that see at least one tag."""
    out = []
    for folder in folders:
        for k, (t, path, packed) in enumerate(frame_list(folder)):
            if k % every:
                continue
            img = read_view0(path, packed)
            if img is None:
                continue
            tags = detect(img, K, D, max_angle)
            if tags:
                out.append((t, tags))
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("map", "poses", "check"))
    p.add_argument("out", type=Path, nargs="?")
    p.add_argument("--unit", required=True, choices=("glove", "robot"))
    p.add_argument("--frames", type=Path, action="append", default=[])
    p.add_argument("--image", type=Path)
    p.add_argument("--map", type=Path)
    p.add_argument("--size-mm", type=float, default=60.0, help="black-square edge as measured (60.0)")
    p.add_argument("--max-angle-deg", type=float, default=60.0)
    p.add_argument("--every", type=int, default=1, help="use every Nth frame")
    p.add_argument("--intrinsics", type=Path)
    a = p.parse_args(argv)
    K, D = load_intrinsics(a.unit, path=a.intrinsics)
    size = a.size_mm / 1000

    if a.mode == "check":
        import cv2
        img = cv2.imread(str(a.image))
        if img is not None and img.shape[1] > 2 * VIEW[0]:
            img = cv2.resize(img[:, : img.shape[1] // 2], VIEW, interpolation=cv2.INTER_AREA)
        tags = detect(img, K, D, a.max_angle_deg)
        for i, n in sorted(tags.items()):
            T = tag_in_camera(n, size)
            ang = np.degrees(np.arctan(np.linalg.norm(n.mean(0))))
            print(f"tag {i}: {np.linalg.norm(T[:3, 3]) * 1000:.0f} mm away, {ang:.0f} deg off axis" if T is not None else f"tag {i}: no pose")
        print(f"{len(tags)} tag(s) usable")
        return 0

    obs = observe(a.frames, K, D, size, a.max_angle_deg, a.every)
    if a.mode == "map":
        per_frame, ambiguous = [], 0
        for _, tags in obs:
            got = {}
            for i, n in tags.items():
                T, clear = tag_in_camera(n, size, K[0, 0], with_ambiguity=True)
                if T is not None and clear:
                    got[i] = T
                elif T is not None:
                    ambiguous += 1
            if got:
                per_frame.append(got)
        tag_map, report = build_map(per_frame)
        report["ambiguous_tag_poses_left_out"] = ambiguous
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(dict(dictionary=DICTIONARY, size_m=size, unit=a.unit, frames=[str(f) for f in a.frames],
                                         tags={str(i): T.tolist() for i, T in tag_map.items()}, report=report), indent=1))
        print(json.dumps(report, indent=1))
        print(f"map of {len(tag_map)} tags -> {a.out}")
        return 0

    m = json.loads(a.map.read_text())
    tag_map = {int(i): np.array(T) for i, T in m["tags"].items()}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    n_ok = 0
    with a.out.open("w") as f:
        f.write("t_host_ns,tags,rms_px,x_m,y_m,z_m,r00,r01,r02,r10,r11,r12,r20,r21,r22\n")
        for t, tags in obs:
            res = camera_in_map(tags, tag_map, size, K[0, 0])
            if res is None:
                continue
            T, rms, used = res
            n_ok += 1
            f.write(f"{t},{'|'.join(map(str, used))},{rms:.3f}," + ",".join(f"{v:.6f}" for v in T[:3, 3]) + "," +
                    ",".join(f"{v:.6f}" for v in T[:3, :3].ravel()) + "\n")
    print(f"{n_ok} camera poses of {len(obs)} frames with tags -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
