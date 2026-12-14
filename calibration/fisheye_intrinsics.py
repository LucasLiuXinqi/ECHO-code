#!/usr/bin/env python3
"""Fisheye intrinsics for one learning fisheye unit (view0 and view1), with a live page.

The modules are taken off the hand for this, so the fingers do not hide the board. Hold the 12 x 9
ChArUco board (30 mm squares, 22 mm markers, DICT_5X5_1000, as scale_check.py) in front of the unit and move it so
the corners cover the whole image circle, near and far, tilted both ways. The page shows each view live with the
detected corners, the coverage of the frames kept so far (one cell per 64 x 64 px, inside the lens circle), and
the counts. A frame is kept automatically when a view sees at least --min-corners corners and the board is not where
a kept frame already had it. "Fit" fits cv2.fisheye (equidistant + k1..k4) per view, drops frames far worse than
the rest and fits again; "Save" writes the result and the kept frames.

    python calibration/fisheye_intrinsics.py --name glove                 # the one fisheye unit connected
    python calibration/fisheye_intrinsics.py --name robot --device /dev/v4l/by-path/...-video-index0
    python calibration/fisheye_intrinsics.py --refit OUTPUT/glove_20261124T...   # fit again from saved frames

Frames are fitted at full resolution (1280 x 800 per view); the result is also given at 640 x 400, the resolution
the processed recordings and the runner use. Nothing else may hold the camera. Read-only on the camera.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SQUARES, SQUARE_M, MARKER_M = (12, 9), 0.030, 0.022
FULL = (1280, 800)                      # one view of the packed 2560 x 800 frame
CELL = 64                               # coverage cell, full-resolution px
VIEWS = ("view0", "view1")


# --------------------------------------------------------------------------- board, detection, fit (no camera)

def make_board(legacy: bool = False):
    import cv2
    board = cv2.aruco.CharucoBoard(SQUARES, SQUARE_M, MARKER_M, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_1000))
    board.setLegacyPattern(legacy)
    return board


def make_detector(board, edge_tuned: bool = True):
    """ChArUco detector. edge_tuned (2026-11-24: nothing was found towards the image edge): markers squeezed and curved
    by the fisheye pass the quad test (looser polygon fit, smaller perimeter allowed, wider threshold windows)."""
    import cv2
    params = cv2.aruco.DetectorParameters()
    if edge_tuned:
        params.polygonalApproxAccuracyRate = 0.06
        params.minMarkerPerimeterRate = 0.01
        params.adaptiveThreshWinSizeMin, params.adaptiveThreshWinSizeMax, params.adaptiveThreshWinSizeStep = 3, 63, 10
        params.minCornerDistanceRate = 0.02
    charuco = cv2.aruco.CharucoParameters()
    charuco.tryRefineMarkers = True
    return cv2.aruco.CharucoDetector(board, charuco, params, cv2.aruco.RefineParameters())


def detect(gray: np.ndarray, detector) -> tuple[np.ndarray, np.ndarray] | None:
    """(ids (N,), corners (N, 2)) of the ChArUco corners found, or None."""
    corners, ids, _, _ = detector.detectBoard(gray)
    if ids is None or len(ids) == 0:
        return None
    return ids.ravel().astype(int), corners.reshape(-1, 2).astype(float)


def is_new(ids: np.ndarray, corners: np.ndarray, kept: list[tuple[np.ndarray, np.ndarray]], min_shift_px: float) -> bool:
    """True unless a kept frame had at least half of these corners within min_shift_px on average (the board is
    where it already was)."""
    for kid, kc in kept:
        common, a, b = np.intersect1d(ids, kid, return_indices=True)
        if len(common) >= len(ids) / 2 and np.linalg.norm(corners[a] - kc[b], axis=1).mean() < min_shift_px:
            return False
    return True


def coverage(kept: list[tuple[np.ndarray, np.ndarray]], size=FULL, cell=CELL) -> np.ndarray:
    """Corner counts per cell (rows, cols)."""
    grid = np.zeros((int(np.ceil(size[1] / cell)), int(np.ceil(size[0] / cell))), int)
    for _, c in kept:
        ix = np.clip((c / cell).astype(int), 0, [grid.shape[1] - 1, grid.shape[0] - 1])
        np.add.at(grid, (ix[:, 1], ix[:, 0]), 1)
    return grid


def lit_cells(brightest: np.ndarray | None, size=FULL, cell=CELL, level: float = 30.0) -> np.ndarray:
    """Cells whose brightest mean so far is above `level`: the lens image, wherever its rim really is (the rim fit on
    a busy scene was ~100 px off on 2026-11-24). All cells until a frame has been seen."""
    rows, cols = int(np.ceil(size[1] / cell)), int(np.ceil(size[0] / cell))
    if brightest is None:
        return np.ones((rows, cols), bool)
    return brightest > level


def cell_means(gray: np.ndarray, cell=CELL) -> np.ndarray:
    h, w = gray.shape
    rows, cols = int(np.ceil(h / cell)), int(np.ceil(w / cell))
    pad = np.zeros((rows * cell, cols * cell), float); pad[:h, :w] = gray
    return pad.reshape(rows, cell, cols, cell).mean(axis=(1, 3))


def circle_cells(circle: dict | None, size=FULL, cell=CELL) -> np.ndarray:
    """Cells whose centre lies inside the lens circle (all cells when the circle is unknown)."""
    rows, cols = int(np.ceil(size[1] / cell)), int(np.ceil(size[0] / cell))
    if not circle:
        return np.ones((rows, cols), bool)
    yy, xx = np.mgrid[0:rows, 0:cols]
    cx, cy = (xx + 0.5) * cell, (yy + 0.5) * cell
    return np.hypot(cx - circle["cx"], cy - circle["cy"]) < circle["r"] * 0.97


def fit(frames: list[tuple[np.ndarray, np.ndarray]], board, size=FULL, min_corners: int = 8,
        drop_factor: float = 3.0) -> dict:
    """cv2.fisheye fit over frames [(ids, corners)]. Frames whose RMS is over drop_factor x the median are dropped and
    the fit repeated once. Returns K, D, rms, per-frame rms, frames used and dropped (indices into `frames`)."""
    import cv2
    obj_all = board.getChessboardCorners().astype(np.float64)
    def spread(ids):
        """Corners over at least 3 board rows and 3 columns: a frame with them all on one or two lines breaks
        cv2.fisheye's extrinsic start (InitExtrinsics norm_u1 assertion, glove 2026-11-24)."""
        o = obj_all[ids]
        return len(np.unique(np.round(o[:, 0], 6))) >= 3 and len(np.unique(np.round(o[:, 1], 6))) >= 3
    use = [i for i, (ids, _) in enumerate(frames) if len(ids) >= min_corners and spread(ids)]
    if len(use) < 6:
        raise ValueError(f"need at least 6 frames with {min_corners}+ corners, have {len(use)}")

    flag = lambda n: next(getattr(m, k) for m, k in ((cv2.fisheye, n), (cv2, f"fisheye_{n}"), (cv2, n)) if hasattr(m, k))  # 4.x / 5.x names
    flags = flag("CALIB_RECOMPUTE_EXTRINSIC") | flag("CALIB_FIX_SKEW") | flag("CALIB_USE_INTRINSIC_GUESS")
    one_by_n = int(cv2.__version__.split(".")[0]) >= 5     # OpenCV 5 wants (1, N, c) point arrays; 4.x (N, 1, c)
    full_crit = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 200, 1e-9)

    def calibrate(idx, K_init, D_init, extra=0, crit=full_crit):
        shape = (lambda x, c: x.reshape(1, -1, c)) if one_by_n else (lambda x, c: x.reshape(-1, 1, c))
        obj = [shape(obj_all[frames[i][0]], 3) for i in idx]
        img = [shape(frames[i][1].astype(np.float64), 2) for i in idx]
        return (obj, img, *cv2.fisheye.calibrate(obj, img, size, K_init.copy(), D_init.copy(), flags=flags | extra, criteria=crit))

    def screen(idx, K_init, D_init):
        """Frames whose own extrinsic start fails (InitExtrinsics norm_u1 assertion; glove 2026-11-24)."""
        bad = []
        for i in idx:
            try:
                calibrate([i], K_init, D_init, flag("CALIB_FIX_INTRINSIC"), (cv2.TERM_CRITERIA_COUNT, 3, 0))
            except cv2.error:
                bad.append(i)
        return bad

    reach = {i: float(np.hypot(*(frames[i][1] - np.array(size) / 2).T).max()) for i in use}
    K0 = np.array([[size[0] / 4, 0, size[0] / 2], [0, size[0] / 4, size[1] / 2], [0, 0, 1]], float)
    D0 = np.zeros((4, 1))
    # Stage 1: the central frames (corners within 40 % of the image width of its centre) for a first lens.
    central = [i for i in use if reach[i] < 0.4 * size[0]]
    central = [i for i in central if i not in screen(central, K0, D0)]
    if len(central) >= 6:
        try:
            _, _, _, K0, D0, _, _ = calibrate(central, K0, D0)
        except cv2.error:
            pass
    # Stage 2: screen every frame against that lens; stage 3: the joint fit from it, dropping the frame that reaches
    # furthest out if the joint fit still fails (at most 10 times).
    start_failed = screen(use, K0, D0)
    use = [i for i in use if i not in start_failed]

    def run(idx):
        idx = list(idx)
        for _ in range(10):
            if len(idx) < 6:
                break
            try:
                obj, img, rms, K, D, rv, tv = calibrate(idx, K0, D0)
                break
            except cv2.error:
                worst = max(idx, key=lambda i: reach[i])
                idx.remove(worst); start_failed.append(worst)
        else:
            raise ValueError("the fit kept failing after dropping 10 frames")
        if len(idx) < 6:
            raise ValueError(f"need at least 6 usable frames, have {len(idx)}")
        per = []
        for o, im, r, t in zip(obj, img, rv, tv):
            proj, _ = cv2.fisheye.projectPoints(o, r, t, K, D)
            per.append(float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - im.reshape(-1, 2)) ** 2, axis=1)))))
        return rms, K, D, per, idx

    rms, K, D, per, use = run(use)
    med = float(np.median(per))
    keep = [i for i, e in zip(use, per) if e <= drop_factor * max(med, 0.1)]
    dropped = sorted(set(use) - set(keep))
    if dropped and len(keep) >= 6:
        rms, K, D, per, use = run(keep)
    dropped = sorted(set(dropped) | set(start_failed))
    return dict(K=K, D=D.ravel(), rms=float(rms), per_frame_rms=dict(zip(use, per)), used=use, dropped=dropped,
                start_failed=start_failed,
                corners=int(sum(len(frames[i][0]) for i in use)))


def half_resolution(K: np.ndarray) -> np.ndarray:
    """K at 640 x 400 from K at 1280 x 800 (the decoder's 2x reduction: x_half = (x + 0.5) / 2 - 0.5)."""
    Kh = K.copy().astype(float)
    Kh[0, 0] /= 2; Kh[1, 1] /= 2
    Kh[0, 2] = (K[0, 2] + 0.5) / 2 - 0.5; Kh[1, 2] = (K[1, 2] + 0.5) / 2 - 0.5
    return Kh


def result_dict(name: str, view: str, res: dict, circle: dict | None, meta: dict) -> dict:
    K, Kh = res["K"], half_resolution(res["K"])
    cam = lambda k, size: dict(width=size[0], height=size[1], fx=float(k[0, 0]), fy=float(k[1, 1]),
                               cx=float(k[0, 2]), cy=float(k[1, 2]))
    return dict(unit=name, view=view, model="opencv fisheye (equidistant, k1..k4)",
                full=cam(K, FULL), half=cam(Kh, (FULL[0] // 2, FULL[1] // 2)),
                distortion=[float(v) for v in res["D"]], rms_px_full=round(res["rms"], 4),
                frames_used=len(res["used"]), frames_dropped=len(res["dropped"]), corners=res["corners"],
                lens_circle_full=circle, **meta)


# --------------------------------------------------------------------------- live station

class Station:
    def __init__(self, a):
        import cv2
        sys.path.insert(0, str(ROOT / "data_collection"))
        import camera_focus as cf
        self.cv2, self.cf, self.a = cv2, cf, a
        device = a.device
        if device is None:
            found = cf.find_fisheyes()
            if len(found) != 1:
                raise SystemExit(f"{len(found)} fisheye units found {[str(p) for p in found]}: connect one, or give --device")
            device = found[0]
        cf.ensure_helper(a.helper)
        self.camera = cf.Camera(a.name, Path(device), a.helper).start()
        self.board = make_board(a.legacy)
        self.detector = make_detector(self.board, not a.default_detector)
        self.lock = threading.Lock()
        self.kept = {v: [] for v in VIEWS}
        self.images = {v: [] for v in VIEWS}
        self.circle = {v: None for v in VIEWS}
        self.brightest = {v: None for v in VIEWS}
        self.live = {v: None for v in VIEWS}
        self.jpeg = {v: None for v in VIEWS}
        self.results, self.note, self.paused, self.serial = {}, "", False, 0
        self.last_keep = {v: 0.0 for v in VIEWS}
        self.started = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.meta = dict(device=str(device), port=cf.port_of(Path(device)), board="ChArUco 12x9, 30 mm, 22 mm markers, DICT_5X5_1000",
                         legacy_pattern=bool(a.legacy), recorded_utc=self.started)

    def step(self) -> None:
        cv2 = self.cv2
        got = self.camera.take(self.serial)
        if got is None:
            time.sleep(0.02)
            return
        self.serial, jpeg = got[0], got[1]
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if img is None or img.shape[1] < 2 * FULL[0] - 2:
            return
        now = time.monotonic()
        for k, view in enumerate(VIEWS):
            full = np.ascontiguousarray(img[:, k * FULL[0]:(k + 1) * FULL[0]])
            gray = cv2.cvtColor(full, cv2.COLOR_BGR2GRAY)
            m = cell_means(gray)
            self.brightest[view] = m if self.brightest[view] is None else np.maximum(self.brightest[view], m)
            if self.circle[view] is None:
                c = self.cf.fit_lens_circle(cv2.resize(gray, (FULL[0] // 2, FULL[1] // 2), interpolation=cv2.INTER_AREA))
                if c and c.get("r"):
                    self.circle[view] = dict(cx=round(2 * c["cx"] + 0.5, 1), cy=round(2 * c["cy"] + 0.5, 1), r=round(2 * c["r"], 1))
            det = detect(gray, self.detector)
            kept_now = False
            with self.lock:
                if (det and not self.paused and len(det[0]) >= self.a.min_corners and now - self.last_keep[view] > 0.4
                        and is_new(*det, self.kept[view], self.a.min_shift_px)):
                    self.kept[view].append(det); self.images[view].append(gray.copy())
                    self.last_keep[view] = now; kept_now = True
                self.live[view] = (len(det[0]) if det else 0, kept_now)
                self.jpeg[view] = self.render(full, view, det, kept_now)

    def render(self, full, view, det, kept_now) -> bytes:
        cv2 = self.cv2
        show = cv2.resize(full, (FULL[0] // 2, FULL[1] // 2), interpolation=cv2.INTER_AREA)
        grid = coverage(self.kept[view]); inside = lit_cells(self.brightest[view])
        over = show.copy()
        for r in range(grid.shape[0]):
            for c in range(grid.shape[1]):
                if inside[r, c]:
                    col = (0, 160, 0) if grid[r, c] >= 4 else (0, 200, 220) if grid[r, c] else (0, 0, 200)
                    cv2.rectangle(over, (c * CELL // 2, r * CELL // 2), ((c + 1) * CELL // 2 - 1, (r + 1) * CELL // 2 - 1), col, -1)
        show = cv2.addWeighted(over, 0.25, show, 0.75, 0)
        if det:
            for x, y in det[1] / 2:
                cv2.circle(show, (int(x), int(y)), 2, (0, 255, 0) if len(det[0]) >= self.a.min_corners else (0, 140, 255), -1)
        n = len(det[0]) if det else 0
        cv2.putText(show, f"{self.a.name} {view}: {n} corners, kept {len(self.kept[view])}" + ("  KEPT" if kept_now else ""),
                    (8, 22), 0, 0.55, (255, 255, 255), 2)
        ok, jpeg = cv2.imencode(".jpg", show, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return jpeg.tobytes() if ok else b""

    def status(self) -> dict:
        with self.lock:
            out = dict(name=self.a.name, paused=self.paused, note=self.note, camera=self.camera.status(), views={})
            for v in VIEWS:
                grid, inside = coverage(self.kept[v]), lit_cells(self.brightest[v])
                out["views"][v] = dict(kept=len(self.kept[v]), live_corners=(self.live[v] or (0, False))[0],
                                       coverage_pct=round(100 * float(((grid > 0) & inside).sum()) / max(1, int(inside.sum())), 1),
                                       circle=self.circle[v],
                                       fit={k: self.results[v][k] for k in ("rms", "used", "dropped", "corners")} if v in self.results else None)
            return json.loads(json.dumps(out, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))

    def do_fit(self) -> str:
        notes = []
        for v in VIEWS:
            with self.lock:
                frames = list(self.kept[v])
            try:
                r = fit(frames, self.board); self.results[v] = r
                notes.append(f"{v}: rms {r['rms']:.3f} px over {len(r['used'])} frames ({len(r['dropped'])} dropped), "
                             f"fx {r['K'][0, 0]:.1f} cx {r['K'][0, 2]:.1f} cy {r['K'][1, 2]:.1f}")
            except Exception as exc:
                notes.append(f"{v}: {exc}")
        self.note = "; ".join(notes)
        return self.note

    def save(self) -> str:
        import yaml
        cv2 = self.cv2
        out = Path(self.a.output) / f"{self.a.name}_{self.started}"
        for v in VIEWS:
            d = out / v; d.mkdir(parents=True, exist_ok=True)
            with self.lock:
                imgs, kept = list(self.images[v]), list(self.kept[v])
            for i, g in enumerate(imgs):
                if g is not None:                   # resumed frames: their images stay in the resumed folder
                    cv2.imwrite(str(d / f"{i:04d}.png"), g)
            (d / "detections.json").write_text(json.dumps([dict(ids=k[0].tolist(), corners=k[1].tolist()) for k in kept]))
        res = {v: result_dict(self.a.name, v, self.results[v], self.circle[v], self.meta) for v in VIEWS if v in self.results}
        (out / "intrinsics.yaml").write_text(yaml.safe_dump(res, sort_keys=False))
        (out / "circles.json").write_text(json.dumps(self.circle))
        self.note = f"saved {out} ({', '.join(res) or 'no fit yet: frames only'})"
        return self.note

    def reset(self) -> None:
        with self.lock:
            self.kept = {v: [] for v in VIEWS}; self.images = {v: [] for v in VIEWS}; self.results = {}; self.note = "reset"


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>fisheye intrinsics</title>
<style>body{font-family:sans-serif;background:#111;color:#ddd;margin:12px}img{width:640px;max-width:48vw;margin:2px}
button{font-size:16px;margin:4px;padding:6px 14px}pre{white-space:pre-wrap;font-size:13px}</style></head><body>
<div><img id="v0" src="/view0.jpg"><img id="v1" src="/view1.jpg"></div>
<div><button onclick="act('fit')">Fit</button><button onclick="act('save')">Save</button>
<button onclick="act('pause')">Pause / resume keeping</button><button onclick="if(confirm('drop all kept frames?'))act('reset')">Reset</button></div>
<p>Cells inside the lens circle: red none yet, yellow 1-3 corners, green 4+. Cover the whole circle, near and far, tilted both ways;
aim for 30+ kept frames per view and 80 %+ coverage, then Fit (rms under ~0.5 px), then Save.</p>
<pre id="s"></pre>
<script>
function act(a){fetch('/'+a).then(r=>r.text()).then(t=>{document.getElementById('s').textContent=t})}
setInterval(()=>{for(const [id,v] of [['v0','view0'],['v1','view1']]){document.getElementById(id).src='/'+v+'.jpg?'+Date.now()}},300);
setInterval(()=>{fetch('/status.json').then(r=>r.json()).then(j=>{document.getElementById('s').textContent=JSON.stringify(j,null,1)})},1000);
</script></body></html>"""


def serve(st: Station, port: int) -> ThreadingHTTPServer:
    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, body: bytes, kind: str):
            self.send_response(200); self.send_header("Content-Type", kind); self.send_header("Cache-Control", "no-store")
            self.end_headers(); self.wfile.write(body)

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/":
                return self.send(PAGE.encode(), "text/html")
            if path in ("/view0.jpg", "/view1.jpg"):
                return self.send(st.jpeg[path[1:6]] or b"", "image/jpeg")
            if path == "/status.json":
                return self.send(json.dumps(st.status()).encode(), "application/json")
            if path == "/fit":
                return self.send(st.do_fit().encode(), "text/plain")
            if path == "/save":
                return self.send(st.save().encode(), "text/plain")
            if path == "/pause":
                st.paused = not st.paused
                return self.send(f"keeping {'paused' if st.paused else 'on'}".encode(), "text/plain")
            if path == "/reset":
                st.reset(); return self.send(b"reset", "text/plain")
            self.send_response(404); self.end_headers()

    httpd = ThreadingHTTPServer(("127.0.0.1", port), H)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def refit(folder: Path, legacy: bool) -> int:
    import yaml
    folder = Path(folder); board = make_board(legacy)
    circles = json.loads((folder / "circles.json").read_text()) if (folder / "circles.json").exists() else {}
    res = {}
    for v in VIEWS:
        f = folder / v / "detections.json"
        if not f.exists():
            continue
        frames = [(np.array(d["ids"], int), np.array(d["corners"], float)) for d in json.loads(f.read_text())]
        try:
            r = fit(frames, board)
        except ValueError as exc:                    # e.g. the robot unit's view1 (no module since the swap)
            print(f"{v}: not fitted ({exc})")
            continue
        print(f"{v}: rms {r['rms']:.3f} px, {len(r['used'])} frames, {len(r['dropped'])} dropped, K {np.round(r['K'], 2).tolist()}, D {np.round(r['D'], 4).tolist()}")
        res[v] = result_dict(folder.name.split("_")[0], v, r, circles.get(v), dict(refit_from=str(folder), legacy_pattern=legacy))
    (folder / "intrinsics_refit.yaml").write_text(yaml.safe_dump(res, sort_keys=False))
    print(f"wrote {folder / 'intrinsics_refit.yaml'}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", help="which unit: glove or robot (the modules are off the hand: you say which)")
    p.add_argument("--device", type=Path, help="the unit's video node (default: the one fisheye connected)")
    p.add_argument("--helper", type=Path, default=ROOT / "data_collection" / "build" / "umi_capture")
    p.add_argument("--port", type=int, default=8768)
    p.add_argument("--output", type=Path, default=Path("$ECHO_DATA/calibration/fisheye"))
    p.add_argument("--min-corners", type=int, default=12)
    p.add_argument("--min-shift-px", type=float, default=40.0, help="a kept frame must move the board this far (full res)")
    p.add_argument("--legacy", action="store_true", help="the board's legacy ChArUco layout (ours is not)")
    p.add_argument("--refit", type=Path, help="fit again from a saved folder; no camera")
    p.add_argument("--resume", type=Path, help="start with a saved session's kept frames (detections; images stay there)")
    p.add_argument("--default-detector", action="store_true", help="OpenCV's default marker detection (no edge tuning)")
    a = p.parse_args(argv)
    if a.refit:
        return refit(a.refit, a.legacy)
    if not a.name:
        p.error("--name glove|robot")
    st = Station(a)
    if a.resume:
        for v in VIEWS:
            f = Path(a.resume) / v / "detections.json"
            if f.exists():
                st.kept[v] = [(np.array(d["ids"], int), np.array(d["corners"], float)) for d in json.loads(f.read_text())]
                st.images[v] = [None] * len(st.kept[v])
        st.meta["resumed_from"] = str(a.resume)
        print(f"resumed {a.resume}: " + ", ".join(f"{v} {len(st.kept[v])} frames" for v in VIEWS), flush=True)
    serve(st, a.port)
    print(f"{a.name}: {st.meta['device']} ({st.meta['port']}); page http://localhost:{a.port}  (Ctrl-C stops; save first)", flush=True)
    shown = ""
    try:
        while True:
            if st.camera.error != shown:
                shown = st.camera.error
                print(f"camera: {shown or 'streaming'}", flush=True)
            if st.camera.error:
                time.sleep(0.5)
            st.step()
    except KeyboardInterrupt:
        pass
    finally:
        st.camera.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
