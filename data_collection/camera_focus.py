#!/usr/bin/env python3
"""Live focus stream for the learning fisheyes, in a browser.

Each fisheye unit sends one packed 2560 x 800 MJPEG frame (view0 | view1) through the capture helper the recorders
use (umi_capture.c). For every view the page shows, live:
- the lens image circle (the rim where the image rises out of the dark ring around it, on rays from the centre,
  robust circle fit, on a short running mean), its centre and radius in 640 x 400 view pixels, the scale of the
  processed recordings; the panel says when the fit is uncertain (few rim points, or a large fit error); on the glove's panels the robot
  camera's circle for the same view is drawn as the target, with the radius difference in per cent;
- sharpness in a box you click onto a chart: the variance of the Laplacian divided by the box's intensity variance,
  so a gain or auto-exposure change does not move it; the value now, its peak since the last reset and a 30 s
  history, and the box at full resolution (one screen pixel per camera pixel, enlarged 1.5x).
Focusing a screw-in lens moves it along its axis, so the circle radius and the sharpness change together: turn
until the sharpness peaks (it falls again past the peak) and read the radius against the robot camera's.

The glove camera is shown rotated 180 degrees (it sits rotated in its mount, measured 2026-10-24); the page toggles
that, or start with --glove-rotation 0 once it is turned in its mount.

    python data_collection/camera_focus.py                       # finds the fisheyes, serves http://localhost:8765
    python data_collection/camera_focus.py --robot-cam /dev/v4l/by-path/...-video-index0 --glove-cam ...

How to reach the page from another computer is printed at start. Read-only on the cameras: their control list (v4l2-ctl, if installed) is shown and
saved, nothing is set. No recording may hold the cameras at the same time. Snapshots (packed frames as received,
the panels, metrics) and session.json go to --output.
"""
from __future__ import annotations

import argparse
import getpass
import json
import math
import os
import re
import select
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from capture_sources import unpack_umi_header  # noqa: E402
from echo.provenance import code_commit  # noqa: E402

FISHEYE_USB_ID = ("1bcf", "2d4f")        # Sunplus packed two-view USB camera (both units report the same name)
ROLES = ("robot", "glove")
VIEWS = ("view0", "view1")
VIEW_W, VIEW_H = 640, 400                # panel and fit scale: the processed recordings' view size
#: the workstation's ports (the site's teleop_view script): robot hand's camera at usb-0:3, glove's at usb-0:4.
DEFAULT_PORTS = dict(robot="-usb-0:3:", glove="-usb-0:4:")
HISTORY_S = 30.0
RADIUS_TOLERANCE = 0.02                  # part 19's pass band: within 2 % of the robot camera's radius
MIN_TEXTURE_STD = 6.0                    # grey levels; below this the box sees no chart and the peak is not updated
SKIP_FRAMES = 12                         # after each helper start: view0 is dark while the exposure settles

GREEN, MAGENTA, YELLOW, RED, ORANGE, WHITE, GREY = ((80, 220, 80), (255, 80, 255), (0, 220, 255), (60, 60, 255),
                                                   (0, 160, 255), (255, 255, 255), (150, 150, 150))


# --------------------------------------------------------------------------- measurements

def fit_circle_rowscan(gray: np.ndarray, threshold: float | None = None, min_points: int = 40) -> dict | None:
    """A first estimate of the lens image circle, from the dark border inward (the starting point of
    `fit_lens_circle`).

    Per row, the first pixel brighter than the threshold from each side (linear sub-pixel crossing); a row whose end
    is already bright (the circle runs off the frame there) gives no point on that side. An algebraic circle fit,
    then points more than three robust sigmas (at least 1.5 px) off the circle are dropped and the fit repeated.
    A fixed threshold stops at dark scene just inside the rim: on the first teleop-view recording it put robot view0
    at r 280.6 (fit error 9.4 px) where the rim is at 289.4, so it only seeds the radial fit.
    """
    g = np.asarray(gray, np.float32)
    h, w = g.shape
    t = float(threshold) if threshold is not None else max(20.0, 0.35 * float(np.percentile(g, 95)))
    bright = g > t
    rows = np.nonzero(bright.any(axis=1))[0]
    if rows.size == 0:
        return None
    left = np.argmax(bright[rows], axis=1)
    right = w - 1 - np.argmax(bright[rows, ::-1], axis=1)
    xs, ys = [], []
    lm = left > 0
    if lm.any():
        r_, x_ = rows[lm], left[lm]
        a, b = g[r_, x_ - 1], g[r_, x_]
        xs.append(x_ - 1 + (t - a) / np.maximum(b - a, 1e-6))
        ys.append(r_.astype(np.float64))
    rm = (right < w - 1) & (right > left)
    if rm.any():
        r_, x_ = rows[rm], right[rm]
        a, b = g[r_, x_], g[r_, x_ + 1]
        xs.append(x_ + (a - t) / np.maximum(a - b, 1e-6))
        ys.append(r_.astype(np.float64))
    if not xs:
        return None
    x = np.concatenate(xs).astype(np.float64)
    y = np.concatenate(ys)
    if x.size < min_points:
        return None
    cx, cy, r, rms, kept = _robust_circle(x, y, min_points, 1.5)
    return dict(cx=round(cx, 2), cy=round(cy, 2), r=round(r, 2), rms=round(rms, 2), points=kept,
                points_found=int(x.size), threshold=round(t, 1))


def _robust_circle(x: np.ndarray, y: np.ndarray, min_points: int, floor_px: float):
    keep = np.ones(x.size, bool)
    for _ in range(6):
        cx, cy, r = _circle_lsq(x[keep], y[keep])
        res = np.hypot(x - cx, y - cy) - r
        k = res[keep]
        sigma = 1.4826 * float(np.median(np.abs(k - np.median(k))))
        new = np.abs(res) < max(floor_px, 3.0 * sigma)
        if new.sum() < min_points or (new == keep).all():
            break
        keep = new
    cx, cy, r = _circle_lsq(x[keep], y[keep])
    res = np.hypot(x[keep] - cx, y[keep] - cy) - r
    return cx, cy, r, float(np.sqrt(np.mean(res ** 2))), int(keep.sum())


def fit_lens_circle(gray: np.ndarray, init: dict | None = None, *, n_angles: int = 360,
                    min_contrast: float = 20.0, min_points: int = 40) -> dict | None:
    """The lens image circle at its optical rim, in the image's pixels.

    Along rays from the current centre estimate, the rim is where the profile rises out of the dark valley that
    rings the image (between the image and the lit lens barrel outside it): per ray, the valley is the minimum near
    the estimated radius, the inside level the median 8 to 20 px further in, and the rim the half-way crossing
    between the two (sub-pixel). A half-way crossing stays put when defocus widens the edge, which a fixed threshold
    does not. Rays whose rise is under `min_contrast` grey levels (dark scene against the rim) give no point, rays
    whose rim leaves the frame are skipped (the circle is clipped top and bottom), and a robust circle fit drops the
    rest of the outliers. Two passes, the second on the first's circle; seeded by `init` (the previous fit) or the
    row scan. On the first teleop-view recording (2026-10-24, 300-frame means, 640 x 400): robot view0 r 289.4,
    glove view0 r 303.3 (rotated 180), robot view1 295.9; single frames within 0.4 px (interquartile range).
    """
    import cv2
    g = cv2.GaussianBlur(np.asarray(gray, np.float32), (5, 5), 0)
    h, w = g.shape
    if init is None:
        init = fit_circle_rowscan(g)
        if init is None:
            return None
    cx, cy, r = float(init["cx"]), float(init["cy"]), float(init["r"])
    step = 0.5
    th = np.linspace(0.0, 2 * np.pi, n_angles, endpoint=False)
    cos, sin = np.cos(th), np.sin(th)
    found = 0
    for inner, outer in ((45.0, 30.0), (30.0, 15.0)):
        rho = np.arange(r - inner, r + outer + 1e-9, step)
        X = (cx + np.outer(cos, rho)).astype(np.float32)
        Y = (cy + np.outer(sin, rho)).astype(np.float32)
        j_rim = int(round((inner + 5.0) / step))          # the rim (plus 5 px) must be inside the frame
        inside = (X[:, :j_rim] >= 0) & (X[:, :j_rim] <= w - 1) & (Y[:, :j_rim] >= 0) & (Y[:, :j_rim] <= h - 1)
        rays = np.nonzero(inside.all(axis=1))[0]
        if rays.size == 0:
            return None
        prof = cv2.remap(g, X[rays], Y[rays], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        n, m = prof.shape
        j_lo = int(round(0.4 * inner / step))             # valley searched from 0.6 x inner inside the estimate out
        jv = j_lo + np.argmin(prof[:, j_lo:], axis=1)
        low = prof[np.arange(n), jv]
        b0, b1 = int(20 / step), int(8 / step)            # inside level: 8 to 20 px inside the valley
        cols = jv[:, None] + np.arange(-b0, -b1)[None, :]
        band = np.where(cols >= 0, prof[np.arange(n)[:, None], np.clip(cols, 0, m - 1)], np.nan)
        enough = (cols >= 0).sum(axis=1) >= 4
        level = np.full(n, -np.inf)
        level[enough] = np.nanmedian(band[enough], axis=1)
        half = low + 0.5 * (level - low)
        # the last sample at or above half level, going inward from the valley
        above = (prof >= half[:, None]) & (np.arange(m)[None, :] <= jv[:, None])
        has = above.any(axis=1)
        j = m - 1 - np.argmax(above[:, ::-1], axis=1)
        ok = enough & (level - low >= min_contrast) & has & (j > 0) & (j < jv)
        if ok.sum() < min_points:
            return None
        k, jj = np.nonzero(ok)[0], j[ok]
        p0, p1 = prof[k, jj], prof[k, jj + 1]
        rr = rho[jj] + step * (p0 - half[k]) / np.maximum(p0 - p1, 1e-6)
        a = rays[k]
        xs, ys = cx + rr * cos[a], cy + rr * sin[a]
        found = int(ok.sum())
        cx, cy, r, rms, kept = _robust_circle(xs.astype(np.float64), ys.astype(np.float64), min_points, 1.0)
    return dict(cx=round(cx, 2), cy=round(cy, 2), r=round(r, 2), rms=round(rms, 2), points=kept,
                points_found=found, rays_in_frame=int(rays.size))


def _circle_lsq(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Algebraic (Kasa) circle fit: x^2 + y^2 = a x + b y + c."""
    A = np.column_stack([x, y, np.ones_like(x)])
    (a, b, c), *_ = np.linalg.lstsq(A, x * x + y * y, rcond=None)
    cx, cy = a / 2.0, b / 2.0
    return float(cx), float(cy), float(math.sqrt(max(c + cx * cx + cy * cy, 0.0)))


def sharpness(gray: np.ndarray) -> tuple[float, float]:
    """Focus measure of a grey patch and its texture (intensity standard deviation, grey levels).

    100 x var(Laplacian) / var(intensity) after a 3 x 3 Gaussian against pixel noise. Defocus removes the fine
    detail the Laplacian sees and barely changes the overall contrast, so the measure peaks at best focus; a gain or
    exposure change scales both variances alike, so it does not move. Comparable between cameras only on the same
    chart at the same distance and light.
    """
    import cv2
    g = cv2.GaussianBlur(np.asarray(gray, np.float32), (3, 3), 0)
    var_i = float(g.var())
    lap = cv2.Laplacian(g, cv2.CV_32F, ksize=3)
    return 100.0 * float(lap.var()) / max(var_i, 1e-6), math.sqrt(var_i)


# --------------------------------------------------------------------------- cameras

def find_fisheyes(sys_root: Path = Path("/sys/class/video4linux"),
                  by_path: Path = Path("/dev/v4l/by-path")) -> list[Path]:
    """Capture nodes of every connected fisheye unit, as by-path links when udev made them (the units share one USB
    name and have no serial, so the port is what tells them apart)."""
    nodes = []
    for d in sorted(sys_root.glob("video*")):
        try:
            usb = (d / "device").resolve().parent
            ident = ((usb / "idVendor").read_text().strip(), (usb / "idProduct").read_text().strip())
            index = (d / "index").read_text().strip()
        except OSError:
            continue
        if ident == FISHEYE_USB_ID and index == "0":
            nodes.append(d.name)
    links = {}
    for link in sorted(by_path.glob("*-video-index0")) if by_path.is_dir() else []:
        links.setdefault(Path(os.path.realpath(link)).name, link)
    return [links.get(n, Path("/dev") / n) for n in nodes]


def assign_roles(found: list[Path], ports: dict = DEFAULT_PORTS, swap: bool = False) -> tuple[dict, list]:
    """Robot and glove camera by USB port; units on other ports fill the missing roles in order (returned as
    guessed: the panels name each camera's port, and --swap turns them round)."""
    roles, rest = {}, []
    for p in found:
        role = next((r for r in ROLES if r not in roles and ports.get(r) and ports[r] in p.name), None)
        if role:
            roles[role] = p
        else:
            rest.append(p)
    guessed = []
    for role in ROLES:
        if role not in roles and rest:
            roles[role] = rest.pop(0)
            guessed.append(role)
    if swap:
        roles = {("glove" if r == "robot" else "robot"): p for r, p in roles.items()}
        guessed = [("glove" if r == "robot" else "robot") for r in guessed]
    return {r: roles[r] for r in ROLES if r in roles}, guessed


def port_of(device: Path) -> str:
    m = re.search(r"usb-([0-9:.]+?):\d+\.\d+-video", Path(device).name)
    return f"usb-{m.group(1)}" if m else Path(device).name


def read_controls(device: Path) -> dict:
    """The camera's V4L2 controls (read only), via v4l2-ctl when it is installed."""
    tool = shutil.which("v4l2-ctl")
    if not tool:
        return dict(available=False, note="v4l2-ctl not installed (package v4l-utils)")
    try:
        out = subprocess.run([tool, "-d", str(device), "--list-ctrls-menus"], capture_output=True, text=True,
                             timeout=5)
    except (OSError, subprocess.TimeoutExpired) as e:
        return dict(available=False, note=f"v4l2-ctl failed: {e}")
    values = {}
    for line in out.stdout.splitlines():
        m = re.match(r"\s*(\w+)\s+0x[0-9a-f]+\s+\((\w+)\)\s*:\s*(.*)$", line)
        if m:
            v = re.search(r"value=(-?\d+)(?:\s+\(([^)]*)\))?", m.group(3))
            values[m.group(1)] = dict(type=m.group(2), value=int(v.group(1)) if v else None,
                                      label=(v.group(2) if v else None), inactive="inactive" in m.group(3),
                                      spec=m.group(3).strip())
    return dict(available=out.returncode == 0, text=out.stdout, error=out.stderr.strip(), values=values)


def controls_summary(controls: dict) -> str:
    """One line for the panel: white balance, exposure, gain, power line."""
    if not controls.get("available"):
        return controls.get("note") or "controls not read"
    v = controls.get("values", {})

    def val(*names):
        for n in names:
            if n in v and v[n]["value"] is not None:
                return v[n]
        return None
    parts = []
    wb = val("white_balance_automatic", "white_balance_temperature_auto")
    wbt = val("white_balance_temperature")
    if wb is not None:
        parts.append("WB auto" if wb["value"] else f"WB {wbt['value'] if wbt else '?'} K")
    ae = val("auto_exposure", "exposure_auto")
    et = val("exposure_time_absolute", "exposure_absolute")
    if ae is not None:
        manual = ae["value"] == 1
        parts.append(f"exposure {et['value'] if (manual and et) else 'auto'}")
    gain = val("gain")
    if gain is not None:
        parts.append(f"gain {gain['value']}")
    pl = val("power_line_frequency")
    if pl is not None:
        parts.append(f"power line {pl['label'] or pl['value']}")
    return ", ".join(parts) if parts else "no white-balance or exposure controls listed"


class Camera:
    """One fisheye unit through the capture helper. A reader thread keeps the newest packed JPEG; when the helper
    exits or sends nothing for `stall_s` (a replug, a stalled camera) it is restarted, so the stream comes back by
    itself."""

    def __init__(self, role: str, device: Path, helper: Path, *, width: int = 2560, height: int = 800,
                 fps: int = 25, stall_s: float = 3.0, retry_s: float = 2.0, new_frame: threading.Event | None = None,
                 skip_frames: int = SKIP_FRAMES):
        self.role, self.device, self.helper = role, Path(device), Path(helper)
        self.mode = (width, height, fps)
        self.stall_s, self.retry_s, self.skip_frames = stall_s, retry_s, skip_frames
        self.new_frame = new_frame or threading.Event()
        self.lock = threading.Lock()
        self.latest: tuple[bytes, dict, float] | None = None
        self.serial = 0                   # increments with every kept frame
        self.frames = self.gaps = self.restarts = 0
        self.error = ""
        self.started_at = time.monotonic()
        self.last_frame_at: float | None = None
        self._stamps: deque = deque(maxlen=50)
        self._last_seq: int | None = None
        self._stop = threading.Event()
        self._proc: subprocess.Popen | None = None
        self._thread = threading.Thread(target=self._run, name=f"camera-{role}", daemon=True)

    def start(self) -> "Camera":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._kill()
        self._thread.join(timeout=3)

    def take(self, after: int) -> tuple[int, bytes, dict, float] | None:
        """The newest frame if it is newer than serial `after`."""
        with self.lock:
            if self.latest is None or self.serial <= after:
                return None
            return (self.serial, *self.latest)

    def status(self, now: float | None = None) -> dict:
        now = time.monotonic() if now is None else now
        stamps = list(self._stamps)
        fps = (len(stamps) - 1) / ((stamps[-1] - stamps[0]) / 1e9) if len(stamps) > 1 and stamps[-1] > stamps[0] \
            else None
        since = now - (self.last_frame_at if self.last_frame_at is not None else self.started_at)
        return dict(device=str(self.device), port=port_of(self.device), frames=self.frames,
                    gaps_by_sequence=self.gaps, helper_restarts=self.restarts,
                    fps=round(fps, 2) if fps else None, stalled=since > self.stall_s,
                    seconds_since_frame=round(since, 1), error=self.error)

    def _kill(self) -> None:
        p = self._proc
        if p and p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=2)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._stream()
            except Exception as e:  # noqa: BLE001  (shown on the panel; the helper is restarted)
                self.error = str(e)
            finally:
                self._kill()
            if self._stop.wait(self.retry_s):
                break
            self.restarts += 1

    def _read(self, fd: int, size: int) -> bytes | None:
        buf, last = bytearray(), time.monotonic()
        while len(buf) < size:
            if self._stop.is_set():
                return None
            if select.select([fd], [], [], 0.2)[0]:
                chunk = os.read(fd, size - len(buf))
                if not chunk:
                    err = self._proc.stderr.read().decode(errors="replace").strip() if self._proc else ""
                    raise RuntimeError(f"capture helper exited: {err[-200:] or 'no message'}")
                buf += chunk
                last = time.monotonic()
            elif time.monotonic() - last > self.stall_s:
                raise RuntimeError(f"no frames for {self.stall_s:g} s: the camera opens but sends nothing; "
                                   "unplug and replug it")
        return bytes(buf)

    def _stream(self) -> None:
        if not self.device.exists():
            raise RuntimeError(f"{self.device} is not there (unplugged, or in another port)")
        w, h, fps = self.mode
        self._proc = subprocess.Popen([str(self.helper), str(self.device), str(w), str(h), str(fps)],
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        fd = self._proc.stdout.fileno()
        skip = self.skip_frames
        while not self._stop.is_set():
            header = self._read(fd, 52)
            if header is None:
                return
            info = unpack_umi_header(header)
            payload = self._read(fd, info["size"])
            if payload is None:
                return
            if skip > 0:
                skip -= 1
                continue
            now = time.monotonic()
            seq = info["sequence"]
            if self._last_seq is not None and seq > self._last_seq + 1:
                self.gaps += seq - self._last_seq - 1
            self._last_seq = seq
            with self.lock:
                self.latest = (payload, info, now)
                self.serial += 1
            self.frames += 1
            self.last_frame_at = now
            self._stamps.append(info["source_ns"])
            self.error = ""
            self.new_frame.set()


def tailscale_address() -> str | None:
    tool = shutil.which("tailscale")
    if not tool:
        return None
    try:
        out = subprocess.run([tool, "ip", "-4"], capture_output=True, text=True, timeout=3).stdout.split()
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out[0] if out else None


def ensure_helper(helper: Path) -> None:
    if helper.is_file():
        return
    helper.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["gcc", "-O2", "-Wall", "-o", str(helper), str(HERE / "umi_capture.c")], check=True)


# --------------------------------------------------------------------------- per-view state

class Panel:
    """One view of one camera: running mean for the circle, sharpness in the box, history and peak."""

    def __init__(self, role: str, view: str, roi_half: int, ema_alpha: float = 0.3, fit_every: int = 3):
        self.role, self.view, self.key = role, view, f"{role}/{view}"
        self.roi = [VIEW_W / 2.0, VIEW_H / 2.0]
        self.roi_half = roi_half
        self.ema_alpha, self.fit_every = ema_alpha, fit_every
        self.ema: np.ndarray | None = None
        self.updates = 0
        self.circle: dict | None = None
        self.display: np.ndarray | None = None
        self.zoom: np.ndarray | None = None
        self.sharp_now = self.sharp = self.texture = None
        self._recent: deque = deque(maxlen=5)
        self.peak: float | None = None
        self.sharp_hist: deque = deque()
        self.radius_hist: deque = deque()

    def reset_peak(self) -> None:
        self.peak = None
        self._recent.clear()
        self.sharp_hist.clear()

    def reset_circle(self) -> None:
        self.ema = None
        self.circle = None
        self.radius_hist.clear()

    def roi_rect_full(self, shape: tuple[int, int]) -> tuple[int, int, int, int]:
        """The box in full-resolution pixels (x0, y0, x1, y1), kept inside the image."""
        h, w = shape[:2]
        sx, sy = w / VIEW_W, h / VIEW_H
        half_x, half_y = int(round(self.roi_half * sx)), int(round(self.roi_half * sy))
        cx = int(round(self.roi[0] * sx))
        cy = int(round(self.roi[1] * sy))
        x0 = min(max(cx - half_x, 0), max(w - 2 * half_x, 0))
        y0 = min(max(cy - half_y, 0), max(h - 2 * half_y, 0))
        return x0, y0, min(x0 + 2 * half_x, w), min(y0 + 2 * half_y, h)

    def update(self, full: np.ndarray, t: float) -> None:
        import cv2
        small = cv2.resize(full, (VIEW_W, VIEW_H), interpolation=cv2.INTER_AREA)
        self.display = small
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        self.ema = gray if self.ema is None else self.ema + self.ema_alpha * (gray - self.ema)
        self.updates += 1
        if self.updates % self.fit_every == 0 or self.circle is None:
            seed = self.circle if self.circle and self.circle["rms"] < 2.0 else None
            self.circle = fit_lens_circle(self.ema, seed) or (fit_lens_circle(self.ema) if seed else None)
            if self.circle:
                self.radius_hist.append((t, self.circle["r"]))
        x0, y0, x1, y1 = self.roi_rect_full(full.shape)
        crop = full[y0:y1, x0:x1]
        self.zoom = crop
        s, tex = sharpness(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))
        self.sharp_now, self.texture = s, tex
        self._recent.append(s)
        self.sharp = float(np.median(self._recent))
        if tex >= MIN_TEXTURE_STD:
            self.peak = self.sharp if self.peak is None else max(self.peak, self.sharp)
        self.sharp_hist.append((t, self.sharp))
        for hist in (self.sharp_hist, self.radius_hist):
            while hist and hist[0][0] < t - HISTORY_S:
                hist.popleft()

    def metrics(self) -> dict:
        r = lambda v, n=2: None if v is None else round(float(v), n)  # noqa: E731
        return dict(circle=self.circle, circle_trusted=circle_trusted(self.circle), roi_centre=[round(self.roi[0], 1), round(self.roi[1], 1)],
                    roi_half=self.roi_half, sharpness=r(self.sharp), sharpness_raw=r(self.sharp_now),
                    sharpness_peak=r(self.peak),
                    percent_of_peak=r(100 * self.sharp / self.peak, 1) if self.sharp and self.peak else None,
                    texture_std=r(self.texture, 1), low_texture=bool(self.texture is not None
                                                                     and self.texture < MIN_TEXTURE_STD))


# --------------------------------------------------------------------------- drawing

def _text(img, s, org, scale=0.5, color=WHITE, thick=1):
    import cv2
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _circle(img, c: dict, color, dashed=False):
    import cv2
    if not dashed:
        cv2.circle(img, (int(c["cx"] * 16), int(c["cy"] * 16)), int(c["r"] * 16), color, 1, cv2.LINE_AA, 4)
        return
    for k in range(0, 120, 2):
        a0, a1 = 2 * math.pi * k / 120, 2 * math.pi * (k + 1) / 120
        p0 = (int(c["cx"] + c["r"] * math.cos(a0)), int(c["cy"] + c["r"] * math.sin(a0)))
        p1 = (int(c["cx"] + c["r"] * math.cos(a1)), int(c["cy"] + c["r"] * math.sin(a1)))
        cv2.line(img, p0, p1, color, 1, cv2.LINE_AA)


def circle_trusted(c: dict | None) -> bool:
    """Enough rim points and a small fit error (the recorded views that fit well: 0.2 to 1.5 px, 200+ points)."""
    return bool(c) and c["rms"] <= 2.0 and c["points"] >= 100


def radius_vs_reference(c: dict | None, ref: dict | None) -> float | None:
    return None if not c or not ref else (c["r"] / ref["r"] - 1.0)


def _fmt(v, n=1):
    return "-" if v is None else f"{v:.{n}f}"


def _plot(width, height, series, *, band=None, peak=None, title="", fmt="{:.1f}"):
    """A small line plot of (t, v) over the last HISTORY_S seconds."""
    import cv2
    img = np.full((height, width, 3), 24, np.uint8)
    _text(img, title, (6, 16), 0.45, GREY)
    if not series:
        return img
    t1 = series[-1][0]
    vals = [v for _, v in series]
    lo_vals = vals + ([band[0]] if band else []) + ([peak] if peak is not None else [])
    hi_vals = vals + ([band[1]] if band else []) + ([peak] if peak is not None else [])
    lo, hi = min(lo_vals), max(hi_vals)
    if hi - lo < 1e-6:
        lo, hi = lo - 1, hi + 1
    pad = 0.08 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    top, bottom, left, right = 24, height - 6, 6, width - 70

    def xy(t, v):
        return (int(left + (right - left) * (1 - (t1 - t) / HISTORY_S)), int(bottom - (bottom - top) * (v - lo) / (hi - lo)))
    if band:
        y0, y1 = xy(t1, band[1])[1], xy(t1, band[0])[1]
        cv2.rectangle(img, (left, y0), (right, y1), (40, 70, 40), -1)
    if peak is not None:
        y = xy(t1, peak)[1]
        cv2.line(img, (left, y), (right, y), YELLOW, 1)
        _text(img, "peak " + fmt.format(peak), (right + 4, y + 4), 0.4, YELLOW)
    pts = np.array([xy(t, v) for t, v in series], np.int32)
    cv2.polylines(img, [pts], False, WHITE, 1, cv2.LINE_AA)
    cv2.circle(img, tuple(int(v) for v in pts[-1]), 3, GREEN, -1)
    _text(img, fmt.format(vals[-1]), (right + 4, int(pts[-1][1]) + 4 if peak is None else bottom), 0.45, GREEN)
    return img


# --------------------------------------------------------------------------- the station

class Station:
    """Cameras, panels and the rendered streams. `run()` loops until `stop()`; the HTTP handler reads from it."""

    def __init__(self, cameras: dict, output: Path, *, glove_rotation: int = 180, roi_half: int = 80,
                 max_fps: float = 12.0, quality: int = 80, guessed: list | None = None, read_ctrls=read_controls):
        self.cameras = cameras
        self.output = Path(output)
        self.glove_rotation = glove_rotation
        self.max_fps, self.quality = max_fps, quality
        self.guessed = guessed or []
        self.read_ctrls = read_ctrls
        self.roles = [r for r in ROLES if r in cameras]
        self.panels = {f"{r}/{v}": Panel(r, v, roi_half) for r in self.roles for v in VIEWS}
        self.selected = f"{'glove' if 'glove' in cameras else self.roles[0]}/view0"
        self.lock = threading.RLock()
        self.cond = threading.Condition()
        self.jpegs: dict[str, tuple[int, bytes]] = {}
        self.seen = {r: 0 for r in self.roles}
        self.packed: dict[str, bytes] = {}
        self.controls: dict[str, dict] = {}
        self.snapshots: list[str] = []
        self.started_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self._stop = threading.Event()
        self._t0 = time.monotonic()
        self.new_frame = threading.Event()
        for cam in cameras.values():
            cam.new_frame = self.new_frame

    # ---- control from the page
    def click(self, x: float, y: float) -> dict:
        """A click on the grid image (its own pixels): select that panel and centre the box there."""
        col, row = int(x // VIEW_W), int(y // VIEW_H)
        if not (0 <= col < len(VIEWS) and 0 <= row < len(self.roles)):
            return dict(ok=False)
        key = f"{self.roles[row]}/{VIEWS[col]}"
        with self.lock:
            p = self.panels[key]
            p.roi = [min(max(x - col * VIEW_W, 0.0), VIEW_W - 1.0), min(max(y - row * VIEW_H, 0.0), VIEW_H - 1.0)]
            p.reset_peak()
            self.selected = key
        return dict(ok=True, selected=key, roi=p.roi)

    def reset_peaks(self) -> dict:
        with self.lock:
            for p in self.panels.values():
                p.reset_peak()
        return dict(ok=True)

    def set_rotation(self, deg: int | None = None) -> dict:
        with self.lock:
            self.glove_rotation = (0 if self.glove_rotation == 180 else 180) if deg is None else int(deg) % 360
            if self.glove_rotation not in (0, 180):
                self.glove_rotation = 180
            for p in self.panels.values():
                if p.role == "glove":
                    p.reset_circle()
                    p.reset_peak()
        return dict(ok=True, glove_rotation=self.glove_rotation)

    def stop(self) -> None:
        self._stop.set()
        self.new_frame.set()
        with self.cond:
            self.cond.notify_all()

    @property
    def stopping(self) -> bool:
        return self._stop.is_set()

    # ---- metrics and records
    def metrics(self) -> dict:
        with self.lock:
            panels = {}
            for key, p in self.panels.items():
                m = p.metrics()
                if p.role == "glove":
                    ref = self.panels.get(f"robot/{p.view}")
                    d = radius_vs_reference(p.circle, ref.circle if ref else None)
                    m["radius_vs_robot_percent"] = None if d is None else round(100 * d, 2)
                    m["radius_within_2_percent"] = None if d is None else abs(d) <= RADIUS_TOLERANCE
                    m["both_fits_trusted"] = circle_trusted(p.circle) and bool(ref) and circle_trusted(ref.circle)
                    if p.circle and ref and ref.circle:
                        m["centre_offset_from_robot"] = [round(p.circle["cx"] - ref.circle["cx"], 1),
                                                         round(p.circle["cy"] - ref.circle["cy"], 1)]
                panels[key] = m
            return dict(time_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        started_utc=self.started_utc, glove_rotation=self.glove_rotation, selected=self.selected,
                        view_size=[VIEW_W, VIEW_H], roles_guessed_by_order=self.guessed,
                        cameras={r: dict(**self.cameras[r].status(),
                                         controls=controls_summary(self.controls.get(r, {})))
                                 for r in self.roles},
                        panels=panels)

    def refresh_controls(self) -> None:
        for r in self.roles:
            c = self.read_ctrls(self.cameras[r].device)
            with self.lock:
                self.controls[r] = c

    def snapshot(self) -> dict:
        """Packed frames as received, the two rendered images, metrics and the control lists."""
        self.refresh_controls()
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        with self.lock:
            d = self.output / f"snap_{len(self.snapshots) + 1:02d}_{stamp}"
            d.mkdir(parents=True, exist_ok=True)
            for r, jpeg in self.packed.items():
                (d / f"{r}_packed.jpg").write_bytes(jpeg)
            for name, (_, jpeg) in self.jpegs.items():
                (d / f"{name}.jpg").write_bytes(jpeg)
            metrics = self.metrics()
            metrics["controls"] = {r: {k: v for k, v in c.items() if k != "values"} for r, c in self.controls.items()}
            (d / "metrics.json").write_text(json.dumps(metrics, indent=1))
            self.snapshots.append(d.name)
        return dict(ok=True, saved=str(d))

    def write_session(self) -> Path:
        self.output.mkdir(parents=True, exist_ok=True)
        doc = dict(tool="data_collection/camera_focus.py",
                   code_commit=code_commit(HERE.parent),
                   ended_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                   snapshots=self.snapshots, last=self.metrics(),
                   controls={r: {k: v for k, v in c.items() if k != "values"} for r, c in self.controls.items()},
                   meaning=dict(circle="lens image circle in 640 x 400 view pixels (glove after its display "
                                       "rotation), row-scan fit on a running mean",
                                sharpness="100 var(Laplacian)/var(intensity) in the box, full resolution, median of "
                                          "5; compare cameras only on the same chart, distance and light"))
        path = self.output / "session.json"
        path.write_text(json.dumps(doc, indent=1))
        return path

    # ---- processing
    def step(self) -> bool:
        """Decode the newest unseen frame of each camera, update its panels, render. True if anything changed."""
        import cv2
        changed = False
        t = time.monotonic() - self._t0
        for r in self.roles:
            got = self.cameras[r].take(self.seen[r])
            if got is None:
                continue
            serial, jpeg, info, _ = got
            self.seen[r] = serial
            img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            if img is None or img.shape[1] < 2:
                continue
            half = img.shape[1] // 2
            with self.lock:
                self.packed[r] = jpeg
                for k, v in enumerate(VIEWS):
                    full = img[:, k * half:(k + 1) * half]
                    if r == "glove" and self.glove_rotation == 180:
                        full = cv2.rotate(full, cv2.ROTATE_180)
                    self.panels[f"{r}/{v}"].update(full, t)
            changed = True
        return changed

    def render(self) -> None:
        import cv2
        with self.lock:
            m = self.metrics()
            grid = np.zeros((VIEW_H * len(self.roles), VIEW_W * len(VIEWS), 3), np.uint8)
            for row, r in enumerate(self.roles):
                for col, v in enumerate(VIEWS):
                    grid[row * VIEW_H:(row + 1) * VIEW_H, col * VIEW_W:(col + 1) * VIEW_W] = \
                        self._render_panel(self.panels[f"{r}/{v}"], m)
            detail = self._render_detail(self.panels[self.selected], m)
        enc = [int(cv2.IMWRITE_JPEG_QUALITY), self.quality]
        out = {name: cv2.imencode(".jpg", img, enc)[1].tobytes() for name, img in (("grid", grid), ("detail", detail))}
        with self.cond:
            for name, jpeg in out.items():
                n = self.jpegs.get(name, (0, b""))[0] + 1
                self.jpegs[name] = (n, jpeg)
            self.cond.notify_all()

    def _render_panel(self, p: Panel, m: dict) -> np.ndarray:
        import cv2
        cam = m["cameras"][p.role]
        img = p.display.copy() if p.display is not None else np.full((VIEW_H, VIEW_W, 3), 40, np.uint8)
        pm = m["panels"][p.key]
        ref = self.panels.get(f"robot/{p.view}")
        if p.role == "glove" and ref and ref.circle:
            _circle(img, ref.circle, MAGENTA, dashed=True)
        if p.circle:
            _circle(img, p.circle, GREEN)
            c = (int(p.circle["cx"]), int(p.circle["cy"]))
            cv2.drawMarker(img, c, GREEN, cv2.MARKER_CROSS, 14, 1)
        h = p.roi_half
        x, y = int(p.roi[0]), int(p.roi[1])
        cv2.rectangle(img, (x - h, y - h), (x + h, y + h), YELLOW, 1)
        rot = (" rotated 180" if self.glove_rotation == 180 else " as mounted") if p.role == "glove" else ""
        guess = " (role guessed)" if p.role in self.guessed else ""
        _text(img, f"{p.role} {p.view}{rot}  [{cam['port']}]{guess}", (8, 20), 0.55, WHITE)
        if p.circle:
            line = (f"circle r {p.circle['r']:.1f}  c ({p.circle['cx']:.1f}, {p.circle['cy']:.1f})  "
                    f"fit {p.circle['rms']:.1f} px, {p.circle['points']} pts")
            _text(img, line, (8, 42), 0.45, GREEN if circle_trusted(p.circle) else ORANGE)
            if not circle_trusted(p.circle):
                _text(img, "rim fit uncertain: plain bright background around the rim", (8, VIEW_H - 70), 0.45, ORANGE)
        else:
            _text(img, "circle: no rim found (dark around the rim?)", (8, 42), 0.45, ORANGE)
        d = pm.get("radius_vs_robot_percent")
        if d is not None:
            ok = pm["radius_within_2_percent"]
            _text(img, f"radius {d:+.1f} % vs robot (magenta)  {'within 2 %' if ok else 'outside 2 %'}", (8, 62),
                  0.45, GREEN if ok else ORANGE)
        sharp = f"sharp {_fmt(pm['sharpness'])}  peak {_fmt(pm['sharpness_peak'])}"
        if pm["percent_of_peak"] is not None:
            sharp += f"  ({pm['percent_of_peak']:.0f} %)"
        _text(img, sharp, (8, VIEW_H - 30), 0.5, YELLOW)
        if pm["low_texture"]:
            _text(img, "box sees no detail: click it onto the chart", (8, VIEW_H - 50), 0.45, ORANGE)
        if cam["stalled"]:
            msg = cam["error"] or f"no frames for {cam['seconds_since_frame']:.0f} s"
            cv2.rectangle(img, (0, VIEW_H // 2 - 22), (VIEW_W, VIEW_H // 2 + 10), (0, 0, 0), -1)
            _text(img, ("NO FRAMES: " + msg)[:80], (8, VIEW_H // 2), 0.45, RED)
        else:
            _text(img, f"{_fmt(cam['fps'])} fps  {cam['controls']}"[:90], (8, VIEW_H - 10), 0.4, GREY)
        if p.key == self.selected:
            cv2.rectangle(img, (0, 0), (VIEW_W - 1, VIEW_H - 1), YELLOW, 3)
        return img

    def _render_detail(self, p: Panel, m: dict) -> np.ndarray:
        import cv2
        width, zoom = 480, 480
        pm = m["panels"][p.key]
        header = np.full((34, width, 3), 24, np.uint8)
        rot = (" (rotated 180)" if self.glove_rotation == 180 else "") if p.role == "glove" else ""
        _text(header, f"{p.role} {p.view}{rot}: box at full resolution", (8, 23), 0.55, WHITE)
        if p.zoom is not None and p.zoom.size:
            z = cv2.resize(p.zoom, (zoom, zoom), interpolation=cv2.INTER_NEAREST)
        else:
            z = np.full((zoom, zoom, 3), 40, np.uint8)
        numbers = np.full((84, width, 3), 24, np.uint8)
        pct = pm["percent_of_peak"]
        _text(numbers, f"sharp {_fmt(pm['sharpness'])}", (8, 34), 1.0, YELLOW, 2)
        if pct is not None:
            _text(numbers, f"{pct:.0f} % of peak", (260, 34), 0.8, GREEN if pct >= 97 else WHITE, 2)
        if p.circle:
            line = f"radius {p.circle['r']:.1f} px"
            d = pm.get("radius_vs_robot_percent")
            ref = self.panels.get(f"robot/{p.view}")
            if d is not None:
                line += f"   robot {ref.circle['r']:.1f}   {d:+.1f} %"
            _text(numbers, line, (8, 70), 0.7,
                  GREEN if (d is None or abs(d) <= 100 * RADIUS_TOLERANCE) else ORANGE, 2)
        else:
            _text(numbers, "radius: no circle fit", (8, 70), 0.7, ORANGE, 2)
        s_plot = _plot(width, 120, list(p.sharp_hist), peak=p.peak,
                       title=f"sharpness, last {HISTORY_S:.0f} s (peak since reset)")
        ref = self.panels.get(f"robot/{p.view}")
        band = None
        if p.role == "glove" and ref and ref.circle:
            band = (ref.circle["r"] * (1 - RADIUS_TOLERANCE), ref.circle["r"] * (1 + RADIUS_TOLERANCE))
        r_plot = _plot(width, 100, list(p.radius_hist), band=band,
                       title="circle radius, px" + ("  (green band: robot +-2 %)" if band else ""))
        return np.vstack([header, z, numbers, s_plot, r_plot])

    def wait_jpeg(self, name: str, after: int, timeout: float = 1.0) -> tuple[int, bytes] | None:
        with self.cond:
            self.cond.wait_for(lambda: self.stopping or self.jpegs.get(name, (0, b""))[0] > after, timeout)
            got = self.jpegs.get(name)
            return got if got and got[0] > after else None

    def run(self, controls_every_s: float = 5.0) -> None:
        last_render, last_ctrl = 0.0, -1e9
        while not self.stopping:
            self.new_frame.wait(0.5)
            self.new_frame.clear()
            if self.stopping:
                break
            now = time.monotonic()
            if now - last_ctrl > controls_every_s:
                threading.Thread(target=self.refresh_controls, daemon=True).start()
                last_ctrl = now
            wait = 1.0 / self.max_fps - (now - last_render)
            if wait > 0 and self._stop.wait(wait):
                break
            self.step()
            self.render()           # also when nothing came: stalled cameras show their message
            last_render = time.monotonic()


# --------------------------------------------------------------------------- web page

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Fisheye focus</title>
<style>
:root{color-scheme:dark}
body{margin:0;background:#111;color:#e8e8e8;font:14px/1.4 system-ui,sans-serif}
header{display:flex;gap:8px;align-items:center;flex-wrap:wrap;padding:8px 12px}
button{background:#2a2a2a;color:#e8e8e8;border:1px solid #555;border-radius:4px;padding:6px 10px;font:inherit;cursor:pointer}
button:hover{background:#383838}
#msg{color:#aaa}
main{display:flex;gap:8px;flex-wrap:wrap;align-items:flex-start;padding:0 8px 8px}
#gridbox{flex:1 1 640px;min-width:300px;max-width:1280px}
#detailbox{flex:0 1 480px;min-width:260px}
img{width:100%;display:block}
#grid{cursor:crosshair}
</style></head><body>
<header><strong>Fisheye focus</strong>
<button onclick="post('/reset')">Reset peaks</button>
<button onclick="post('/snapshot')">Snapshot</button>
<button id="rot" onclick="post('/rotation')">Glove rotation</button>
<span id="msg">Click a view to select it and put the sharpness box on the chart.</span></header>
<main><div id="gridbox"><img id="grid" src="/grid.mjpg" alt="all fisheye views"></div>
<div id="detailbox"><img id="detail" src="/detail.mjpg" alt="selected view: box at full resolution and history"></div></main>
<script>
const msg = document.getElementById('msg'), rot = document.getElementById('rot');
function show(r){ if(r.saved) msg.textContent = 'saved ' + r.saved;
  if(r.glove_rotation !== undefined) rot.textContent = 'Glove shown ' + (r.glove_rotation === 180 ? 'rotated 180 deg' : 'as mounted'); }
function post(url){ fetch(url, {method:'POST'}).then(r => r.json()).then(show).catch(e => msg.textContent = 'tool not answering: ' + e); }
document.getElementById('grid').addEventListener('click', e => {
  const im = e.target, b = im.getBoundingClientRect();
  post('/click?x=' + ((e.clientX - b.left) * im.naturalWidth / b.width).toFixed(1)
       + '&y=' + ((e.clientY - b.top) * im.naturalHeight / b.height).toFixed(1)); });
for (const id of ['grid', 'detail']) { const im = document.getElementById(id);
  im.addEventListener('error', () => setTimeout(() => { im.src = '/' + id + '.mjpg?' + Date.now(); }, 2000)); }
fetch('/metrics.json').then(r => r.json()).then(show);
</script></body></html>
"""


def make_handler(station: Station):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):          # quiet: the terminal shows the tool's own lines
            pass

        def _send(self, body: bytes, ctype: str, code: int = 200):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(json.dumps(obj).encode(), "application/json", code)

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/":
                return self._send(PAGE.encode(), "text/html; charset=utf-8")
            if path == "/metrics.json":
                return self._json(station.metrics())
            if path in ("/grid.mjpg", "/detail.mjpg"):
                return self._stream(path[1:-5])
            self._json(dict(error="not found"), 404)

        def do_POST(self):
            u = urlsplit(self.path)
            q = {k: v[-1] for k, v in parse_qs(u.query).items()}
            try:
                if u.path == "/click":
                    return self._json(station.click(float(q["x"]), float(q["y"])))
                if u.path == "/reset":
                    return self._json(station.reset_peaks())
                if u.path == "/snapshot":
                    return self._json(station.snapshot())
                if u.path == "/rotation":
                    return self._json(station.set_rotation(int(q["deg"]) if "deg" in q else None))
            except (KeyError, ValueError) as e:
                return self._json(dict(ok=False, error=str(e)), 400)
            self._json(dict(error="not found"), 404)

        def _stream(self, name: str):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            last = 0
            try:
                while not station.stopping:
                    got = station.wait_jpeg(name, last, timeout=1.0)
                    if got is None:
                        continue
                    last, jpeg = got
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            self.close_connection = True

    return Handler


def serve(station: Station, host: str, port: int) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), make_handler(station))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, name="http", daemon=True).start()
    return server


# --------------------------------------------------------------------------- command line

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--robot-cam", type=Path, help="the robot hand's fisheye (by-path link); default: found by port")
    p.add_argument("--glove-cam", type=Path, help="the glove's fisheye (by-path link); default: found by port")
    p.add_argument("--robot-port", default=DEFAULT_PORTS["robot"], help="by-path fragment of the robot camera's port")
    p.add_argument("--glove-port", default=DEFAULT_PORTS["glove"], help="by-path fragment of the glove camera's port")
    p.add_argument("--swap", action="store_true", help="swap the robot and glove roles of the found cameras")
    p.add_argument("--glove-rotation", type=int, choices=(0, 180), default=180,
                   help="show the glove camera rotated 180 degrees (default; it sits rotated in its mount) or not")
    p.add_argument("--host", default="127.0.0.1", help="address to serve on (default: this machine only)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--box", type=int, default=160, help="sharpness box side in 640 x 400 view pixels")
    p.add_argument("--max-fps", type=float, default=12.0, help="processing and stream rate")
    p.add_argument("--output", type=Path,
                   default=HERE / "recordings" / f"camera_focus_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}")
    p.add_argument("--umi-helper", type=Path, default=HERE / "build" / "umi_capture")
    p.add_argument("--list", action="store_true", help="list the connected fisheyes and their roles, then exit")
    a = p.parse_args(argv)

    found = find_fisheyes()
    if a.robot_cam or a.glove_cam:
        roles = {r: d for r, d in (("robot", a.robot_cam), ("glove", a.glove_cam)) if d}
        guessed = []
    else:
        roles, guessed = assign_roles(found, dict(robot=a.robot_port, glove=a.glove_port), a.swap)
    print("fisheyes connected: " + (", ".join(str(f) for f in found) if found else "none"))
    for r, d in roles.items():
        print(f"  {r}: {d}" + ("  (by order: its port is not the expected one; check the panel, --swap)"
                               if r in guessed else ""))
    if a.list:
        return 0
    if not roles:
        print("no fisheye camera found: plug one in (ls /dev/v4l/by-path), or name it with --robot-cam/--glove-cam")
        return 1
    ensure_helper(a.umi_helper)
    a.output.mkdir(parents=True, exist_ok=True)
    cams = {r: Camera(r, d, a.umi_helper) for r, d in roles.items()}
    station = Station(cams, a.output, glove_rotation=a.glove_rotation, roi_half=a.box // 2, max_fps=a.max_fps,
                      guessed=guessed)
    station.refresh_controls()
    for r, c in station.controls.items():
        if c.get("text"):
            (a.output / f"controls_{r}.txt").write_text(c["text"])
        print(f"  {r} controls: {controls_summary(c)}")
    try:
        server = serve(station, a.host, a.port)
    except OSError as e:
        print(f"cannot serve on {a.host}:{a.port} ({e}); pick another with --port")
        return 1
    for cam in cams.values():
        cam.start()
    host = socket.gethostname()
    address = tailscale_address() or host
    print(f"\nserving on http://{a.host}:{a.port}  (output {a.output})")
    if a.host in ("127.0.0.1", "localhost"):
        print(f"on this machine: http://localhost:{a.port}")
        print(f"from your own computer, open a tunnel, then http://localhost:{a.port} there:")
        print(f"  ssh -N -L {a.port}:localhost:{a.port} {getpass.getuser()}@{address}")
    print("Ctrl-C stops.\n")

    signal.signal(signal.SIGTERM, lambda *_: station.stop())
    runner = threading.Thread(target=station.run, name="station", daemon=True)
    runner.start()
    try:
        while runner.is_alive():
            runner.join(timeout=10)
            if runner.is_alive():
                parts = []
                for r in station.roles:
                    s = station.cameras[r].status()
                    parts.append(f"{r} {'STALLED' if s['stalled'] else _fmt(s['fps']) + ' fps'}")
                print("  " + ", ".join(parts), flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        station.stop()
        for cam in cams.values():
            cam.stop()
        server.shutdown()
        print(f"session written: {station.write_session()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
