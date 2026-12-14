#!/usr/bin/env python3
"""Fisheye camera check: every connected learning fisheye live in a browser, with frame counters and a Refresh
button; or a one-shot text test of each lens path.

Each fisheye unit is a camera board with two camera modules (view0 and view1). Its video modes read view0 only,
view1 only, or both side by side (the recording mode, 2560 x 800), so testing the three modes tells which module
path delivers. Found on 2026-10-26: the glove camera's view0 module sends a few frames and then stops, on either
board, which stalls the recording mode.

    python data_collection/camera_check.py            # live page on localhost:8766; Ctrl-C stops
    python data_collection/camera_check.py --test     # text table: each camera, each mode, frames in 3 s

The page, per camera:
- the live image in the chosen mode (Both, view0, view1; buttons per camera), with each lens circle drawn;
- frames received, frames per second over the last 2 s, seconds since the last frame, helper restarts. A camera
  that stops sending is marked STALLED and restarted every second, so frames that come back while you wiggle a
  cable or reseat a module show up as the counter moving;
- the board's stored white-balance and exposure settings, which tell the boards apart (the robot board has been on
  manual 2800 K), and the lens circle radii, which tell the modules apart.
Refresh re-scans the USB cameras (after a replug or a port change) and restarts every stream; Reset counters zeroes
the counts. Nothing else may hold the cameras (no recording, no focus stream).

White balance: click a box onto a grey card or white paper in a camera's image; the
card's R/G and B/G show live. "Find neutral" sweeps that camera's white-balance temperature (manual, 2800 to
6500 K) and sets the one where the card reads most neutral; the buttons also set the temperature, auto white balance
and the power-line frequency by hand. These writes change the camera: the board keeps them across replugs (the robot
board kept 2800 K all day on 2026-10-26). "Save settings" writes every camera's controls, card readings and the
software gains that would make the card exactly neutral to calibration/output/fisheye_controls.yaml (and a dated
copy).
"""
from __future__ import annotations

import argparse
import fcntl
import getpass
import json
import os
import select
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import camera_focus as cf  # noqa: E402
from capture_sources import unpack_umi_header  # noqa: E402

#: The model's MJPEG modes that read one module or both (mapped on the robot camera, 2026-10-26), all at 25 fps.
MODES = {"both": (2560, 800), "view0": (1280, 792), "view1": (1280, 800)}
MODE_LABELS = {"both": "both (recording mode)", "view0": "view0 only", "view1": "view1 only"}
FPS = 25
STALL_S = 1.5
RENDER_FPS = 8.0

# V4L2 controls read by ioctl (no v4l2-ctl needed): VIDIOC_G_CTRL and the control ids.
VIDIOC_G_CTRL = 0xC008561B
CONTROL_IDS = dict(white_balance_automatic=0x0098090C, white_balance_temperature=0x0098091A,
                   auto_exposure=0x009A0901, exposure_time_absolute=0x009A0902, gain=0x00980913,
                   power_line_frequency=0x00980918)


def read_controls_ioctl(device: Path) -> dict:
    """The camera's white-balance, exposure, gain and power-line controls, read without streaming."""
    values = {}
    try:
        fd = os.open(str(device), os.O_RDWR | os.O_NONBLOCK)
    except OSError as e:
        return dict(error=str(e))
    try:
        for name, cid in CONTROL_IDS.items():
            buf = bytearray(struct.pack("<Ii", cid, 0))
            try:
                fcntl.ioctl(fd, VIDIOC_G_CTRL, buf)
                values[name] = struct.unpack("<Ii", buf)[1]
            except OSError:
                pass
    finally:
        os.close(fd)
    return values


def controls_text(c: dict) -> str:
    if not c or "error" in c:
        return "settings not readable" + (f" ({c['error']})" if c and "error" in c else "")
    parts = []
    if "white_balance_automatic" in c:
        parts.append("WB auto" if c["white_balance_automatic"] else
                     f"WB manual {c.get('white_balance_temperature', '?')} K")
    if "auto_exposure" in c:
        parts.append(f"exposure manual {c.get('exposure_time_absolute', '?')}" if c["auto_exposure"] == 1
                     else "exposure auto")
    if "gain" in c:
        parts.append(f"gain {c['gain']}")
    if "power_line_frequency" in c:
        parts.append("power line " + {0: "off", 1: "50 Hz", 2: "60 Hz"}.get(c["power_line_frequency"], "?"))
    return ", ".join(parts) or "no settings listed"


VIDIOC_S_CTRL = 0xC008561C
TEMPERATURE_RANGE = (2800, 6500)
CARD_HALF = 25                                    # card box half-size in display pixels (640 x 400 per view)


def set_control_ioctl(device: Path, name: str, value: int) -> None:
    """Write one control (raises OSError if the camera refuses it)."""
    fd = os.open(str(device), os.O_RDWR | os.O_NONBLOCK)
    try:
        fcntl.ioctl(fd, VIDIOC_S_CTRL, bytearray(struct.pack("<Ii", CONTROL_IDS[name], int(value))))
    finally:
        os.close(fd)


def card_stats(img: np.ndarray, box: tuple[float, float, int]) -> dict | None:
    """Mean colour of the card box (BGR display image): R/G, B/G, the neutral error in per cent, and warnings."""
    x, y, half = box
    h, w = img.shape[:2]
    x0, x1 = int(max(0, x - half)), int(min(w, x + half))
    y0, y1 = int(max(0, y - half)), int(min(h, y + half))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    crop = img[y0:y1, x0:x1].reshape(-1, 3).astype(np.float64)
    b, g, r = (float(v) for v in crop.mean(axis=0))
    g = max(g, 1e-6)
    r_g, b_g = r / g, b / g
    return dict(bgr=[round(b, 1), round(g, 1), round(r, 1)], r_g=round(r_g, 4), b_g=round(b_g, 4),
                error_percent=round(100 * float(np.sqrt(((r_g - 1) ** 2 + (b_g - 1) ** 2) / 2)), 2),
                saturated=bool((crop.max(axis=1) >= 250).mean() > 0.02), dark=bool(g < 30),
                texture=round(float(crop.std(axis=0).mean()), 1))


def neutral_cost(r_g: float, b_g: float) -> float:
    return float(np.log(r_g) ** 2 + np.log(b_g) ** 2)


# --------------------------------------------------------------------------- one-shot test

def probe(device: Path, helper: Path, mode: str, seconds: float = 3.0) -> dict:
    """Frames delivered in `seconds` through the capture helper in one mode, counting from the first."""
    w, h = MODES[mode]
    p = subprocess.Popen([str(helper), str(device), str(w), str(h), str(FPS)], stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE)
    fd, frames, first, stamps = p.stdout.fileno(), 0, None, []
    t0 = time.monotonic()
    buf = bytearray()
    need = 52
    header = None
    try:
        while time.monotonic() - t0 < seconds:
            if not select.select([fd], [], [], 0.2)[0]:
                if p.poll() is not None:
                    break
                continue
            chunk = os.read(fd, 1 << 20)
            if not chunk:
                break
            buf += chunk
            while len(buf) >= need:
                if header is None:
                    header = unpack_umi_header(bytes(buf[:52]))
                    del buf[:52]
                    need = header["size"]
                else:
                    del buf[:need]
                    frames += 1
                    stamps.append(header["source_ns"])
                    first = first if first is not None else time.monotonic() - t0
                    header, need = None, 52
    finally:
        if p.poll() is None:
            p.terminate()
        try:
            p.wait(timeout=2)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
    err = p.stderr.read().decode(errors="replace").strip()
    r = dict(mode=mode, frames=frames, seconds=seconds, error=err[-160:])
    if first is not None:
        r["first_frame_s"] = round(first, 2)
    if len(stamps) > 1 and stamps[-1] > stamps[0]:
        r["fps"] = round((len(stamps) - 1) / ((stamps[-1] - stamps[0]) / 1e9), 1)
    return r


def verdict(results: dict) -> str:
    ok = {m: results[m]["frames"] >= 0.5 * FPS * results[m]["seconds"] for m in results}
    some = {m: results[m]["frames"] > 0 for m in results}
    if all(ok.values()):
        return "OK: both modules stream"
    bad = [m for m in ("view0", "view1") if m in ok and not ok[m]]
    if bad:
        how = " (a few frames, then stops)" if any(some[m] for m in bad) else " (no frames)"
        return f"{' and '.join(bad)} module path fails{how}; the recording mode needs both"
    return "single modules stream, but the recording mode does not"


def run_test(finder=cf.find_fisheyes, helper: Path = HERE / "build" / "umi_capture", seconds: float = 3.0,
             say=print) -> dict:
    devices = finder()
    if not devices:
        say("no fisheye camera found (ls /dev/v4l/by-path)")
        return {}
    report = {}
    for dev in devices:
        port = cf.port_of(dev)
        controls = read_controls_ioctl(dev)
        results = {m: probe(dev, helper, m, seconds) for m in ("view1", "view0", "both")}
        report[port] = dict(device=str(dev), settings=controls_text(controls), controls=controls, modes=results,
                            verdict=verdict(results))
        say(f"{port}  {dev}")
        say(f"  board settings: {controls_text(controls)}")
        for m, r in results.items():
            extra = f", {r['fps']} fps" if "fps" in r else ""
            extra += f", first after {r['first_frame_s']} s" if "first_frame_s" in r else ""
            extra += f", helper: {r['error']}" if r["error"] and not r["frames"] else ""
            say(f"  {MODE_LABELS[m]:22} {r['frames']:4d} frames in {seconds:g} s{extra}")
        say(f"  -> {report[port]['verdict']}\n")
    return report


# --------------------------------------------------------------------------- live page

class Cam:
    """One fisheye: its capture (cf.Camera, restarted on a stall), counters and the last rendered image."""

    def __init__(self, device: Path, helper: Path, mode: str):
        self.device, self.helper, self.port = Path(device), helper, cf.port_of(device)
        self.mode = mode
        self.camera: cf.Camera | None = None
        self.seen = 0
        self.samples: deque = deque()             # (time, frames) for the frame rate over the last 2 s
        self.frames_offset = 0
        self.controls: dict = {}
        self.circles: list = []
        self.circle_seed: list = []
        self.display: np.ndarray | None = None
        self.clean: np.ndarray | None = None       # the display image before overlays, for the card measurement
        self.renders = 0
        self.generation = 0
        self.role = ""
        self.box: list | None = None               # card box centre in display pixels
        self.card: dict | None = None
        self.card_t = 0.0
        self.wb_job = ""
        self.wb_result: dict | None = None
        self.wb_busy = False

    def start(self) -> None:
        w, h = MODES[self.mode]
        self.camera = cf.Camera(self.port, self.device, self.helper, width=w, height=h, fps=FPS, stall_s=STALL_S,
                                retry_s=1.0, skip_frames=0).start()
        self.seen = 0
        self.samples.clear()
        self.frames_offset = 0
        self.circles, self.circle_seed, self.display, self.clean, self.card = [], [], None, None, None
        self.generation += 1

    def stop(self) -> None:
        if self.camera:
            self.camera.stop()

    def sample(self, now: float) -> None:
        """Called by the render loop: the frame count over time, for the rate over the last 2 s."""
        self.samples.append((now, self.frames()))
        while self.samples and self.samples[0][0] < now - 2.0:
            self.samples.popleft()

    def frames(self) -> int:
        return (self.camera.frames if self.camera else 0) - self.frames_offset

    def status(self, now: float) -> dict:
        s = self.camera.status(now) if self.camera else {}
        fps = None
        if len(self.samples) > 1 and self.samples[-1][0] > self.samples[0][0]:
            fps = (self.samples[-1][1] - self.samples[0][1]) / (self.samples[-1][0] - self.samples[0][0])
        never = self.camera is None or self.camera.last_frame_at is None
        return dict(port=self.port, device=str(self.device), mode=self.mode, frames=self.frames(),
                    fps_2s=None if fps is None else round(fps, 1), stalled=bool(s.get("stalled", True)),
                    never_sent=never, seconds_since_frame=s.get("seconds_since_frame"),
                    restarts=s.get("helper_restarts", 0), error=s.get("error", ""),
                    settings=controls_text(self.controls), controls=self.controls,
                    circles=[None if c is None else dict(cx=c["cx"], cy=c["cy"], r=c["r"], rms=c["rms"])
                             for c in self.circles],
                    generation=self.generation, role=self.role, box=self.box, card=self.card,
                    wb_job=self.wb_job, wb_result=self.wb_result, wb_busy=self.wb_busy)


class Checker:
    def __init__(self, helper: Path, mode: str = "both", finder=cf.find_fisheyes, controls=read_controls_ioctl,
                 set_control=set_control_ioctl, settle_s: float = 0.8, render_fps: float = RENDER_FPS,
                 save_dir: Path = HERE.parent / "calibration" / "output"):
        self.helper, self.default_mode, self.finder, self.read_controls = helper, mode, finder, controls
        self.write_control, self.settle_s, self.render_fps, self.save_dir = set_control, settle_s, render_fps, save_dir
        self.cams: dict[str, Cam] = {}
        self.lock = threading.RLock()
        self.cond = threading.Condition()
        self.jpegs: dict[str, tuple[int, bytes]] = {}
        self._stop = threading.Event()
        self.scanned_at = ""

    @property
    def stopping(self) -> bool:
        return self._stop.is_set()

    def refresh(self) -> dict:
        """Re-scan the USB cameras and restart every stream (each keeps its mode if it was there before)."""
        with self.lock:
            modes = {p: c.mode for p, c in self.cams.items()}
            for c in self.cams.values():
                c.stop()
            self.cams = {}
            for dev in self.finder():
                cam = Cam(dev, self.helper, modes.get(cf.port_of(dev), self.default_mode))
                cam.controls = self.read_controls(dev)
                cam.start()
                self.cams[cam.port] = cam
            self.scanned_at = time.strftime("%H:%M:%S")
            with self.cond:
                self.jpegs = {k: v for k, v in self.jpegs.items() if k in self.cams}
        return dict(ok=True, cameras=list(self.cams))

    def set_mode(self, port: str, mode: str) -> dict:
        if mode not in MODES:
            return dict(ok=False, error=f"mode must be one of {list(MODES)}")
        with self.lock:
            cam = self.cams.get(port)
            if not cam:
                return dict(ok=False, error=f"no camera at {port}")
            cam.stop()
            cam.mode = mode
            cam.start()
        return dict(ok=True, port=port, mode=mode)

    # ---- white balance
    def _cam(self, port: str) -> Cam:
        cam = self.cams.get(port)
        if not cam:
            raise KeyError(f"no camera at {port}")
        return cam

    def _write(self, cam: Cam, name: str, value: int) -> None:
        self.write_control(cam.device, name, int(value))
        cam.controls = self.read_controls(cam.device)

    def set_box(self, port: str, x: float, y: float) -> dict:
        with self.lock:
            cam = self._cam(port)
            cam.box = [round(float(x), 1), round(float(y), 1)]
            cam.card = None
        return dict(ok=True, port=port, box=cam.box)

    def set_wb(self, port: str, auto: bool | None = None, temperature: int | None = None) -> dict:
        with self.lock:
            cam = self._cam(port)
            if cam.wb_busy:
                return dict(ok=False, error="a neutral search is running on this camera")
            try:
                if auto:
                    self._write(cam, "white_balance_automatic", 1)
                elif temperature is not None:
                    t = int(min(max(int(temperature), TEMPERATURE_RANGE[0]), TEMPERATURE_RANGE[1]))
                    self._write(cam, "white_balance_automatic", 0)
                    self._write(cam, "white_balance_temperature", t)
                else:
                    self._write(cam, "white_balance_automatic", 0)
            except OSError as e:
                return dict(ok=False, error=f"camera refused the setting: {e}")
            return dict(ok=True, port=port, settings=controls_text(cam.controls))

    def set_powerline(self, port: str, value: int) -> dict:
        with self.lock:
            cam = self._cam(port)
            try:
                self._write(cam, "power_line_frequency", int(value))
            except OSError as e:
                return dict(ok=False, error=f"camera refused the setting: {e}")
            return dict(ok=True, port=port, settings=controls_text(cam.controls))

    def set_role(self, port: str, role: str) -> dict:
        with self.lock:
            self._cam(port).role = role if role in ("glove", "robot") else ""
        return dict(ok=True)

    def find_neutral(self, port: str) -> dict:
        with self.lock:
            cam = self._cam(port)
            if cam.wb_busy:
                return dict(ok=False, error="already searching")
            if not cam.box:
                return dict(ok=False, error="click the card first: the search measures the box on it")
            card = cam.card
            if card and (card["saturated"] or card["dark"]):
                return dict(ok=False, error="the card box is " + ("saturated" if card["saturated"] else "too dark"))
            cam.wb_busy, cam.wb_job, cam.wb_result = True, "starting", None
        threading.Thread(target=self._find_neutral, args=(cam,), name=f"wb-{port}", daemon=True).start()
        return dict(ok=True, started=True)

    def _measure(self, cam: Cam, after: float, n: int = 3, tol: float = 0.006,
                 timeout: float = 5.0) -> tuple[float, float] | None:
        """The card's R/G and B/G once settled: readings after `after` until the last `n` agree within `tol` (the
        camera may ease into a new white balance over several frames)."""
        got, last_t, end = [], after, time.monotonic() + timeout
        while time.monotonic() < end and not self.stopping:
            if cam.card and cam.card_t > last_t:
                got.append((cam.card["r_g"], cam.card["b_g"]))
                last_t = cam.card_t
                tail = np.array(got[-n:])
                if len(got) >= n and np.ptp(tail[:, 0]) <= tol and np.ptp(tail[:, 1]) <= tol:
                    return float(tail[:, 0].mean()), float(tail[:, 1].mean())
            time.sleep(0.02)
        if len(got) < n:
            return None
        tail = np.array(got[-n:])                  # never settled within the timeout: the latest readings
        return float(tail[:, 0].mean()), float(tail[:, 1].mean())

    def _find_neutral(self, cam: Cam) -> None:
        sweep = {}
        try:
            self.write_control(cam.device, "white_balance_automatic", 0)

            def at(t: int) -> None:
                if t in sweep or self.stopping:
                    return
                self.write_control(cam.device, "white_balance_temperature", t)
                start = time.monotonic()
                time.sleep(self.settle_s)
                m = self._measure(cam, start + self.settle_s)
                if m is None:
                    raise RuntimeError(f"no card reading at {t} K (camera stalled?)")
                sweep[t] = m
                cam.wb_job = f"searching: {t} K gives R/G {m[0]:.3f}, B/G {m[1]:.3f}"

            lo, hi = TEMPERATURE_RANGE
            for t in list(range(lo, hi + 1, 400)) + [hi]:
                at(t)
            best = min(sweep, key=lambda t: neutral_cost(*sweep[t]))
            for t in range(max(lo, best - 300), min(hi, best + 300) + 1, 50):
                at(t)
            best = min(sweep, key=lambda t: neutral_cost(*sweep[t]))
            self.write_control(cam.device, "white_balance_temperature", best)
            r_g, b_g = sweep[best]
            err = 100 * float(np.sqrt(((r_g - 1) ** 2 + (b_g - 1) ** 2) / 2))
            edge = best in (lo, hi)
            cam.wb_result = dict(temperature=best, r_g=round(r_g, 4), b_g=round(b_g, 4), error_percent=round(err, 2),
                                 at_range_end=edge,
                                 sweep=[dict(temperature=t, r_g=round(v[0], 4), b_g=round(v[1], 4))
                                        for t, v in sorted(sweep.items())])
            cam.wb_job = (f"done: {best} K, card R/G {r_g:.3f}, B/G {b_g:.3f} (off neutral {err:.1f} %)"
                          + ("; at the end of the range" if edge else ""))
        except Exception as e:  # noqa: BLE001  (shown on the page)
            cam.wb_job = f"search stopped: {e}"
        finally:
            cam.controls = self.read_controls(cam.device)
            cam.wb_busy = False

    def save(self) -> dict:
        """Every camera's controls, card reading, neutral search and software gains, to the calibration output."""
        import yaml
        with self.lock:
            cams = []
            for c in self.cams.values():
                entry = dict(port=c.port, role=c.role or None, device=str(c.device), mode=c.mode,
                             settings=controls_text(c.controls), controls=dict(c.controls),
                             lens_circles_640x400=[None if k is None else {n: float(k[n]) for n in ("cx", "cy", "r", "rms")}
                                                   for k in c.circles])
                if c.card:
                    entry["card"] = dict(box_display_px=c.box, box_half_px=CARD_HALF, **c.card)
                    entry["software_gains_bgr"] = [round(1 / c.card["b_g"], 4), 1.0, round(1 / c.card["r_g"], 4)]
                if c.wb_result:
                    entry["neutral_search"] = c.wb_result
                cams.append(entry)
            doc = dict(saved_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), host=socket.gethostname(),
                       tool="data_collection/camera_check.py",
                       note=("Controls are stored on each camera board (they survive replugs); this file records "
                             "them. software_gains_bgr multiply B, G, R to make the card exactly neutral."),
                       cameras=cams)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        text = yaml.safe_dump(doc, sort_keys=False, default_flow_style=None, width=118)
        latest = self.save_dir / "fisheye_controls.yaml"
        dated = self.save_dir / f"fisheye_controls_{stamp}.yaml"
        latest.write_text(text)
        dated.write_text(text)
        return dict(ok=True, saved=str(latest), copy=str(dated))

    def reset_counters(self) -> dict:
        with self.lock:
            for c in self.cams.values():
                c.frames_offset = c.camera.frames if c.camera else 0
                c.samples.clear()
                if c.camera:
                    c.camera.restarts = 0
                    c.camera.gaps = 0
        return dict(ok=True)

    def status(self) -> dict:
        now = time.monotonic()
        with self.lock:
            return dict(time=time.strftime("%H:%M:%S"), scanned_at=self.scanned_at, host=socket.gethostname(),
                        cameras=[c.status(now) for c in self.cams.values()])

    def stop(self) -> None:
        self._stop.set()
        with self.lock:
            for c in self.cams.values():
                c.stop()
        with self.cond:
            self.cond.notify_all()

    def wait_jpeg(self, port: str, after: int, timeout: float = 1.0):
        with self.cond:
            self.cond.wait_for(lambda: self.stopping or self.jpegs.get(port, (0, b""))[0] > after, timeout)
            got = self.jpegs.get(port)
            return got if got and got[0] > after else None

    def _render(self, cam: Cam, now: float) -> bytes | None:
        import cv2
        got = cam.camera.take(cam.seen) if cam.camera else None
        if got is not None:
            cam.seen, jpeg = got[0], got[1]
            img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                views = [img[:, :img.shape[1] // 2], img[:, img.shape[1] // 2:]] if cam.mode == "both" else [img]
                smalls = [cv2.resize(v, (cf.VIEW_W, cf.VIEW_H), interpolation=cv2.INTER_AREA) for v in views]
                if cam.renders % 6 == 0 or len(cam.circles) != len(smalls):
                    seeds = cam.circle_seed if len(cam.circle_seed) == len(smalls) else [None] * len(smalls)
                    cam.circles = [cf.fit_lens_circle(cv2.cvtColor(s, cv2.COLOR_BGR2GRAY), seed)
                                   for s, seed in zip(smalls, seeds)]
                    cam.circle_seed = [c if c and c["rms"] < 2 else None for c in cam.circles]
                cam.renders += 1
                cam.clean = np.hstack(smalls)
                if cam.box:
                    cam.card = card_stats(cam.clean, (cam.box[0], cam.box[1], CARD_HALF))
                    cam.card_t = time.monotonic()
                for s, c in zip(smalls, cam.circles):
                    if c:
                        cv2.circle(s, (int(c["cx"] * 16), int(c["cy"] * 16)), int(c["r"] * 16), cf.GREEN, 1,
                                   cv2.LINE_AA, 4)
                cam.display = np.hstack(smalls)
        st = cam.camera.status(now) if cam.camera else dict(stalled=True, seconds_since_frame=0)
        if cam.display is None:
            w = cf.VIEW_W * (2 if cam.mode == "both" else 1)
            frame = np.full((cf.VIEW_H, w, 3), 35, np.uint8)
            cf._text(frame, f"{cam.port}: no frame yet in {MODE_LABELS[cam.mode]}", (12, cf.VIEW_H // 2), 0.7,
                     cf.ORANGE, 2)
        else:
            frame = cam.display.copy()
            if st.get("stalled"):
                frame = (frame * 0.4).astype(np.uint8)
                cf._text(frame, f"STALLED: no frame for {st.get('seconds_since_frame', 0):.0f} s",
                         (12, cf.VIEW_H // 2), 0.9, cf.RED, 2)
        if cam.box:
            x, y = int(cam.box[0]), int(cam.box[1])
            cv2.rectangle(frame, (x - CARD_HALF, y - CARD_HALF), (x + CARD_HALF, y + CARD_HALF), cf.YELLOW, 2)
        cf._text(frame, f"{cam.port}  {MODE_LABELS[cam.mode]}  {time.strftime('%H:%M:%S')}", (10, 22), 0.6, cf.WHITE)
        return cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])[1].tobytes()

    def run(self) -> None:
        last_ctrl = 0.0
        while not self.stopping:
            t = time.monotonic()
            with self.lock:
                cams = list(self.cams.values())
                if t - last_ctrl > 5:
                    for c in cams:
                        if not c.wb_busy:
                            c.controls = self.read_controls(c.device)
                    last_ctrl = t
                for c in cams:
                    c.sample(t)
                out = {c.port: self._render(c, t) for c in cams}
            with self.cond:
                for port, jpeg in out.items():
                    if jpeg:
                        self.jpegs[port] = (self.jpegs.get(port, (0, b""))[0] + 1, jpeg)
                self.cond.notify_all()
            self._stop.wait(max(0.0, 1.0 / self.render_fps - (time.monotonic() - t)))


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Fisheye check</title>
<style>
:root{color-scheme:dark}
body{margin:0;background:#111;color:#e8e8e8;font:15px/1.4 system-ui,sans-serif}
header{display:flex;gap:8px;align-items:center;flex-wrap:wrap;padding:10px 12px;position:sticky;top:0;background:#111;z-index:1}
button,select,input{background:#2a2a2a;color:#e8e8e8;border:1px solid #555;border-radius:4px;padding:5px 10px;font:inherit}
button{cursor:pointer} button:hover{background:#383838} button.on{background:#2d4a2d;border-color:#5a5}
input.temp{width:5.5em}
#msg{color:#aaa} #cmp{color:#ddd}
.card{margin:0 12px 16px;padding:10px;border:1px solid #333;border-radius:6px;max-width:1300px}
.card h2{margin:0 0 6px;font-size:17px;display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.card img{width:100%;display:block;background:#222;cursor:crosshair}
.stats{font-size:20px;margin:8px 0 4px;font-weight:600}
.ok{color:#6c6} .bad{color:#f66} .warn{color:#fb4}
.meta{color:#bbb;font-size:14px}
.cardline{font-size:17px;margin-top:4px}
.row{margin-top:6px;display:flex;gap:6px;flex-wrap:wrap;align-items:center}
.row b{font-weight:600;color:#ccc;min-width:7.5em}
</style></head><body>
<header><strong>Fisheye check</strong>
<button onclick="act('/refresh','re-scanned and restarted')">Refresh (re-scan + restart)</button>
<button onclick="act('/reset','counters reset')">Reset counters</button>
<button onclick="act('/save','saved')">Save settings</button>
<span id="msg">Click a grey card or white paper in an image to measure its colour.</span>
<span id="cmp"></span></header>
<div id="cams"></div>
<script>
const box = document.getElementById('cams'), msg = document.getElementById('msg'), cmp = document.getElementById('cmp');
let shown = '';
const MODES = [['both','Both (recording)'],['view0','view0 only'],['view1','view1 only']];
function act(url, text){ msg.textContent = text + '...';
  return fetch(url, {method:'POST'}).then(r => r.json()).then(r => {
    msg.textContent = r.ok ? text + (r.saved ? ': ' + r.saved : '') + ' (' + new Date().toLocaleTimeString() + ')' : (r.error || 'failed');
    poll(); return r; }).catch(e => msg.textContent = 'tool not answering: ' + e); }
function el(html){ const t = document.createElement('template'); t.innerHTML = html.trim(); return t.content.firstChild; }
function build(cams){
  box.innerHTML = '';
  if(!cams.length){ box.innerHTML = '<div class="card">No fisheye camera found. Plug one in, then Refresh.</div>'; return; }
  for(const c of cams){
    const id = encodeURIComponent(c.port), q = 'port=' + id;
    const d = el('<div class="card" id="c_' + id + '"></div>');
    d.innerHTML = '<h2>' + c.port + ' <select class="role"><option value="">role?</option><option value="glove">glove</option><option value="robot">robot</option></select>'
      + ' <span class="meta">' + c.device + '</span></h2>'
      + '<img src="/cam/' + id + '.mjpg?g=' + c.generation + '" alt="live view of ' + c.port + '">'
      + '<div class="stats"></div><div class="cardline"></div><div class="meta job"></div>'
      + '<div class="meta set"></div><div class="meta circ"></div>'
      + '<div class="row modes"><b>Mode</b></div>'
      + '<div class="row wb"><b>White balance</b><button class="auto">Auto</button><button class="m200">-200 K</button>'
      + '<input class="temp" type="number" min="2800" max="6500" step="50"><button class="setk">Set K</button>'
      + '<button class="p200">+200 K</button><button class="find">Find neutral on card</button></div>'
      + '<div class="row pl"><b>Power line</b><button data-v="2">60 Hz</button><button data-v="1">50 Hz</button><button data-v="0">Off</button></div>';
    const m = d.querySelector('.modes');
    for(const [k, label] of MODES){ const b = el('<button></button>'); b.textContent = label; b.dataset.mode = k;
      b.onclick = () => act('/mode?' + q + '&mode=' + k, c.port + ': ' + label); m.appendChild(b); }
    const temp = d.querySelector('.temp');
    temp.value = (c.controls && c.controls.white_balance_temperature) || 4600;
    const setT = t => { temp.value = Math.max(2800, Math.min(6500, t)); act('/wb?' + q + '&temp=' + temp.value, c.port + ': white balance ' + temp.value + ' K'); };
    d.querySelector('.auto').onclick = () => act('/wb?' + q + '&auto=1', c.port + ': auto white balance');
    d.querySelector('.setk').onclick = () => setT(+temp.value);
    d.querySelector('.m200').onclick = () => setT(+temp.value - 200);
    d.querySelector('.p200').onclick = () => setT(+temp.value + 200);
    d.querySelector('.find').onclick = () => act('/find?' + q, c.port + ': neutral search started (about 30 s; keep the card still)');
    for(const b of d.querySelectorAll('.pl button')) b.onclick = () => act('/powerline?' + q + '&value=' + b.dataset.v, c.port + ': power line ' + b.textContent);
    const role = d.querySelector('.role'); role.value = c.role || '';
    role.onchange = () => act('/role?' + q + '&role=' + role.value, c.port + ': role ' + (role.value || 'cleared'));
    const img = d.querySelector('img');
    img.addEventListener('click', e => { const r = img.getBoundingClientRect();
      act('/box?' + q + '&x=' + ((e.clientX - r.left) * img.naturalWidth / r.width).toFixed(1)
          + '&y=' + ((e.clientY - r.top) * img.naturalHeight / r.height).toFixed(1), c.port + ': card box set'); });
    img.addEventListener('error', () => setTimeout(() => { img.src = '/cam/' + id + '.mjpg?r=' + Date.now(); }, 1500));
    box.appendChild(d);
  }
}
function fmt(c){
  if(c.never_sent) return ['bad', 'NO FRAMES yet in this mode (' + (c.seconds_since_frame ?? 0).toFixed(0) + ' s, restarts ' + c.restarts + ')'];
  if(c.stalled) return ['bad', 'STALLED ' + (c.seconds_since_frame ?? 0).toFixed(0) + ' s - ' + c.frames + ' frames so far, restarts ' + c.restarts];
  return [c.fps_2s >= 20 ? 'ok' : 'warn', (c.fps_2s ?? 0).toFixed(1) + ' fps - ' + c.frames + ' frames, restarts ' + c.restarts];
}
function cardText(c){
  if(!c.box) return ['meta', 'card: click a grey card or white paper in the image'];
  const k = c.card; if(!k) return ['meta', 'card: waiting for a frame'];
  let t = 'card: R/G ' + k.r_g.toFixed(3) + '  B/G ' + k.b_g.toFixed(3) + '  (off neutral ' + k.error_percent.toFixed(1) + ' %, G ' + k.bgr[1].toFixed(0) + ')';
  const warn = [k.saturated ? 'saturated: dim the light or use grey' : '', k.dark ? 'too dark' : '', k.texture > 12 ? 'box not on a plain card' : ''].filter(Boolean);
  if(warn.length) return ['warn', t + '  - ' + warn.join(', ')];
  return [k.error_percent <= 3 ? 'ok' : 'warn', t];
}
function poll(){
  fetch('/status.json').then(r => r.json()).then(s => {
    const key = s.cameras.map(c => c.port + ':' + c.generation).join(',');
    if(key !== shown){ build(s.cameras); shown = key; }
    const cards = [];
    for(const c of s.cameras){
      const d = document.getElementById('c_' + encodeURIComponent(c.port)); if(!d) continue;
      const [cls, text] = fmt(c), st = d.querySelector('.stats'); st.className = 'stats ' + cls; st.textContent = text;
      const [ccls, ctext] = cardText(c), cl = d.querySelector('.cardline'); cl.className = 'cardline ' + ccls; cl.textContent = ctext;
      d.querySelector('.job').textContent = c.wb_job ? 'white balance: ' + c.wb_job : '';
      d.querySelector('.set').textContent = 'board settings: ' + c.settings + (c.error ? ' | last error: ' + c.error : '');
      d.querySelector('.circ').textContent = 'lens circles (640x400): ' + (c.circles.length ? c.circles.map((k, i) =>
        (c.mode === 'both' ? ['view0','view1'][i] : c.mode) + (k ? ' r ' + k.r.toFixed(1) + ' at (' + k.cx.toFixed(0) + ', ' + k.cy.toFixed(0) + ')' : ' not found')).join(', ') : '-');
      for(const b of d.querySelectorAll('.modes button')) b.classList.toggle('on', b.dataset.mode === c.mode);
      const ctl = c.controls || {};
      d.querySelector('.auto').classList.toggle('on', ctl.white_balance_automatic === 1);
      for(const b of d.querySelectorAll('.pl button')) b.classList.toggle('on', +b.dataset.v === ctl.power_line_frequency);
      for(const b of d.querySelectorAll('.wb button')) b.disabled = c.wb_busy;
      if(c.card && c.box) cards.push([c.role || c.port, c.card]);
    }
    cmp.textContent = cards.length >= 2 ? 'card between cameras: ' + cards.map(([n, k]) => n + ' R/G ' + k.r_g.toFixed(3) + ' B/G ' + k.b_g.toFixed(3)).join('  vs  ')
      + '  (difference R/G ' + Math.abs(cards[0][1].r_g - cards[1][1].r_g).toFixed(3) + ', B/G ' + Math.abs(cards[0][1].b_g - cards[1][1].b_g).toFixed(3) + ')' : '';
  }).catch(() => msg.textContent = 'tool not answering');
}
poll(); setInterval(poll, 1000);
</script></body></html>
"""


def make_handler(checker: Checker):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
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
            if path == "/status.json":
                return self._json(checker.status())
            if path.startswith("/cam/") and path.endswith(".mjpg"):
                return self._stream(unquote(path[len("/cam/"):-len(".mjpg")]))
            self._json(dict(error="not found"), 404)

        def do_POST(self):
            u = urlsplit(self.path)
            q = dict(p.split("=", 1) for p in u.query.split("&") if "=" in p)
            if u.path == "/refresh":
                return self._json(checker.refresh())
            if u.path == "/reset":
                return self._json(checker.reset_counters())
            if u.path == "/mode":
                return self._json(checker.set_mode(unquote(q.get("port", "")), q.get("mode", "")))
            port = unquote(q.get("port", ""))
            try:
                if u.path == "/box":
                    return self._json(checker.set_box(port, float(q["x"]), float(q["y"])))
                if u.path == "/wb":
                    return self._json(checker.set_wb(port, auto=q.get("auto") == "1",
                                                     temperature=int(q["temp"]) if "temp" in q else None))
                if u.path == "/powerline":
                    return self._json(checker.set_powerline(port, int(q["value"])))
                if u.path == "/role":
                    return self._json(checker.set_role(port, q.get("role", "")))
                if u.path == "/find":
                    return self._json(checker.find_neutral(port))
                if u.path == "/save":
                    return self._json(checker.save())
            except (KeyError, ValueError) as e:
                return self._json(dict(ok=False, error=str(e)), 400)
            self._json(dict(error="not found"), 404)

        def _stream(self, port: str):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            last = 0
            try:
                while not checker.stopping:
                    got = checker.wait_jpeg(port, last)
                    if got is None:
                        if port not in checker.cams:
                            break
                        continue
                    last, jpeg = got
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            self.close_connection = True

    return Handler


def serve(checker: Checker, host: str, port: int) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), make_handler(checker))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, name="http", daemon=True).start()
    return server


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--test", action="store_true", help="text test of every fisheye's modes, then exit (no page)")
    p.add_argument("--seconds", type=float, default=3.0, help="--test: seconds per mode")
    p.add_argument("--mode", choices=list(MODES), default="both", help="live: starting mode for every camera")
    p.add_argument("--host", default="127.0.0.1", help="address to serve on (default: this machine only)")
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--umi-helper", type=Path, default=HERE / "build" / "umi_capture")
    a = p.parse_args(argv)
    cf.ensure_helper(a.umi_helper)
    if a.test:
        run_test(helper=a.umi_helper, seconds=a.seconds)
        return 0
    checker = Checker(a.umi_helper, a.mode)
    checker.refresh()
    try:
        server = serve(checker, a.host, a.port)
    except OSError as e:
        print(f"cannot serve on {a.host}:{a.port} ({e}); pick another with --port")
        checker.stop()
        return 1
    host = socket.gethostname()
    print(f"cameras: {', '.join(checker.cams) or 'none (plug one in, then Refresh on the page)'}")
    print(f"open http://localhost:{a.port} on this machine")
    print(f"from your computer: VS Code connected to {host} forwards {a.port} (Ports panel), or "
          f"ssh -N -L {a.port}:localhost:{a.port} {getpass.getuser()}@{cf.tailscale_address() or host}")
    print("Ctrl-C stops.")
    signal.signal(signal.SIGTERM, lambda *_: checker.stop())
    runner = threading.Thread(target=checker.run, name="render", daemon=True)
    runner.start()
    try:
        while runner.is_alive():
            runner.join(timeout=5)
            if runner.is_alive():
                parts = []
                for c in checker.status()["cameras"]:
                    state = "STALLED" if c["stalled"] else f"{c['fps_2s'] or 0:.0f} fps"
                    parts.append(f"{c['port']} [{c['mode']}] {state}, {c['frames']} frames")
                print("  " + ("; ".join(parts) or "no cameras"), flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        checker.stop()
        server.shutdown()
        print("stopped; cameras released")
    return 0


if __name__ == "__main__":
    sys.exit(main())
