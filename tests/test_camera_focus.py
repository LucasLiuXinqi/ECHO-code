"""camera_focus.py on drawn fisheye frames (synthetic images; code checks only, nothing about the real lenses).

A fake capture helper speaks the real helper's protocol (ECHOUVC1 header + packed 2560 x 800 JPEG) and draws two
lens circles per camera with a checker chart inside, ringed as on the real lenses by a dark valley and then the lit
lens barrel. The glove camera's frames are drawn rotated 180 degrees and blurred, so the tool must rotate them back,
find the circles where they were drawn, and rank the glove camera's sharpness below the robot's. The circle
positions are the 2026-10-24 recording's rim fits; any values would do.
"""
from __future__ import annotations

import json
import os
import stat
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data_collection"))

cv2 = pytest.importorskip("cv2")
import camera_focus as cf  # noqa: E402

# 640 x 400 view pixels: the rim fits on the first teleop-view recording (glove after the 180 degree rotation);
# view1 of the glove is made up (its recorded rim is not measurable).
GLOVE_V0 = (327.3, 191.5, 303.2)
ROBOT_V0 = (330.7, 240.5, 289.3)
GLOVE_V1 = (318.0, 205.0, 280.0)
ROBOT_V1 = (313.3, 208.3, 296.0)


def checker(h, w, square=16, lo=110, hi=220):
    yy, xx = np.mgrid[0:h, 0:w]
    return np.where(((yy // square) + (xx // square)) % 2 == 0, hi, lo).astype(np.uint8)


def view_image(circle_full, h=800, w=1280, blur=0.0, valley=None, square=None):
    """A fisheye view: checker inside the circle, a dark valley (intensity 6) just outside it, then the lit lens
    barrel (30); defocus blur over everything, as a lens out of focus blurs its rim too."""
    cx, cy, r = circle_full
    valley = valley if valley is not None else 0.02 * r
    img = cv2.cvtColor(checker(h, w, square=square or max(4, int(round(w / 80)))), cv2.COLOR_GRAY2BGR)
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.hypot(xx - cx, yy - cy)
    img[d > r] = 6
    img[d > r + valley] = 30
    if blur:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    return img


def to_full(c):
    """A circle in 640 x 400 view pixels to 1280 x 800 (an area resize by 2 puts view pixel i at full 2i + 0.5)."""
    return (2 * c[0] + 0.5, 2 * c[1] + 0.5, 2 * c[2])


def rotated_full(c):
    """Where a circle must be drawn so that it lands at `c` after a 180 degree rotation of the 1280 x 800 view."""
    x, y, r = to_full(c)
    return (1279 - x, 799 - y, r)


FAKE_HELPER = r'''#!{python}
import json, struct, sys, time
import cv2, numpy as np
sys.path.insert(0, {tests!r})
from test_camera_focus import view_image
cfg = json.load(open(sys.argv[1]))
if cfg.get("silent"):
    time.sleep(3600)
views = [view_image(c, blur=cfg.get("blur", 0.0)) for c in cfg["circles"]]
packed = np.hstack(views)
jpeg = cv2.imencode(".jpg", packed, [int(cv2.IMWRITE_JPEG_QUALITY), 90])[1].tobytes()
seq, t0 = 0, time.monotonic_ns()
out = sys.stdout.buffer
while True:
    now = time.monotonic_ns()
    hdr = b"ECHOUVC1" + struct.pack("<QQIIIIIII", t0 + seq * 40_000_000, now, seq, 0x2000, 2560, 800, len(jpeg), 1, 25)
    try:
        out.write(hdr + jpeg); out.flush()
    except BrokenPipeError:
        break
    seq += 1
    time.sleep(0.04)
'''


@pytest.fixture
def helper(tmp_path):
    path = tmp_path / "fake_umi_capture"
    path.write_text(FAKE_HELPER.replace("{python}", sys.executable).replace("{tests!r}", repr(str(ROOT / "tests"))))
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def device(tmp_path, name, **cfg):
    p = tmp_path / name
    p.write_text(json.dumps(cfg))
    return p


# --------------------------------------------------------------------------- measurements

def test_rowscan_fit_recovers_a_clipped_circle_with_dark_objects_inside_the_rim():
    gray = cv2.cvtColor(view_image(GLOVE_V0, h=400, w=640), cv2.COLOR_BGR2GRAY)
    # Dark objects just inside the rim on the left: those rows' first bright pixel sits far inward.
    for y0 in (40, 150, 260):
        cv2.circle(gray, (int(GLOVE_V0[0] - GLOVE_V0[2] + 18), y0), 14, 8, -1)
    fit = cf.fit_circle_rowscan(gray)
    assert fit is not None
    assert abs(fit["cx"] - GLOVE_V0[0]) < 0.6 and abs(fit["cy"] - GLOVE_V0[1]) < 0.6
    assert abs(fit["r"] - GLOVE_V0[2]) < 0.6
    assert fit["points"] < fit["points_found"]          # the rows hitting the objects were dropped


def test_rim_fit_finds_the_optical_rim_past_dark_scene_at_the_edge():
    """Robot view0 on 2026-10-24: a red object and grey shelving just inside the rim stopped the threshold fit
    about 9 px short of the rim (r 280.6 against 289.4)."""
    gray = cv2.cvtColor(view_image(ROBOT_V0, h=400, w=640), cv2.COLOR_BGR2GRAY)
    cx, cy, r = ROBOT_V0
    yy, xx = np.mgrid[0:400, 0:640]
    d = np.hypot(xx - cx, yy - cy)
    gray[(d <= r) & (d > r - 25) & (xx < cx) & (yy > 60)] = 45          # dark scene along the left rim
    rim = cf.fit_lens_circle(gray)
    assert abs(rim["cx"] - cx) < 0.6 and abs(rim["cy"] - cy) < 0.6 and abs(rim["r"] - r) < 0.6
    assert cf.circle_trusted(rim)
    assert cf.fit_circle_rowscan(gray)["r"] < r - 3          # what the threshold fit alone would have reported


def test_rim_fit_holds_its_radius_when_the_lens_is_out_of_focus():
    sharp = cf.fit_lens_circle(cv2.cvtColor(view_image(GLOVE_V0, h=400, w=640), cv2.COLOR_BGR2GRAY))
    for sigma in (1.5, 3.0):
        blurred = cv2.cvtColor(view_image(GLOVE_V0, h=400, w=640, blur=sigma), cv2.COLOR_BGR2GRAY)
        fit = cf.fit_lens_circle(blurred)
        assert abs(fit["r"] - sharp["r"]) < 1.0 and abs(fit["cx"] - sharp["cx"]) < 0.5, sigma


def test_rim_fit_seeded_from_a_previous_fit_and_none_on_a_dark_image():
    gray = cv2.cvtColor(view_image(ROBOT_V1, h=400, w=640), cv2.COLOR_BGR2GRAY)
    seed = dict(cx=ROBOT_V1[0] + 6, cy=ROBOT_V1[1] - 5, r=ROBOT_V1[2] - 12)
    fit = cf.fit_lens_circle(gray, seed)
    assert abs(fit["r"] - ROBOT_V1[2]) < 0.6 and abs(fit["cx"] - ROBOT_V1[0]) < 0.6
    assert cf.fit_lens_circle(np.full((400, 640), 5, np.uint8)) is None


def test_rowscan_fit_gives_none_without_a_circle():
    assert cf.fit_circle_rowscan(np.zeros((400, 640), np.uint8)) is None
    assert cf.fit_circle_rowscan(np.full((400, 640), 200, np.uint8)) is None   # bright to every edge: no rim


def test_sharpness_falls_with_blur_and_ignores_gain():
    chart = checker(320, 320, square=12).astype(np.float32)
    values = [cf.sharpness(cv2.GaussianBlur(chart, (0, 0), s) if s else chart)[0] for s in (0, 1, 2, 4)]
    assert all(a > b for a, b in zip(values, values[1:]))
    darker = cf.sharpness(chart * 0.5 + 10)[0]
    assert abs(darker / values[0] - 1) < 0.02
    assert cf.sharpness(np.full((100, 100), 90, np.float32))[1] < cf.MIN_TEXTURE_STD


# --------------------------------------------------------------------------- cameras

def test_find_fisheyes_and_roles_by_port(tmp_path):
    sysfs, dev, by_path = tmp_path / "sys", tmp_path / "dev", tmp_path / "by-path"
    for d in (sysfs, dev, by_path):
        d.mkdir()
    cams = [("video2", "1bcf", "2d4f", "0", "pci-0000:0b:00.3-usb-0:4:1.0"),
            ("video3", "1bcf", "2d4f", "1", "pci-0000:0b:00.3-usb-0:4:1.0"),       # metadata node
            ("video4", "046d", "08e5", "0", "pci-0000:11:00.3-usb-0:2.2:1.0"),     # a webcam
            ("video6", "1bcf", "2d4f", "0", "pci-0000:11:00.3-usb-0:3:1.0")]
    for node, vid, pid, index, path in cams:
        usb = tmp_path / "usb" / node / "dev"
        (usb / "intf").mkdir(parents=True)
        (usb / "idVendor").write_text(vid + "\n")
        (usb / "idProduct").write_text(pid + "\n")
        (sysfs / node).mkdir()
        (sysfs / node / "index").write_text(index + "\n")
        os.symlink(usb / "intf", sysfs / node / "device")
        (dev / node).write_text("")
        os.symlink(dev / node, by_path / f"{path}-video-index{index}")
    found = cf.find_fisheyes(sysfs, by_path)
    assert [f.name for f in found] == ["pci-0000:0b:00.3-usb-0:4:1.0-video-index0",
                                       "pci-0000:11:00.3-usb-0:3:1.0-video-index0"]
    roles, guessed = cf.assign_roles(found)
    assert roles["robot"].name.startswith("pci-0000:11:00.3-usb-0:3") and roles["glove"].name.startswith(
        "pci-0000:0b:00.3-usb-0:4") and guessed == []
    assert cf.port_of(roles["robot"]) == "usb-0:3"
    swapped, _ = cf.assign_roles(found, swap=True)
    assert swapped == dict(robot=roles["glove"], glove=roles["robot"])
    by_order, guessed = cf.assign_roles(found, dict(robot="-usb-0:9:", glove="-usb-0:8:"))
    assert set(by_order) == {"robot", "glove"} and guessed == ["robot", "glove"]
    assert cf.port_of(Path("platform-3610000.usb-usb-0:3.2:1.0-video-index0")) == "usb-0:3.2"


def test_controls_summary_reads_the_v4l2_names():
    values = dict(white_balance_automatic=dict(value=1, label=None), white_balance_temperature=dict(value=4600, label=None),
                  auto_exposure=dict(value=3, label="Aperture Priority Mode"), exposure_time_absolute=dict(value=166, label=None),
                  gain=dict(value=64, label=None), power_line_frequency=dict(value=3, label="Auto"))
    s = cf.controls_summary(dict(available=True, values=values))
    assert s == "WB auto, exposure auto, gain 64, power line Auto"
    values["white_balance_automatic"]["value"] = 0
    values["auto_exposure"]["value"] = 1
    assert cf.controls_summary(dict(available=True, values=values)).startswith("WB 4600 K, exposure 166")


# --------------------------------------------------------------------------- end to end

def get(url, timeout=5):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def post(url):
    with urllib.request.urlopen(urllib.request.Request(url, method="POST"), timeout=10) as r:
        return json.loads(r.read())


def wait_for(fn, timeout=20.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        v = fn()
        if v:
            return v
        time.sleep(0.2)
    raise AssertionError("condition not reached")


def one_mjpeg_frame(url):
    with urllib.request.urlopen(url, timeout=10) as r:
        assert "multipart/x-mixed-replace" in r.headers["Content-Type"]
        head = b""
        while b"\r\n\r\n" not in head:
            head += r.read(1)
        length = int([l for l in head.split(b"\r\n") if l.lower().startswith(b"content-length")][0].split(b":")[1])
        return r.read(length)


@pytest.fixture
def station(tmp_path, helper):
    robot = device(tmp_path, "robot_cam", circles=[to_full(ROBOT_V0), to_full(ROBOT_V1)])
    glove = device(tmp_path, "glove_cam", circles=[rotated_full(GLOVE_V0), rotated_full(GLOVE_V1)], blur=2.5)
    cams = {"robot": cf.Camera("robot", robot, helper), "glove": cf.Camera("glove", glove, helper)}
    st = cf.Station(cams, tmp_path / "out", max_fps=15, read_ctrls=lambda d: dict(available=False, note="test"))
    server = cf.serve(st, "127.0.0.1", 0)
    for c in cams.values():
        c.start()
    runner = threading.Thread(target=st.run, daemon=True)
    runner.start()
    yield st, f"http://127.0.0.1:{server.server_address[1]}"
    st.stop()
    for c in cams.values():
        c.stop()
    server.shutdown()


def test_stream_measures_both_cameras_rotates_the_glove_and_serves_the_page(station, tmp_path):
    st, base = station
    assert b"Fisheye focus" in get(base + "/")

    def fitted():
        m = json.loads(get(base + "/metrics.json"))
        p = m["panels"]
        ok = all(p[k]["circle"] for k in p) and all(p[k]["sharpness"] for k in p) and p["glove/view0"].get(
            "radius_vs_robot_percent") is not None
        return m if ok else None
    m = wait_for(fitted)
    for key, want in (("glove/view0", GLOVE_V0), ("robot/view0", ROBOT_V0), ("glove/view1", GLOVE_V1),
                      ("robot/view1", ROBOT_V1)):
        c = m["panels"][key]["circle"]
        assert abs(c["cx"] - want[0]) < 1.0 and abs(c["cy"] - want[1]) < 1.0 and abs(c["r"] - want[2]) < 1.0, key
    g = m["panels"]["glove/view0"]
    assert abs(g["radius_vs_robot_percent"] - 100 * (GLOVE_V0[2] / ROBOT_V0[2] - 1)) < 0.5
    assert g["radius_within_2_percent"] is False
    assert abs(g["centre_offset_from_robot"][1] - (GLOVE_V0[1] - ROBOT_V0[1])) < 1.5
    # Same chart, the glove's blurred: lower sharpness.
    assert g["sharpness"] < 0.7 * m["panels"]["robot/view0"]["sharpness"]
    assert m["cameras"]["robot"]["fps"] and abs(m["cameras"]["robot"]["fps"] - 25) < 0.5
    assert not m["cameras"]["glove"]["stalled"]

    for name, shape in (("grid", (800, 1280)), ("detail", None)):
        img = cv2.imdecode(np.frombuffer(one_mjpeg_frame(f"{base}/{name}.mjpg"), np.uint8), cv2.IMREAD_COLOR)
        assert img is not None and (shape is None or img.shape[:2] == shape)

    # Click on the glove's view0 (second row of the grid): selected, box moved, its peak restarted.
    r = post(f"{base}/click?x=300&y={400 + 150}")
    assert r["selected"] == "glove/view0" and r["roi"] == [300.0, 150.0]

    snap = post(base + "/snapshot")
    d = Path(snap["saved"])
    assert {p.name for p in d.iterdir()} >= {"robot_packed.jpg", "glove_packed.jpg", "grid.jpg", "detail.jpg",
                                             "metrics.json"}

    # Shown as mounted: the glove circle is found where it was drawn.
    assert post(base + "/rotation?deg=0")["glove_rotation"] == 0
    drawn = rotated_full(GLOVE_V0)
    want = ((drawn[0] - 0.5) / 2, (drawn[1] - 0.5) / 2)

    def unrotated():
        c = json.loads(get(base + "/metrics.json"))["panels"]["glove/view0"]["circle"]
        return c if c and abs(c["cx"] - want[0]) < 1.0 and abs(c["cy"] - want[1]) < 1.0 else None
    wait_for(unrotated)

    session = json.loads(st.write_session().read_text())
    assert session["snapshots"] == [d.name] and session["last"]["glove_rotation"] == 0


def test_a_camera_that_sends_nothing_is_reported_and_retried(tmp_path, helper):
    cam = cf.Camera("glove", device(tmp_path, "silent_cam", silent=True), helper, stall_s=1.0, retry_s=0.3).start()
    try:
        wait_for(lambda: cam.status()["stalled"] and "sends nothing" in cam.status()["error"], timeout=10)
        wait_for(lambda: cam.restarts >= 1, timeout=10)
    finally:
        cam.stop()
    gone = cf.Camera("robot", tmp_path / "unplugged", helper, retry_s=0.3).start()
    try:
        wait_for(lambda: "is not there" in gone.status()["error"], timeout=5)
    finally:
        gone.stop()
