"""camera_check.py on drawn frames through a fake capture helper (synthetic; code checks only).

The fake helper answers each requested mode as the real fisheye does (2560 x 800 both modules side by side,
1280 x 792 view0 only, 1280 x 800 view1 only). A "faulty" camera mimics the glove camera's view0 module of
2026-10-26: in any mode that needs view0 it sends two frames and then nothing.
"""
from __future__ import annotations

import json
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
sys.path.insert(0, str(ROOT / "tests"))

cv2 = pytest.importorskip("cv2")
import camera_check as cc  # noqa: E402
from test_camera_focus import ROBOT_V0, ROBOT_V1, to_full  # noqa: E402

FAKE = r'''#!{python}
import json, struct, sys, time
sys.path.insert(0, {tests!r})
import numpy as np, cv2
from test_camera_focus import view_image
cfg = json.load(open(sys.argv[1]))
w, h = int(sys.argv[2]), int(sys.argv[3])
c0, c1 = cfg["circles"]
if (w, h) == (2560, 800):
    img = np.hstack([view_image(c0), view_image(c1)]); needs_view0 = True
elif (w, h) == (1280, 792):
    img = view_image(c0, h=792); needs_view0 = True
elif (w, h) == (1280, 800):
    img = view_image(c1); needs_view0 = False
else:
    sys.stderr.write("driver changed requested MJPEG mode; refusing capture\n"); sys.exit(1)
jpeg = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])[1].tobytes()
limit = 2 if (cfg.get("faulty_view0") and needs_view0) else None
seq, t0, out = 0, time.monotonic_ns(), sys.stdout.buffer
while True:
    if limit is not None and seq >= limit:
        time.sleep(3600)
    hdr = b"ECHOUVC1" + struct.pack("<QQIIIIIII", t0 + seq * 40000000, time.monotonic_ns(), seq, 0x2000, w, h, len(jpeg), 1, 25)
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
    path.write_text(FAKE.replace("{python}", sys.executable).replace("{tests!r}", repr(str(ROOT / "tests"))))
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


@pytest.fixture
def devices(tmp_path):
    good = tmp_path / "pci-0000:0b:00.3-usb-0:4:1.0-video-index0"
    bad = tmp_path / "pci-0000:0b:00.1-usb-0:5:1.0-video-index0"
    circles = [to_full(ROBOT_V0), to_full(ROBOT_V1)]
    good.write_text(json.dumps(dict(circles=circles)))
    bad.write_text(json.dumps(dict(circles=circles, faulty_view0=True)))
    return [good, bad]


def test_text_test_names_the_failing_module_path(helper, devices):
    lines = []
    report = cc.run_test(finder=lambda: devices, helper=helper, seconds=1.5, say=lines.append)
    good, bad = report["usb-0:4"], report["usb-0:5"]
    assert all(good["modes"][m]["frames"] >= 25 for m in cc.MODES) and good["verdict"].startswith("OK")
    assert bad["modes"]["view1"]["frames"] >= 25
    assert bad["modes"]["view0"]["frames"] == 2 and bad["modes"]["both"]["frames"] == 2
    assert bad["verdict"] == "view0 module path fails (a few frames, then stops); the recording mode needs both"
    assert "settings not readable" in good["settings"]            # a plain file answers no V4L2 ioctl
    assert any("view0 only" in line and "2 frames" in line for line in lines)


def get(url):
    with urllib.request.urlopen(url, timeout=5) as r:
        return r.read()


def post(url):
    with urllib.request.urlopen(urllib.request.Request(url, method="POST"), timeout=15) as r:
        return json.loads(r.read())


def wait_for(fn, timeout=15.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        v = fn()
        if v:
            return v
        time.sleep(0.2)
    raise AssertionError("condition not reached")


def test_live_page_counts_frames_marks_stalls_switches_modes_and_refreshes(helper, devices):
    found = list(devices)
    checker = cc.Checker(helper, "both", finder=lambda: list(found), controls=lambda d: dict(white_balance_automatic=0,
                                                                                           white_balance_temperature=2800))
    checker.refresh()
    server = cc.serve(checker, "127.0.0.1", 0)
    base = f"http://127.0.0.1:{server.server_address[1]}"
    threading.Thread(target=checker.run, daemon=True).start()
    try:
        assert b"Fisheye check" in get(base + "/")

        def cams():
            return {c["port"]: c for c in json.loads(get(base + "/status.json"))["cameras"]}
        s = wait_for(lambda: (lambda c: c if c["usb-0:4"]["frames"] > 30 and c["usb-0:5"]["stalled"] else None)(cams()))
        assert not s["usb-0:4"]["stalled"] and s["usb-0:4"]["fps_2s"] and s["usb-0:4"]["fps_2s"] > 15
        assert s["usb-0:5"]["frames"] <= 2 * (1 + s["usb-0:5"]["restarts"]) and not s["usb-0:5"]["never_sent"]
        assert s["usb-0:4"]["settings"] == "WB manual 2800 K"
        circles = wait_for(lambda: cams()["usb-0:4"]["circles"] if all(cams()["usb-0:4"]["circles"] or [None]) else None)
        assert len(circles) == 2 and abs(circles[0]["r"] - ROBOT_V0[2]) < 1.5

        with urllib.request.urlopen(base + "/cam/" + urllib.request.quote("usb-0:4") + ".mjpg", timeout=10) as r:
            head = b""
            while b"\r\n\r\n" not in head:
                head += r.read(1)
            n = int([l for l in head.split(b"\r\n") if l.lower().startswith(b"content-length")][0].split(b":")[1])
            img = cv2.imdecode(np.frombuffer(r.read(n), np.uint8), cv2.IMREAD_COLOR)
        assert img.shape[:2] == (400, 1280)                           # both modules side by side

        # The faulty camera streams in view1-only mode.
        assert post(base + "/mode?port=usb-0%3A5&mode=view1")["ok"]
        wait_for(lambda: (lambda c: c["mode"] == "view1" and c["frames"] > 20 and not c["stalled"])(cams()["usb-0:5"]))
        assert post(base + "/mode?port=usb-0%3A5&mode=bogus")["ok"] is False

        assert post(base + "/reset")["ok"] and cams()["usb-0:4"]["frames"] < 15

        # Refresh after one camera is unplugged: it leaves the page, the other keeps its mode.
        found.pop()
        assert post(base + "/refresh")["cameras"] == ["usb-0:4"]
        assert list(cams()) == ["usb-0:4"] and cams()["usb-0:4"]["mode"] == "both"
    finally:
        checker.stop()
        server.shutdown()


# --------------------------------------------------------------------------- white balance

FAKE_WB = r'''#!{python}
import json, os, struct, sys, time
sys.path.insert(0, {tests!r})
import numpy as np, cv2
from test_camera_focus import view_image
dev = sys.argv[1]
cfg = json.load(open(dev)); ctrl = dev + ".ctrl.json"
w, h = int(sys.argv[2]), int(sys.argv[3])
c0, c1 = cfg["circles"]
base = np.hstack([view_image(c0), view_image(c1)]).astype(np.float32)
base[340:460, 580:700] = 128.0                     # a grey card at view0's centre (display (320, 200))
cache = {}
def frame(key):
    if key not in cache:
        t, auto = key
        t = cfg["neutral_k"] if auto else t
        img = base.copy()
        img[..., 2] *= (t / cfg["neutral_k"]) ** 0.8 * cfg["tint"]
        img[..., 0] *= (cfg["neutral_k"] / t) ** 0.8 * cfg["tint"]
        cache[key] = cv2.imencode(".jpg", np.clip(img, 0, 255).astype(np.uint8), [int(cv2.IMWRITE_JPEG_QUALITY), 90])[1].tobytes()
    return cache[key]
seq, t0, out = 0, time.monotonic_ns(), sys.stdout.buffer
while True:
    try:
        c = json.load(open(ctrl))
    except (OSError, ValueError):
        c = {}
    jpeg = frame((c.get("white_balance_temperature", 2800), c.get("white_balance_automatic", 0)))
    hdr = b"ECHOUVC1" + struct.pack("<QQIIIIIII", t0 + seq * 40000000, time.monotonic_ns(), seq, 0x2000, w, h, len(jpeg), 1, 25)
    try:
        out.write(hdr + jpeg); out.flush()
    except BrokenPipeError:
        break
    seq += 1
    time.sleep(0.04)
'''


def test_card_stats_flags_saturation_darkness_and_texture():
    img = np.full((400, 640, 3), 120, np.uint8)
    img[..., 2] = 132
    k = cc.card_stats(img, (320, 200, 25))
    assert abs(k["r_g"] - 1.1) < 1e-3 and k["b_g"] == 1.0 and not (k["saturated"] or k["dark"])
    assert abs(k["error_percent"] - 100 * np.sqrt(0.01 / 2)) < 0.01
    assert cc.card_stats(np.full((400, 640, 3), 255, np.uint8), (320, 200, 25))["saturated"]
    assert cc.card_stats(np.full((400, 640, 3), 10, np.uint8), (320, 200, 25))["dark"]
    assert cc.card_stats(img, (-100, -100, 25)) is None


def test_neutral_search_sets_the_temperature_where_the_card_is_grey_and_saves(tmp_path):
    helper = tmp_path / "fake_wb"
    helper.write_text(FAKE_WB.replace("{python}", sys.executable).replace("{tests!r}", repr(str(ROOT / "tests"))))
    helper.chmod(helper.stat().st_mode | stat.S_IXUSR)
    dev = tmp_path / "platform-3610000.usb-usb-0:3.1:1.0-video-index0"
    dev.write_text(json.dumps(dict(circles=[to_full(ROBOT_V0), to_full(ROBOT_V1)], neutral_k=4730, tint=0.97)))
    ctrl = Path(str(dev) + ".ctrl.json")
    ctrl.write_text(json.dumps(dict(white_balance_automatic=0, white_balance_temperature=2800, power_line_frequency=1)))

    def read(d):
        return json.loads(Path(str(d) + ".ctrl.json").read_text())

    def write(d, name, value):
        c = read(d)
        c[name] = value
        Path(str(d) + ".ctrl.json").write_text(json.dumps(c))

    checker = cc.Checker(helper, "both", finder=lambda: [dev], controls=read, set_control=write, settle_s=0.15,
                         render_fps=25, save_dir=tmp_path / "out")
    checker.refresh()
    server = cc.serve(checker, "127.0.0.1", 0)
    base = f"http://127.0.0.1:{server.server_address[1]}"
    threading.Thread(target=checker.run, daemon=True).start()
    port = urllib.request.quote("usb-0:3.1")
    try:
        def cam():
            return json.loads(get(base + "/status.json"))["cameras"][0]
        assert post(f"{base}/find?port={port}")["ok"] is False           # no card box yet
        assert post(f"{base}/box?port={port}&x=320&y=200")["box"] == [320.0, 200.0]
        card = wait_for(lambda: cam()["card"])
        assert card["b_g"] > 1.2 > 0.8 > card["r_g"] and card["texture"] < 3   # 2800 K: the card reads blue

        assert post(f"{base}/find?port={port}")["started"]
        res = wait_for(lambda: (lambda c: c["wb_result"] if not c["wb_busy"] and c["wb_result"] else None)(cam()), 60)
        # The fake's JPEG colour encoding biases the card ratios by about 1 %, which moves the measured optimum by a
        # 50 K step; the search must pick the minimum of what it measured, within two steps of the true 4730 K.
        assert abs(res["temperature"] - 4730) <= 100 and not res["at_range_end"], res["sweep"]
        costs = {d["temperature"]: cc.neutral_cost(d["r_g"], d["b_g"]) for d in res["sweep"]}
        assert min(costs, key=costs.get) == res["temperature"]
        assert abs(res["r_g"] - 0.97) < 0.025 and abs(res["b_g"] - 0.97) < 0.025     # the tint stays
        assert read(dev)["white_balance_temperature"] == res["temperature"] and read(dev)["white_balance_automatic"] == 0
        assert "done:" in cam()["wb_job"]

        assert post(f"{base}/wb?port={port}&temp=3000")["ok"] and read(dev)["white_balance_temperature"] == 3000
        assert post(f"{base}/wb?port={port}&temp=9000")["ok"] and read(dev)["white_balance_temperature"] == 6500
        assert post(f"{base}/wb?port={port}&auto=1")["ok"] and read(dev)["white_balance_automatic"] == 1
        assert post(f"{base}/powerline?port={port}&value=2")["ok"] and read(dev)["power_line_frequency"] == 2
        assert post(f"{base}/role?port={port}&role=glove")["ok"]

        import yaml
        saved = post(base + "/save")
        doc = yaml.safe_load(Path(saved["saved"]).read_text())
        assert Path(saved["copy"]).is_file()
        entry = doc["cameras"][0]
        assert entry["role"] == "glove" and entry["controls"]["power_line_frequency"] == 2
        assert entry["neutral_search"]["temperature"] == res["temperature"]
        assert len(entry["software_gains_bgr"]) == 3 and entry["card"]["box_display_px"] == [320.0, 200.0]
    finally:
        checker.stop()
        server.shutdown()
