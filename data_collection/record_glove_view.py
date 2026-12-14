#!/usr/bin/env python3
"""Guided glove-view recording.

Preflight: board on adb, glove calibration, encoder daemon serving the five glove buses, every
magnet healthy and counting as calibrated, fisheye device and capture helper; then one preview
frame of both views for you to check. The recording follows the protocol: Enter starts the next
step and stamps it on this host's clock (CLOCK_MONOTONIC, `t_host_ns`) in steps.jsonl; the Enter after the last
step stops the recording cleanly. Ctrl-C also stops it cleanly. Then process it with

    python data_collection/glove_view.py extract EPISODE EPISODE_processed

Outputs: EPISODE/ (the recorder's raw MCAP, episode.json, events.jsonl) and EPISODE.launch/
(preview images, steps.jsonl, the glove calibration used, session.json, recorder.log).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import select
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

DEFAULT_DEVICE = Path("/dev/v4l/by-id/usb-USB_Camera_USB_Camera_01.00.00-video-index0")
DEFAULT_MAPPING = HERE.parent / "calibration" / "output" / "glove_encoder_endpoints.yaml"

#: (step, label, instruction, kind, holdout). Kinds: sync (the camera-to-encoder offset), baseline, sweep (one
#: finger), grasp (fingers together), combo (fingers together, held out). Holds of 2-3 s at half and fully closed.
PROTOCOL = [
    (0, "sync flicks", "Hand still; flick index, ring and thumb sharply open-closed, one finger at a time, "
                       "5 flicks each (about 20 s).", "sync", True),
    (1, "open, wrist turns", "All fingers open and still for 5 s, then slow wrist turns: palm up and down, "
                             "side to side (about 30 s).", "baseline", False),
    (2, "index main", "Index main joint only, other fingers open: slow full open-close 3 times, holding 2-3 s at "
                      "half closed and at fully closed (about 30 s).", "sweep", False),
    (3, "index tip", "Index tip only, other fingers open: slow full open-close 3 times, holding 2-3 s at half "
                     "closed and at fully closed (about 30 s).", "sweep", False),
    (4, "index mixed", "Index main and tip together 3 times, then about 60 s of combinations, holding each 2-3 s: "
                       "main bent with the tip straight, tip bent with the main straight, both half, both closed. "
                       "Other fingers open.", "sweep", False),
    (5, "ring main", "Ring main joint only, other fingers open: slow full open-close 3 times, holding 2-3 s at "
                     "half closed and at fully closed (about 30 s).", "sweep", False),
    (6, "ring tip", "Ring tip only, other fingers open: slow full open-close 3 times, holding 2-3 s at half "
                    "closed and at fully closed (about 30 s).", "sweep", False),
    (7, "ring mixed", "Ring main and tip together 3 times, then about 60 s of combinations, holding each 2-3 s: "
                      "main bent with the tip straight, tip bent with the main straight, both half, both closed. "
                      "Other fingers open.", "sweep", False),
    (8, "thumb", "Thumb only, other fingers open: slow full sweeps 3 times, holding 2-3 s at half and fully "
                 "closed, then free thumb motion (about 40 s).", "sweep", False),
    (9, "whole hand", "Whole hand open-close slowly 3 times, holding 2-3 s at half closed and fully closed "
                      "(about 30 s).", "combo", True),
    (10, "air grasps", "NO object. Shape the hand for each grasp you will demo and close to where the object would "
                       "stop the fingers; hold 2-3 s, open, repeat at several closure levels. Also all three "
                       "fingers closing together slowly, and index with ring at different amounts (about 2-3 min).",
     "grasp", False),
    (11, "free motion", "Any finger combinations with wrist turns, mostly index and ring bent together by different "
                        "amounts, sometimes the thumb too (about 2 min).", "combo", True),
    (12, "sync flicks again", "As step 0: hand still, sharp flicks of index, ring and thumb, 5 each.", "sync", True),
]


#: The same protocol recorded with the board's stereo cameras and IMU along (launch_recording.py
#: --profile glove_demo --protocol glove-view): an IMU init motion first (offline ORB-SLAM3 orb_init needs it), and
#: wrist shakes at both ends, where the fisheye sees the scene swing exactly when SLAM and the gyro report rotation
#: (the site's timestamp_check script measures the offsets there).
SLAM_PROTOCOL = [
    (13, "IMU init", "Fingers open. Hold the glove still for 3 s, then about 10 s of turns and pushes on every axis "
                     "(roll, pitch, yaw, up-down, left-right, forward-back), then hold still for 3 s.", "imu_init", True),
    (14, "wrist shakes", "Fingers open and still. Sharp wrist turns back and forth, 5 about each axis (roll, pitch, "
                         "yaw), with the cameras on the scene (about 15 s).", "imu_sync", True),
] + PROTOCOL + [
    (15, "wrist shakes again", "As before: fingers open and still, sharp wrist turns back and forth, 5 about each "
                               "axis (about 15 s).", "imu_sync", True),
]

# --------------------------------------------------------------------------- preflight pieces

def check_encoders(latest: dict, endpoints: dict, *, allow_mirrored: bool = False) -> tuple[list[str], list[str]]:
    """Table lines and errors for the latest sample per bus. latest: {bus: EncoderSample}."""
    from echo.as5600 import direction_state, magnet_healthy, normalize, status_text
    lines, errors = [], []
    for joint, e in endpoints.items():
        s = latest.get(e["bus"])
        if s is None:
            errors.append(f"{joint} (bus {e['bus']}): no sample from the daemon")
            continue
        if not s.valid or not magnet_healthy(s.status):
            errors.append(f"{joint} (bus {e['bus']}): read failed or magnet unhealthy ({status_text(s.status)})")
            continue
        state = direction_state(s.raw_counts, e["open_raw"], e["closed_raw"])
        q = normalize(s.raw_counts, e["open_raw"], e["closed_raw"])
        lines.append(f"  {joint:10s} bus {e['bus']:2d}  raw {s.raw_counts:4d}  travel {q:4.2f}  {state}")
        if state == "MIRROR" and not allow_mirrored:
            errors.append(f"{joint}: counting mirrored (4095 - raw) since calibration; check it with "
                          "calibration/diagnostics/watch_encoder_flip.py, or pass --allow-mirrored "
                          "(processing un-mirrors exact flips)")
        elif state == "?":
            errors.append(f"{joint}: reading {s.raw_counts} is in neither its calibrated range nor the mirror; "
                          "remap the glove (calibration stage 1)")
    return lines, errors


def read_latest(port: int, buses, seconds: float = 1.5) -> dict:
    """Latest sample per bus over a short connection (the daemon serves one client: close after)."""
    from echo.encoder_stream import EncoderStream
    latest = {}
    deadline = time.monotonic() + seconds
    with EncoderStream("127.0.0.1", port) as stream:
        while time.monotonic() < deadline:
            for s in stream.read_samples():
                latest[s.encoder_id] = s
            if set(buses) <= set(latest) and time.monotonic() > deadline - seconds / 2:
                break
    return latest


#: A view whose pixels barely change down its columns, while they do across them, is not a picture. The glove
#: fisheye's view1 sent only vertical stripes through a whole teleop-view recording (2026-10-29): this ratio was 0.014
#: in every frame, while pictures measured 0.53 to 1.0.
STRIPED_BELOW = .2


def striped_views(img) -> list[str]:
    """The views (halves) of a packed frame that are vertical stripes instead of a picture."""
    import cv2
    import numpy as np
    mid = img.shape[1] // 2
    bad = []
    for name, half in (("view0", img[:, :mid]), ("view1", img[:, mid:])):
        g = cv2.cvtColor(half, cv2.COLOR_BGR2GRAY).astype(np.float32)
        down, across = np.abs(np.diff(g, axis=0)).mean(), np.abs(np.diff(g, axis=1)).mean()
        if across > 1 and down / across < STRIPED_BELOW:
            bad.append(name)
    return bad


def grab_preview(device: Path, helper: Path, out: Path, skip: int = 12, timeout_s: float = 8.) -> dict:
    """One packed frame through the capture helper, after `skip` frames; saves packed and per-view JPEGs.

    The first frames after the stream starts are dark in view0 while the exposure settles (both fisheyes on the workstation,
    2026-10-24: dark at frame 1, fine by frame 50), so the default skips about half a second. A camera that opens
    but sends nothing (the glove fisheye on 2026-10-24 23:01 UTC, until replugged) fails after `timeout_s`.
    """
    import threading
    from capture_sources import unpack_umi_header
    process = subprocess.Popen([str(helper), str(device), "2560", "800", "25"], stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE)
    watchdog = threading.Timer(timeout_s, process.kill)
    watchdog.start()
    try:
        for _ in range(skip + 1):
            header = process.stdout.read(52)
            if len(header) != 52:
                if not watchdog.is_alive():
                    raise RuntimeError(f"no frames from {device} within {timeout_s:g} s: the camera opens but sends "
                                       "nothing; unplug and replug it")
                raise RuntimeError("fisheye helper sent no frame: "
                                   + process.stderr.read().decode(errors="replace")[-400:])
            info = unpack_umi_header(header)
            payload = process.stdout.read(info["size"])
    finally:
        watchdog.cancel()
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
    import cv2
    import numpy as np
    img = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("preview frame did not decode")
    cv2.imwrite(str(out / "preview_packed.jpg"), img)
    mid = img.shape[1] // 2
    cv2.imwrite(str(out / "preview_view0.jpg"), img[:, :mid])
    cv2.imwrite(str(out / "preview_view1.jpg"), img[:, mid:])
    bad = striped_views(img)
    if bad:
        raise RuntimeError(f"{device}: {' and '.join(bad)} is vertical stripes, not a picture (see "
                           f"{out / ('preview_' + bad[0] + '.jpg')}). That camera module sends no image: reseat its "
                           "cable or replug the camera, then check it with just camera-focus")
    monotonic = info["flags"] & 0xE000 == 0x2000
    return dict(width=info["width"], height=info["height"], timestamp_flags=info["flags"],
                stamp_on_host_monotonic=monotonic, dequeue_minus_stamp_ms=(info["receive_ns"] - info["source_ns"]) / 1e6)


def ensure_helper(helper: Path) -> None:
    if helper.is_file():
        return
    helper.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["gcc", "-O2", "-Wall", "-o", str(helper), str(HERE / "umi_capture.c")], check=True)


# --------------------------------------------------------------------------- guided steps

def run_steps(read_line, alive, log, say=print, protocol=PROTOCOL, clock=time.monotonic_ns,
              flush=lambda: None) -> str:
    """Guide the protocol; returns 'done', 'quit' or 'recorder_stopped'.

    The screen always shows the step being recorded. Enter starts the first step; each later Enter means "this step is
    done" and starts the next; the Enter after the last step stops. In the first teleop view recording (2026-10-24)
    the next step's instruction appeared as soon as a step started, so it was done under the previous step's label,
    and a double Enter started two steps 0.09 ms apart. Keys typed ahead are now dropped (`flush`) before each wait.

    read_line(timeout) returns a line, '' on timeout, or None on end of input; alive() tells whether the recorder
    still runs; log(record) appends to steps.jsonl. Testable without a terminal or a recorder.
    """
    def wait_enter() -> str:
        flush()
        while True:
            if not alive():
                return "recorder_stopped"
            line = read_line(.5)
            if line is None:
                return "quit"
            if line == "":
                continue
            if line.strip().lower().startswith("q"):
                return "quit"
            return "enter"

    n = len(protocol)
    say(f"\nFirst step [{protocol[0][1]}]: {protocol[0][2]}\n  Enter to START it (q to stop).")
    for k, (step, label, instruction, kind, holdout) in enumerate(protocol):
        result = wait_enter()
        if result != "enter":
            log(dict(event="stop", reason=result, t_host_ns=clock()))
            return result
        log(dict(event="start", step=step, label=label, kind=kind, holdout=holdout, t_host_ns=clock()))
        after = f"next: [{protocol[k + 1][1]}]" if k + 1 < n else "stops the recording"
        say(f"\n>>> NOW step {k + 1}/{n} [{label}]: {instruction}\n    Enter when it is done -> {after} (q to stop).")
    result = wait_enter()
    log(dict(event="stop", reason="done" if result == "enter" else result, t_host_ns=clock()))
    return "done" if result == "enter" else result


def flush_input() -> None:
    """Drop keys typed ahead, so an old Enter does not start the next step or end a jog."""
    if sys.stdin.isatty():
        import termios
        termios.tcflush(sys.stdin, termios.TCIFLUSH)


def stdin_reader(timeout: float):
    ready, _, _ = select.select([sys.stdin], [], [], timeout)
    if not ready:
        return ""
    line = sys.stdin.readline()
    return None if line == "" else (line if line.strip() else "\n")


def wait_streams_live(events: Path, child, timeout: float = 30) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if child.poll() is not None:
            return False
        if events.exists() and any('"streams_live"' in line for line in events.read_text().splitlines()):
            return True
        time.sleep(.2)
    return False


# --------------------------------------------------------------------------- main

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, help="episode folder (default recordings/glove_view/glove_view_<UTC>, moved to the workstation afterwards)")
    p.add_argument("--serial", default=os.environ.get("ECHO_BOARD_SERIAL", ""), help="board adb serial (default $ECHO_BOARD_SERIAL)")
    p.add_argument("--adb", default="adb")
    p.add_argument("--umi-device", type=Path, default=DEFAULT_DEVICE)
    p.add_argument("--umi-helper", type=Path, default=HERE / "build" / "umi_capture")
    p.add_argument("--glove-mapping", type=Path, default=DEFAULT_MAPPING)
    p.add_argument("--daemon-port", type=int, default=15001)
    p.add_argument("--daemon-board-port", type=int, default=9001)
    p.add_argument("--seconds", type=float, default=1200, help="upper limit; the last Enter stops earlier")
    p.add_argument("--budget-mb-s", type=float, default=10)
    p.add_argument("--allow-mirrored", action="store_true", help="record even if an encoder counts mirrored")
    p.add_argument("--preflight-only", action="store_true")
    p.add_argument("--yes", action="store_true", help="skip the preview confirmation")
    p.add_argument("--hand-colour", choices=("green", "skin"), default="green",
                   help="what the operator's hand looks like: the green glove (default since 2026-11-09) "
                        "or skin (bare hand). Saved in session.json; processing segments by it")
    a = p.parse_args(argv)
    from echo.encoder_stream import prepare_glove_daemon
    from glove_view import load_endpoints
    from recording_store import claim, default_output

    output = (a.output or default_output("glove_view", time.strftime("glove_view_%Y%m%dT%H%M%SZ", time.gmtime()))).resolve()
    side = output.with_name(output.name + ".launch")
    if output.exists() or side.exists():
        p.error(f"{output} or its .launch folder already exists")
    claim(output, move=not a.preflight_only)  # in data_collection/recordings/<kind>/: locked, then moved to the workstation
    adb = [a.adb, "-s", a.serial]
    devices = subprocess.run([a.adb, "devices"], capture_output=True, text=True, timeout=20).stdout
    if f"{a.serial}\tdevice" not in devices.splitlines():
        print(f"board {a.serial} is not on adb here (plugged into the workstation?); adb devices says:\n{devices}")
        return 1
    endpoints = load_endpoints(a.glove_mapping)
    buses = [e["bus"] for e in endpoints.values()]
    print(f"glove calibration {a.glove_mapping}: " + ", ".join(f"{j}=bus {e['bus']}" for j, e in endpoints.items()))
    prepare_glove_daemon(adb, buses, a.daemon_port, a.daemon_board_port)
    latest = read_latest(a.daemon_port, buses)
    lines, errors = check_encoders(latest, endpoints, allow_mirrored=a.allow_mirrored)
    print("glove encoders (daemon, 100 Hz):\n" + "\n".join(lines))
    if errors:
        print("encoder check FAILED:\n  " + "\n  ".join(errors))
        return 1
    if not a.umi_device.exists():
        print(f"fisheye device {a.umi_device} not found; is the USB camera plugged in? (ls /dev/v4l/by-id)")
        return 1
    ensure_helper(a.umi_helper)
    side.mkdir(parents=True)
    preview = grab_preview(a.umi_device, a.umi_helper, side)
    print(f"preview: {side / 'preview_view0.jpg'} and {side / 'preview_view1.jpg'} "
          f"({preview['width']}x{preview['height']}, stamp on host monotonic: {preview['stamp_on_host_monotonic']}, "
          f"dequeue - stamp {preview['dequeue_minus_stamp_ms']:.1f} ms)")
    if not preview["stamp_on_host_monotonic"]:
        print("WARNING: V4L2 does not label the frame stamps CLOCK_MONOTONIC; processing will fall back to dequeue times")
    print(f"hand colour: {a.hand_colour}" + (" (operator wears the green glove)" if a.hand_colour == "green" else " (bare hand)"))
    mapping_copy = side / "glove_encoder_endpoints.yaml"
    shutil.copy2(a.glove_mapping, mapping_copy)
    need = 1.25 * a.budget_mb_s * 1e6 * a.seconds + (10 << 30)
    free = shutil.disk_usage(output.parent if output.parent.exists() else HERE).free
    print(f"disk: {free / 1e9:.0f} GB free, admission needs {need / 1e9:.0f} GB")
    session = dict(protocol=[dict(step=s, label=l, kind=k, holdout=h) for s, l, _, k, h in PROTOCOL],
                   glove_mapping=str(a.glove_mapping),
                   glove_mapping_sha256=hashlib.sha256(mapping_copy.read_bytes()).hexdigest(),
                   encoder_preflight=lines, preview=preview, adb_serial=a.serial, umi_device=str(a.umi_device),
                   hand_colour=a.hand_colour)
    (side / "session.json").write_text(json.dumps(session, indent=2) + "\n")
    if a.preflight_only:
        print("preflight passed (no recording made)")
        return 0
    if not a.yes:
        answer = input("Look at the two preview images. Enter to start recording, q to abort: ")
        if answer.strip().lower().startswith("q"):
            return 1

    stop_file = side / "STOP"
    command = [sys.executable, "-u", str(HERE / "record_episode.py"), str(output), "--profile", "glove_view",
               "--seconds", str(a.seconds), "--budget-mb-s", str(a.budget_mb_s), "--umi-device", str(a.umi_device),
               "--umi-helper", str(a.umi_helper), "--glove-daemon", f"127.0.0.1:{a.daemon_port}",
               "--glove-mapping", str(mapping_copy), "--stop-file", str(stop_file),
               "--session-metadata", str(side / "session.json")]
    log_file = (side / "recorder.log").open("w")
    # Own session: Ctrl-C reaches only this launcher, which then stops the recorder cleanly.
    child = subprocess.Popen(command, stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True)
    steps_file = (side / "steps.jsonl").open("a", buffering=1)
    log = lambda record: steps_file.write(json.dumps(record) + "\n")
    try:
        if not wait_streams_live(output / "events.jsonl", child):
            print("recorder did not go live; see", side / "recorder.log")
            stop_file.touch()
            child.wait(timeout=60)
            return 1
        print(f"\a>>> RECORDING  ({output})")
        result = run_steps(stdin_reader, lambda: child.poll() is None, log, flush=flush_input)
    except KeyboardInterrupt:
        log(dict(event="stop", reason="ctrl_c", t_host_ns=time.monotonic_ns()))
        result = "ctrl_c"
    finally:
        stop_file.touch()
        try:
            child.wait(timeout=90)
        except subprocess.TimeoutExpired:
            child.terminate()
            child.wait(timeout=10)
        steps_file.close()
        log_file.close()
    manifest = json.loads((output / "episode.json").read_text()) if (output / "episode.json").exists() else {}
    summary = json.loads((output / "stream_summary.json").read_text()) if (output / "stream_summary.json").exists() else {}
    streams = summary.get("streams", {})
    umi = streams.get("/echo/umi/packed", {})
    print(f"\nrecording {manifest.get('status', 'unknown')} ({result}); fisheye frames {umi.get('count')}, "
          f"missing by sequence {umi.get('missing_sequences')}; errors {manifest.get('errors')}")
    for topic, st in sorted(streams.items()):
        if topic.startswith("/echo/encoders/"):
            print(f"  {topic}: {st['count']} samples, missing {st['missing_sequences']}, "
                  f"unhealthy {st.get('unhealthy_samples', 0)}")
    print(f"next: python data_collection/glove_view.py extract {output} {output}_processed")
    return 0 if manifest.get("status") == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
