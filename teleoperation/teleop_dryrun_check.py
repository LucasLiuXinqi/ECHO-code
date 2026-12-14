"""Scripted dry run of xarm_slam_teleop.py: simulated glove SLAM poses over UDP and a scripted keyboard (a code check:
the poses are made up, so it says nothing about the real glove or SLAM).

usage: teleop_dryrun_check.py OUT_DIR [--frame glove|push] [--forward +y]
glove (the teleop's default): first a --calibrate run (the glove held level, then pushed 20 cm toward the robot's
  forward axis), then the teleop with the hand tipped 10 degrees at engage: 10 cm along the glove's left, 5 cm along its
  up, 20 degrees about its own up. Expected: the robot moves exactly along the mapped axes (left -> -x and up -> +z for
  forward +y), tilt and all.
push: the per-session push, then the same moves made in the room's axes.
At 4.5 s, in the middle of the sideways move, the map is corrected (a loop closure): the pose jumps by CORRECTION and
rev goes 1 -> 2. The robot must re-anchor and not follow the jump, losing at most that frame's own motion.
"""
import argparse
import json
import math
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import xarm_frames as xf  # noqa: E402

PORT = 5561
CORRECTION = np.array([0.03, -0.02, 0.01])                    # m, in W, at 4.5 s
R_HI = np.column_stack([[0, 1, 0], [-1, 0, 0], [0, 0, 1]]).astype(float)   # simulated mounting: IMU x = hand left, y = back, z = up
R_IC = np.array([[-0.99998, -0.00453, 0.00505], [-0.00037, -0.70730, -0.70691], [0.00677, -0.70690, 0.70728]])  # real extrinsic
HEADING = math.radians(30)                                    # where the operator faces, in the SLAM map
P0 = np.array([0.4, -0.1, 1.2])
START = [350.0, 0.0, 300.0, math.pi, 0.0, 0.0]


def quat(R):
    w = math.sqrt(max(0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return [x, y, z, w]


def hand(tilt_deg):
    """Hand axes in W (columns: forward, left, up), facing HEADING and tipped about its own forward axis."""
    return xf.rpy_to_matrix((0, 0, HEADING)) @ xf.rotvec_to_matrix([math.radians(tilt_deg), 0, 0])


def calibration_glove(t):
    R_hand = hand(0.0)
    p = P0 + R_hand[:, 0] * 0.2 * min(max(t - 1.5, 0.0), 1.0)          # hold, then push 20 cm along the hand
    return p, R_hand @ R_HI, 1


def teleop_glove(frame):
    R_hand0 = hand(10.0 if frame == "glove" else 0.0)
    axes = R_hand0 if frame == "glove" else xf.operator_frame([math.cos(HEADING), math.sin(HEADING), 0])

    def glove(t):
        p, R_hand = P0.copy(), R_hand0
        if frame == "push":                                             # the session push first
            p += axes[:, 0] * 0.2 * min(max(t - 1.0, 0.0), 1.0)
        p += axes[:, 1] * 0.1 * min(max(t - 4.0, 0.0), 1.0)              # left 10 cm
        p += axes[:, 2] * 0.05 * min(max(t - 5.0, 0.0), 1.0)             # up 5 cm
        if t >= 6:
            R_hand = xf.rotvec_to_matrix(axes[:, 2] * math.radians(20) * min(1.0, t - 6)) @ R_hand0   # turn 20 deg about up
        if t >= 4.5:
            p += CORRECTION
        return p, R_hand @ R_HI, 2 if t >= 4.5 else 1
    return glove


def run(out, args, glove, keys, wait=10):
    stop = threading.Event()

    def sender():
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); t0 = time.monotonic()
        while not stop.is_set():
            t = time.monotonic() - t0
            p, R_WI, rev = glove(t)
            msg = dict(t_ns=int(t * 1e9), state=2, imu=True, map=0, rev=rev, valid=True, p=p.tolist(), q=quat(R_WI @ R_IC),
                       qi=quat(R_WI), age_ms=60.0)
            sock.sendto(json.dumps(msg).encode(), ("127.0.0.1", PORT))
            time.sleep(1 / 30)

    proc = subprocess.Popen([sys.executable, "-u", str(HERE / "xarm_slam_teleop.py"), "--udp", f"127.0.0.1:{PORT}",
                             "--log", str(out / "teleop_logs"), "--start-tcp", ",".join(map(str, START)), *args],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = []
    threading.Thread(target=lambda: lines.extend(proc.stdout), daemon=True).start()
    time.sleep(0.3)
    threading.Thread(target=sender, daemon=True).start()
    t0 = time.monotonic()
    for at, key in keys:
        time.sleep(max(0, at - (time.monotonic() - t0)))
        if proc.poll() is None:
            proc.stdin.write(key); proc.stdin.flush()
    proc.wait(timeout=wait); stop.set(); time.sleep(0.1)
    return "".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--frame", default="glove", choices=("glove", "push"))
    p.add_argument("--forward", default="+y", choices=sorted(xf.FORWARD_AXES))
    a = p.parse_args()
    R_BO = xf.base_from_operator(a.forward)
    if a.frame == "glove":
        text = run(a.out, ["--calibrate", "--forward", a.forward], calibration_glove, ((0.6, "\n"), (3.2, "\n")))
        print(text.strip().splitlines()[-1])
        print("expected: glove forward = IMU -y, up = IMU +z, both 0 deg off (the simulated mounting; the hand faces 30 deg, not the robot)")
        keys = ((0.6, "\n"), (7.5, "q\n"))                               # engage, quit
    else:
        keys = ((0.6, "\n"), (2.5, "\n"), (3.5, "\n"), (7.5, "q\n"))     # calibrate, push done, engage, quit
    text = run(a.out, ["--frame", a.frame, "--forward", a.forward], teleop_glove(a.frame), keys)
    print("\n".join(text.strip().splitlines()[-3:]))
    log = [json.loads(l) for l in open(sorted((a.out / "teleop_logs").glob("teleop_*.jsonl"))[-1])]
    cmds = [e for e in log if e["kind"] == "cmd"]
    last = np.array(cmds[-1]["command"])
    expected = np.array(START[:3]) + R_BO @ np.array([0.0, 100.0, 50.0])       # 10 cm left, 5 cm up (operator/glove axes)
    print(f"{a.frame} frame, forward {a.forward}: final command {np.round(last, 2).tolist()}, expected {expected.round(1).tolist()} "
          "and +20 deg about base z")
    print("  (the left move may fall short by the one frame dropped at the re-anchor: 100 mm/s, about 4 mm at 30 Hz)")
    print("  re-anchors:", [(e["rev"], round(e["jump_m"] * 100, 1)) for e in log if e["kind"] == "reanchor"], "(rev, SLAM jump cm)")
    print("  position error mm:", round(float(np.linalg.norm(last[:3] - expected)), 2))
    R_exp = xf.rotvec_to_matrix([0, 0, math.radians(20)]) @ xf.rpy_to_matrix(START[3:])
    print("  orientation error deg:", round(math.degrees(xf.rotation_angle(xf.rpy_to_matrix(last[3:]) @ R_exp.T)), 3))


if __name__ == "__main__":
    main()
