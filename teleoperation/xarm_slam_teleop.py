#!/usr/bin/env python3
"""Teleoperate the xArm7 with the glove's live SLAM pose (slam/live/live_slam.py). Dry run unless --arm.

usage (the workstation, live_slam.py running and publishing to the same UDP port):
  python3 xarm_slam_teleop.py                                   # dry run: no arm connection, prints targets
  python3 xarm_slam_teleop.py --arm --scale 0.5 --rot-scale 0   # moves the arm; translation only, half scale

Frames and mapping: teleoperation/xarm_frames.py and teleoperation/README.md. Session:
  1. waits for SLAM poses with the IMU initialised (gravity-aligned map);
  2. directions, --frame glove (default): the axes are the glove's own. Its forward (where the fingers point) and up
     are two of the IMU's axes; once per mounting of the module on the glove, `--calibrate` finds which (hold the
     glove level, Enter; push it about 20 cm along its own forward, Enter; anywhere, no need to face the robot) and
     saves the mapping to --mapping: glove forward drives the robot's --forward axis (+y by default), glove up its +z,
     glove left the axis to the left of that (-x for +y). Each engage takes the glove's orientation at that moment,
     tilt included: moving or turning along a glove axis moves or turns the robot along the mapped axis.
     --frame push (before 2026-10-24): every session, face the robot's forward axis, Enter, push about 20 cm along
     it, Enter; the push fixes a levelled heading for the session (--heading-file reuses it on the same SLAM map);
  3. Enter engages (the robot follows the glove relative to the poses at that moment), Enter again disengages (the
     robot holds), q + Enter quits.
Safety: targets are clamped to the workspace box (and --z-min), limited per step to --speed, and the tool may turn at
most --max-rot-deg from its start orientation. Joint 7 never goes below -110 deg (J7_MIN_DEG, after
SLAM drift turned the tool until j7 went past it): before each target is sent the controller's inverse kinematics
predicts its joints; a target whose j7 would come within 1 deg of the limit is sent with the last orientation (the
tool turn held, translation kept), or not at all if that also would (the arm holds); a target the controller has no
solution for holds; and a measured j7 within 0.2 deg of the limit stops the arm. Only j7 is checked, and only on its
lower side (only j7 past the limit makes the hand hit the arm; "there's just lower limit for J7, no
upper for now"): the other joints take whatever configuration the controller chooses. The guard prints a change of
state at most once a second; every command and hold logs the reported and the predicted joints. The start and return
moves refuse a j7 target past the limit.
Mountings: down (above; j7 points at
the table, the hand on a 90 deg adapter) or forward (the hand on the j7 axis, facing forward: j7 is its roll and it
cannot hit the arm, so no j7 limit; the start pose and every return go to the forward start joints saved in the site
file, never to the controller's initial position, where the flange points at the table; the floor keeps the low
camera, 68 mm below the j7 axis, above the lowest plane; where the controller's IK has no solution our model's from
the reported joints decides whether to hold, since there the controller's IK fails for targets it can reach; the box
reaches 250 mm to the right). --to-forward-start makes the one move from the initial
position to the forward start with the hand off the arm. Disengaged (robot holds) on: SLAM not tracking, IMU not initialised,
another map, a pose jump over --jump-m/--jump-deg between frames (it then asks live SLAM to reset its map:
--slam-control), a SLAM map reset, or no pose for --stale-s; after a reset it says "SLAM back: Enter engages".
A map-wide correction
(loop closure, global BA, an inertial init step: the pose stream's rev moves; the local BA after each keyframe does
not count) re-anchors without moving the robot. A controller error, a mode change
(someone switched to teach mode) or Ctrl-C stops the arm (set_state 4). The xArm runs in mode 7 (online Cartesian
planning): every target replaces the previous one and the controller replans within --speed and --acc.
"""
import argparse
import json
import math
import os
import select
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import xarm_frames as xf  # noqa: E402

XARM_IP = os.environ.get("ECHO_XARM_IP", "")           # the arm controller's address; needed with --arm
XARM_SDK = os.environ.get("ECHO_XARM_SDK", str(HERE))   # folder of the xarm package, if it is not installed

#: Joint 7 hard limit (SLAM drift had turned the tool past it).
#: Lower side only.
J7_MIN_DEG = -110.0
J7_PLAN_MARGIN_DEG = 1.0        # a target whose predicted j7 comes within this of the limit is not sent as is
J7_STOP_MARGIN_DEG = 0.2        # a measured j7 within this of the limit stops the arm
NOTE_PERIOD_S = 1.0             # the j7 guard prints a change of state at most this often
#: Hand mountings. down: j7 points at the table and the hand sits on a 90 deg adapter
#: (j7 turns its heading; below J7_MIN_DEG it hits the j5/j6 housing); the start pose is the controller's initial
#: position with j7 turned --j7-offset-deg. forward: the hand on the j7 axis (j7 is its roll, it cannot hit the arm:
#: no j7 limit); the start pose is the joints saved in the site file. The site file's "mount" says which is on the arm.
MOUNTS = ("down", "forward")
#: Forward start proposed by the kinematic sim (xarm_sim_replay.start_joints("front"): today's
#: start TCP with the flange facing robot +y. --to-forward-start moves there (j7 stays where it is); --record-start
#: saves the pose actually used.
FORWARD_START_DEG = [-22.4, 22.1, 11.9, 34.6, 77.0, 88.4, -82.8]
FORWARD_DRY_START_TCP = "321.5,40.6,127.2,-1.5779,-0.1327,0.0289"   # its TCP in the sim (dry run default when forward)
LOW_CAMERA_MM = 68.0            # forward: the low camera, the hand's lowest point, below the j7 axis
#: --box default per mounting, mm relative to the start TCP. forward: 250 mm to the operator's right (+x; user
#: 2026-10-29 "it can't move right too much": 698 of 4849 commands sat on the 150 mm edge); the sim reaches x 620 to
#: 750 from the forward start in every orientation tried, so x 571 keeps 50 mm or more.
BOX_DEFAULTS = {"down": "-150,150,-200,200,-300,150", "forward": "-150,250,-200,200,-300,150"}
#: forward: where the controller's IK has no solution, our model's (xarm_sim) from the reported joints decides; its
#: solution must stay within this of them (a nearby configuration, not another branch).
MODEL_IK_MAX_DEG = 45.0


def j7_guard(step, command, predict, j7_min=J7_MIN_DEG, margin=J7_PLAN_MARGIN_DEG):
    """Check a TCP target (mm, rad) against the j7 limit before it is sent. predict(pose) gives the controller's
    inverse kinematics (7 joint angles, deg) or None.

    Returns (pose to send, or None to hold the last command; state; predicted joints of the pose returned, or of the
    target when holding). State None: the target passes (its j7 stays at or above j7_min + margin). "turn held": the
    target's translation goes with the last commanded orientation (command[3:6]), which passes. "holding": neither
    passes. "no IK": the controller has no solution for the target. Only j7 is checked: the other
    joints may take any configuration, so a prediction far from the arm's joints elsewhere passes (until 2026-10-28 a
    20 deg rule held it and kept the arm still most of the time near the wrist singularity."""
    q = predict(step)
    if q is None:
        return None, "no IK", None
    if q[6] >= j7_min + margin:
        return step, None, q
    alt = np.asarray(step, dtype=float).copy()
    alt[3:6] = np.asarray(command, dtype=float)[3:6]
    q2 = predict(alt)
    if q2 is not None and q2[6] >= j7_min + margin:
        return alt, "turn held", q2
    return None, "holding", q


_model = []


def model_ik(pose, seed_deg, max_change_deg=MODEL_IK_MAX_DEG):
    """Our kinematic model's IK (xarm_sim: DH fitted to the controller's FK, 2 mm RMS) for a TCP pose (mm, rad) from
    seed_deg: 7 joint angles in deg inside the joint limits and within max_change_deg of the seed, or None."""
    from xarm_sim import JOINT_HI_DEG, JOINT_LO_DEG, Kinematics
    if not _model:
        _model.append(Kinematics())
    seed = np.asarray(seed_deg, dtype=float)
    q = _model[0].ik(np.asarray(pose, dtype=float), seed)
    if q is None or np.any(q < JOINT_LO_DEG) or np.any(q > JOINT_HI_DEG) or np.abs(q - seed).max() > max_change_deg:
        return None
    return [float(v) for v in q]


def with_model_ik(predict, seed_deg, src, model=None):
    """predict(pose) for the forward mounting: the controller's IK, or, where it has no solution, the model's from the
    reported joints seed_deg. On the forward start's right side (x > 400 mm) the controller's IK answered another
    branch for 12 to 27 % of the targets (j2 swinging 230 deg for a 3 mm step) and no solution for 60 that the model
    and the controller itself, from the start pose, solve; the arm's own planner moved through them at under 36 deg/s
   . Sets src["src"] to "controller", "model" or None."""
    model = model or model_ik

    def f(pose):
        q = predict(pose)
        if q is not None:
            src["src"] = "controller"
            return q
        q = model(pose, seed_deg) if seed_deg is not None else None
        src["src"] = None if q is None else "model"
        return q
    return f


def j7_message(state, q, j7_min=J7_MIN_DEG, held=None):
    """The operator's line for a j7 guard state (q: the predicted joints j7_guard returned; held: the state shown
    before, for the line when it clears)."""
    if state is None:
        return "IK solution again: moving" if held == "no IK" else "j7 limit released"
    if state == "no IK":
        return "no IK solution for the target: holding"
    need = f"the target needs j7 {q[6]:.1f} deg" if state == "holding" else "the turn needs j7 past it"
    if state == "turn held":
        return f"j7 limit: tool turn held ({need}; limit {j7_min:g}); turn back to free it"
    return f"j7 limit: holding ({need}; limit {j7_min:g}); move or turn back to free it"


class StateNote:
    """Prints a state's line when the state changes, at most once per period_s. A change inside the period is shown
    when the period has passed, if the state then still differs from the one last shown, so a flicker at the limit
    prints about once a second instead of every frame."""

    def __init__(self, period_s=NOTE_PERIOD_S, out=None):
        self.period, self.out = float(period_s), out or (lambda text: print(text, flush=True))
        self.shown, self.t_shown = None, -math.inf

    def update(self, state, text, now):
        """Call every frame with the current state; returns True when it printed."""
        if state == self.shown or now - self.t_shown < self.period:
            return False
        self.out(text)
        self.shown, self.t_shown = state, now
        return True


def j7_past_limit(joints, j7_min=J7_MIN_DEG, margin=J7_STOP_MARGIN_DEG):
    """True when a measured j7 (deg) is within `margin` of the limit or past it."""
    return joints is not None and float(joints[6]) < j7_min + margin


def read_site(path):
    """The site file (floor, mounting, forward start pose) as a dict ({} if there is none)."""
    return json.loads(Path(path).read_text()) if Path(path).is_file() else {}


def update_site(path, **kv):
    site = read_site(path)
    site.update(kv)
    Path(path).write_text(json.dumps(site, indent=1) + "\n")
    return site


def forward_start(site, path):
    """The forward mounting's start joints from the site file; exits with a hint if none is saved."""
    if "forward_start_joints" not in site:
        raise SystemExit(f"no forward start pose in {path}: move there with --to-forward-start (hand off the arm), or "
                         "jog the arm there and run --record-start")
    return [float(v) for v in site["forward_start_joints"]]


def imu_matrix(msg):
    """The glove's IMU orientation R_WI from a pose datagram (live_slam.py publishes it as qi), or None."""
    return xf.quat_to_matrix(msg["qi"]) if msg.get("qi") else None


def calibrate_glove(a, rx, kb, write, wait_for_slam, path):
    """Find which IMU axes are the glove's up and forward (no arm): up from gravity while the glove is held level,
    forward from a push along the glove's own forward; both snapped to the nearest IMU axes and saved as the mapping
    glove forward -> the robot's --forward axis, glove up -> +z."""
    msg = wait_for_slam()
    if imu_matrix(msg) is None:
        raise SystemExit("the SLAM stream has no glove IMU orientation (qi): update live_slam.py")

    def enter():
        while (key := kb.poll()) is None:
            rx.poll(); time.sleep(0.005)
        if key == "q":
            raise KeyboardInterrupt

    while True:
        print("GLOVE AXES: hold the glove level, the way you will teleoperate (no need to face the robot); keep it still "
              "and press Enter", flush=True)
        enter()
        ups, t0 = [], time.monotonic()
        while len(ups) < 15 and time.monotonic() - t0 < 3.0:     # half a second of poses
            m = rx.poll()
            if m and m.get("valid") and imu_matrix(m) is not None:
                ups.append(imu_matrix(m).T @ xf.UP)
            time.sleep(0.005)
        if len(ups) < 5:
            print("no SLAM poses: is live_slam.py running and tracking?", flush=True); continue
        up_I = np.mean(ups, axis=0)
        R_WI0 = imu_matrix(rx.latest)
        print("now push the glove ~20 cm straight along its own forward (where your fingers point), without turning it; "
              "hold it still and press Enter", flush=True)
        path_W = []
        while (key := kb.poll()) is None:
            m = rx.poll()
            if m and m.get("valid"):
                path_W.append(m["p"])
            time.sleep(0.005)
        if key == "q":
            raise KeyboardInterrupt
        try:
            heading_W, push = xf.push_heading(path_W)
        except ValueError as exc:
            print(f"push rejected: {exc}; again", flush=True); continue
        M, report = xf.glove_mapping(up_I, R_WI0.T @ heading_W, a.forward)
        report.update(push=push)
        path.write_text(json.dumps(dict(created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), M=M.tolist(),
                                        up_I=(up_I / np.linalg.norm(up_I)).tolist(), forward_I=(R_WI0.T @ heading_W).tolist(),
                                        **report), indent=1) + "\n")
        write(kind="glove_mapping", M=M, report=report)
        print(f"glove forward = IMU {report['forward_axis']} ({report['forward_off_deg']} deg off it), glove up = IMU "
              f"{report['up_axis']} ({report['up_off_deg']} deg off); push {push}; glove forward drives the robot's {a.forward}, "
              f"up its +z; saved to {path}", flush=True)
        if max(report["up_off_deg"], report["forward_off_deg"]) > 15:
            print("WARNING: more than 15 deg from an IMU axis: either the glove was not level or the push not along its forward, "
                  "or the glove's directions do not line up with the IMU's axes; redo it or check the mounting", flush=True)
        return 0


def pose_matrix(msg):
    T = np.eye(4)
    T[:3, :3] = xf.quat_to_matrix(msg["q"])
    T[:3, 3] = msg["p"]
    return T


class PoseReceiver:
    """Latest pose datagram from live_slam.py."""

    def __init__(self, address):
        host, port = address.rsplit(":", 1)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((host, int(port)))
        self.sock.setblocking(False)
        self.latest, self.received_at, self.count = None, None, 0

    def poll(self):
        """Drain the socket; return the newest pose received in this call (or None)."""
        newest = None
        while True:
            try:
                data, _ = self.sock.recvfrom(65536)
            except BlockingIOError:
                break
            msg = json.loads(data)
            newest, self.latest, self.received_at = msg, msg, time.monotonic()
            self.count += 1
        return newest


class Keyboard:
    """Line commands from stdin without blocking: "" for Enter alone (engage / disengage, calibration steps), "q" for a
    line starting with q (quit) or end of input, None otherwise. Any other line is ignored with a hint: a stray key
    must never engage or disengage the robot (on 2026-10-23 "qq" + Enter, typed while targets scrolled, disengaged
    instead of quitting, and "a" + Enter would have engaged)."""

    def poll(self):
        if not select.select([sys.stdin], [], [], 0)[0]:
            return None
        line = sys.stdin.readline()
        command = line.strip().lower()
        if line == "" or command.startswith("q"):
            return "q"
        if command:
            print(f"ignored {command!r}: Enter alone engages / disengages, q + Enter quits", flush=True)
            return None
        return ""


class DryArm:
    """Stand-in for the arm: starts at --start-tcp and 'moves' instantly to every target."""

    def __init__(self, start):
        self.tcp = np.asarray(start, dtype=float)

    def position(self):
        return self.tcp.copy()

    def check(self):
        return None

    def actual(self):
        return self.tcp.tolist()

    def move(self, target, speed, acc):
        self.tcp = np.asarray(target, dtype=float)

    def stop(self, reason):
        print(f"(dry run) stop: {reason}")


class XArm:
    """The real arm in mode 7 (online Cartesian planning)."""

    def __init__(self, ip, tcp_load=None):
        sys.path.insert(0, XARM_SDK)
        from xarm.wrapper import XArmAPI
        self.arm = XArmAPI(ip, is_radian=True)
        time.sleep(0.8)
        if not self.arm.connected:
            raise SystemExit("not connected to the xArm")
        a = self.arm
        print(f"xArm: state {a.state} mode {a.mode} err {a.error_code} warn {a.warn_code} motors {a.motor_enable_states[:7]}")
        if a.error_code != 0:
            raise SystemExit("controller error set; clear it in UFactory Studio first")
        a.clean_warn()
        self.j7_min = J7_MIN_DEG
        if tcp_load:
            w, cx, cy, cz = tcp_load
            a.set_tcp_load(w, [cx, cy, cz], wait=True)

    def go_to_start(self, j7_offset_deg, confirm):
        """The start pose is the controller's initial position (UFactory Studio) with j7 turned by j7_offset_deg (the
        tool's mounting, -90 since 2026-10-23). If the arm is not there, show the joint move, wait for confirm(), and
        move in joint space at 20 deg/s; joints 1 to 6 must already be within 5 deg of it (only j7 may be far)."""
        a = self.arm
        code, init = a.get_initial_point()
        if code != 0 or len(init) < 7:
            raise SystemExit(f"cannot read the initial position from the controller (code {code})")
        target = [float(v) for v in init[:7]]
        target[6] += j7_offset_deg
        if target[6] < getattr(self, "j7_min", J7_MIN_DEG) + J7_PLAN_MARGIN_DEG:
            raise SystemExit(f"the start pose has j7 {target[6]:.1f} deg, past the j7 limit {getattr(self, 'j7_min', J7_MIN_DEG):g}: "
                             "change --j7-offset-deg")
        self.go_to_joints(target, confirm, f"START POSE: initial position with j7 turned {j7_offset_deg:+.0f} deg",
                          "its initial position", "bring it there first (UFactory Studio: Initial Position)")

    def go_to_joints(self, target, confirm, title, what, hint):
        """Move to `target` (7 joints, deg) in joint space at 20 deg/s after confirm(); joints 1 to 6 must already be
        within 5 deg of it (only j7 may be far). `what` names the pose in the refusal, `hint` says how to get there."""
        a = self.arm
        code, now = a.get_servo_angle(is_radian=False)
        if code != 0:
            raise SystemExit(f"cannot read the joints (code {code})")
        now = [float(v) for v in now[:7]]
        diff = [n - t for n, t in zip(now, target)]
        if max(abs(d) for d in diff[:6]) > 5.0:
            raise SystemExit(f"the arm is not near {what} (joints {[round(v, 1) for v in now]}, target "
                             f"{[round(v, 1) for v in target]}): {hint}")
        if max(abs(d) for d in diff) <= 0.5:
            print(f"arm at the start pose: joints {[round(v, 1) for v in now]}", flush=True)
            return
        moves = ", ".join(f"j{i + 1} {n:.1f} -> {t:.1f}" for i, (n, t) in enumerate(zip(now, target)) if abs(n - t) > 0.5)
        confirm(f"{title}; move {moves} at 20 deg/s. Keep clear, hand on the e-stop, press Enter (q + Enter quits)")
        a.motion_enable(enable=True); a.set_mode(0); a.set_state(0); time.sleep(0.5)
        code = a.set_servo_angle(angle=target, speed=20, mvacc=100, wait=True, is_radian=False)
        code2, after = a.get_servo_angle(is_radian=False)
        if code != 0 or a.error_code != 0 or max(abs(float(x) - t) for x, t in zip(after[:7], target)) > 0.5:
            raise SystemExit(f"start move failed: code {code}, err {a.error_code}, joints {[round(float(x), 1) for x in after[:7]]}")
        print(f"at the start pose: joints {[round(float(x), 1) for x in after[:7]]}", flush=True)

    def go_online(self):
        a = self.arm
        a.motion_enable(enable=True)
        a.set_mode(7)
        a.set_state(0)
        time.sleep(0.5)
        if a.mode != 7 or a.error_code != 0:
            raise SystemExit(f"arm did not enter mode 7 cleanly (mode {a.mode}, err {a.error_code})")

    def position(self):
        code, pose = self.arm.get_position(is_radian=True)
        if code != 0:
            raise RuntimeError(f"get_position code {code}")
        return np.asarray(pose[:6], dtype=float)

    def check(self):
        a = self.arm
        if a.error_code != 0:
            return self.fault()
        if a.mode != 7:
            return f"controller mode changed to {a.mode}"
        if a.state == 4:
            return "controller stopped (state 4)"
        joints = self.joints_deg()
        if j7_past_limit(joints, self.j7_min):
            return f"j7 measured at {joints[6]:.1f} deg, at the hard limit {self.j7_min:g} deg"
        return None

    def joints_deg(self):
        """The arm's joints from its report stream (deg; no request)."""
        return [math.degrees(float(v)) for v in self.arm.angles[:7]]

    def predict(self, pose):
        """The controller's inverse kinematics for a TCP pose (mm, rad): 7 joint angles in deg, or None (its return
        code is kept in ik_code)."""
        code, q = self.arm.get_inverse_kinematics([float(v) for v in pose], input_is_radian=True, return_is_radian=False)
        self.ik_code = code
        return [float(v) for v in q[:7]] if code == 0 and q is not None and len(q) >= 7 else None

    def move(self, target, speed, acc):
        x, y, z, r, p, yw = (float(v) for v in target)
        code = self.arm.set_position(x=x, y=y, z=z, roll=r, pitch=p, yaw=yw, speed=speed, mvacc=acc, is_radian=True, wait=False)
        if code != 0:
            raise RuntimeError(f"set_position returned {code}: {self.fault()}")

    def fault(self):
        """The controller's error and warning codes with their descriptions (for the log when a move is refused)."""
        a = self.arm
        try:
            _, (err, warn) = a.get_err_warn_code()
        except Exception:                                   # noqa: BLE001 -- best effort while stopping
            err, warn = a.error_code, a.warn_code
        try:
            from xarm.core.config.x_code import ControllerError, ControllerWarn
            err_txt = ControllerError(err).title.get("en", "") if err else "none"
            warn_txt = ControllerWarn(warn).title.get("en", "") if warn else "none"
        except Exception:                                   # noqa: BLE001
            err_txt = warn_txt = "?"
        return f"controller error {err} ({err_txt}), warning {warn} ({warn_txt}), state {a.state}, mode {a.mode}"

    def actual(self):
        """The arm's TCP pose from its report stream (mm, rad; no request)."""
        return [float(v) for v in self.arm.position[:6]]

    def stop(self, reason):
        print(f"STOP: {reason}")
        try:
            self.arm.set_state(4)
        finally:
            self.arm.disconnect()


def path_lowest(arm, now, target, points=21):
    """The flange's lowest z (mm) at `points` points of the joint-space path now -> target (the controller's forward
    kinematics), or None if it fails."""
    lowest = None
    for k in range(points):
        q = [n + (t - n) * k / (points - 1) for n, t in zip(now, target)]
        code, tcp = arm.get_forward_kinematics(q, input_is_radian=False, return_is_radian=False)
        if code != 0:
            return None
        lowest = float(tcp[2]) if lowest is None else min(lowest, float(tcp[2]))
    return lowest


def return_to_start(arm, j7_offset_deg, floor_z, max_away_deg=45.0, speed_deg_s=20.0, log=print, move=True, target_joints=None):
    """Drive the arm back to the start pose in joint space, without a prompt (`just stop`), only when it is safe: no
    controller error, joints 1 to 6 within max_away_deg of the start pose, and the flange above floor_z - 2 mm at 21
    points along the joint path (forward kinematics from the controller). The start pose is target_joints (the forward
    mounting's) or else the controller's initial position with j7 turned j7_offset_deg (the down mounting's).
    `arm` is an xarm XArmAPI in degrees. Returns a one-line result."""
    if arm.error_code != 0:
        return f"not returning: controller error {arm.error_code} (clear it first)"
    if target_joints is not None:
        target = [float(v) for v in target_joints[:7]]
    else:
        code, init = arm.get_initial_point()
        if code != 0 or len(init) < 7:
            return f"not returning: cannot read the initial position (code {code})"
        target = [float(v) for v in init[:7]]
        target[6] += j7_offset_deg
        if target[6] < J7_MIN_DEG + J7_PLAN_MARGIN_DEG:
            return f"not returning: the start pose has j7 {target[6]:.1f} deg, past the j7 limit {J7_MIN_DEG:g}"
    code, now = arm.get_servo_angle(is_radian=False)
    if code != 0:
        return f"not returning: cannot read the joints (code {code})"
    now = [float(v) for v in now[:7]]
    away = max(abs(n - t) for n, t in zip(now[:6], target[:6]))
    if away > max_away_deg:
        return f"not returning: joints 1 to 6 are up to {away:.0f} deg from the start pose (limit {max_away_deg:.0f}): move it by hand"
    if max(abs(n - t) for n, t in zip(now, target)) <= 0.5:
        return "already at the start pose"
    lowest = path_lowest(arm, now, target)
    if lowest is None:
        return "not returning: forward kinematics failed"
    if lowest < floor_z - 2.0:
        return f"not returning: the path would take the flange to z {lowest:.0f} mm, below the floor {floor_z:.0f} mm"
    plan = ", ".join(f"j{i + 1} {n:.1f} -> {t:.1f}" for i, (n, t) in enumerate(zip(now, target)) if abs(n - t) > 0.5)
    if not move:
        return f"would return: {plan}; lowest point on the way z {lowest:.0f} mm (floor {floor_z:.0f})"
    log(f"returning to the start pose at {speed_deg_s:.0f} deg/s: {plan}; lowest point on the way z {lowest:.0f} mm")
    arm.motion_enable(enable=True); arm.set_mode(0); arm.set_state(0); time.sleep(0.5)
    code = arm.set_servo_angle(angle=target, speed=speed_deg_s, mvacc=100, wait=True, is_radian=False)
    code2, after = arm.get_servo_angle(is_radian=False)
    if code != 0 or arm.error_code != 0 or max(abs(float(x) - t) for x, t in zip(after[:7], target)) > 0.5:
        return f"return failed: code {code}, error {arm.error_code}, joints {[round(float(x), 1) for x in after[:7]]}"
    return f"at the start pose: joints {[round(float(x), 1) for x in after[:7]]}"


def to_forward_start(arm, target, floor_z, confirm, log=print, near_deg=5.0, speed_deg_s=20.0, keep_j7=True):
    """--to-forward-start: the one move from the down mounting's start to the forward start joints `target`, made with
    the hand off the arm (on the 90 deg adapter it would end up pointing at the table). Only from joints 1 to 6 within
    near_deg of the controller's initial position, with no controller error and the flange above floor_z - 2 mm at
    21 points of the joint path; j7 stays where it is if keep_j7, else goes to target's; confirm() first; 20 deg/s. `arm` is an xarm XArmAPI in degrees.
    Returns (reached joints or None, one-line result)."""
    if arm.error_code != 0:
        return None, f"not moving: controller error {arm.error_code} (clear it first)"
    code, init = arm.get_initial_point()
    code2, now = arm.get_servo_angle(is_radian=False)
    if code != 0 or code2 != 0 or len(init) < 7:
        return None, f"not moving: cannot read the arm (codes {code}, {code2})"
    now = [float(v) for v in now[:7]]
    away = max(abs(n - float(i)) for n, i in zip(now[:6], init[:6]))
    if away > near_deg:
        return None, (f"not moving: joints 1 to 6 are up to {away:.0f} deg from the controller's initial position (limit "
                      f"{near_deg:.0f}): this move starts there")
    goal = [float(v) for v in target[:6]] + [now[6] if keep_j7 else float(target[6])]
    lowest = path_lowest(arm, now, goal)
    if lowest is None:
        return None, "not moving: forward kinematics failed"
    if lowest < floor_z - 2.0:
        return None, f"not moving: the path would take the flange to z {lowest:.0f} mm, below the floor {floor_z:.0f} mm"
    plan = ", ".join(f"j{i + 1} {n:.1f} -> {t:.1f}" for i, (n, t) in enumerate(zip(now, goal)) if abs(n - t) > 0.5)
    confirm(f"MOVE TO THE FORWARD START with the hand OFF the arm: {plan} at {speed_deg_s:.0f} deg/s; lowest flange z on "
            f"the way {lowest:.0f} mm (floor {floor_z:.0f}). Keep clear, hand on the e-stop, press Enter (q + Enter quits)")
    arm.motion_enable(enable=True); arm.set_mode(0); arm.set_state(0); time.sleep(0.5)
    code = arm.set_servo_angle(angle=goal, speed=speed_deg_s, mvacc=100, wait=True, is_radian=False)
    code2, after = arm.get_servo_angle(is_radian=False)
    after = [float(x) for x in after[:7]]
    if code != 0 or arm.error_code != 0 or max(abs(x - t) for x, t in zip(after, goal)) > 0.5:
        return None, f"move failed: code {code}, error {arm.error_code}, joints {[round(x, 1) for x in after]}"
    return after, f"at the forward start: joints {[round(x, 1) for x in after]}"


#: --fold / --unfold joint speed cap, deg/s. The line was checked by the user stepping through it at 10 deg/s, then
#: run continuous at 10 (2026-11-24); 20 is --home's speed; above 30 is a decision to make with the user.
FOLD_SPEED_MAX_DEG_S = 30.0


def stepped_move(arm, start, goal, steps, ask, floor_z, names=("home", "the folding pose"), speed_deg_s=10.0,
                 start_tol_deg=1.0, arrive_tol_deg=0.5, log=print):
    """`just fold` / `just unfold`: from the named pose `start` to `goal` (7 absolute joints, deg) along the straight
    joint-space line, cut into `steps` equal steps (1: one continuous move along the same line). Before every step
    ask(text) shows that step's absolute target and returns True to move (Enter) or False to hold where the arm is
    (q). Ctrl-C during a move stops the arm (state 4) where it is. Moves only when every joint reads within
    start_tol_deg of `start` and there is no controller error, with the flange above floor_z - 2 mm on the whole line
    (controller FK); after each step the joints must read within arrive_tol_deg of its target. Returns a one-line result."""
    start, goal = [float(v) for v in start[:7]], [float(v) for v in goal[:7]]
    if arm.error_code != 0:
        return f"not moving: controller error {arm.error_code} (clear it first)"
    code, now = arm.get_servo_angle(is_radian=False)
    if code != 0:
        return f"not moving: cannot read the joints (code {code})"
    now = [float(v) for v in now[:7]]
    off = [f"j{i + 1} reads {n:.1f}, {names[0]} has {t:.1f}" for i, (n, t) in enumerate(zip(now, start))
           if abs(n - t) > start_tol_deg]
    if off:
        return f"not moving: the arm is not at {names[0]} (within {start_tol_deg:g} deg): " + "; ".join(off)
    lowest = path_lowest(arm, start, goal, points=max(21, 4 * steps + 1))
    if lowest is None:
        return "not moving: forward kinematics failed"
    if lowest < floor_z - 2.0:
        return f"not moving: the line would take the flange to z {lowest:.0f} mm, below the floor {floor_z:.0f} mm"
    fmt = lambda q: "[" + ", ".join(f"{v:.2f}" for v in q) + "]"
    largest = max(abs(g - t) for g, t in zip(goal, start)) / steps
    how = ("one continuous move along the joint-space line" if steps == 1 else
           f"{steps} steps along the joint-space line, up to {largest:.1f} deg per step")
    log(f"{names[0]} {fmt(start)} -> {names[1]} {fmt(goal)}: {how}, {speed_deg_s:.0f} deg/s; lowest flange z on the way "
        f"{lowest:.0f} mm (floor {floor_z:.0f}). Keep clear, hand on the e-stop; Ctrl-C stops the arm.")
    enabled = False
    for k in range(1, steps + 1):
        target = [s_ + (g - s_) * k / steps for s_, g in zip(start, goal)]
        change = ", ".join(f"j{i + 1} {a_:.1f} -> {b:.1f}" for i, (a_, b) in enumerate(zip(now, target)) if abs(a_ - b) > 0.05)
        what = f"to {names[1]}" if steps == 1 else f"step {k}/{steps} ({100 * k / steps:.0f} %): to"
        if not ask(f"{what} {fmt(target)} ({change}). Enter moves, q + Enter holds here"):
            return (f"quit before moving" if k == 1 else
                    f"stopped after step {k - 1} of {steps}: holding at {fmt(now)} ({names[1]} not reached)")
        if not enabled:
            arm.motion_enable(enable=True); arm.set_mode(0); arm.set_state(0); time.sleep(0.5)
            enabled = True
        try:
            code = arm.set_servo_angle(angle=target, speed=speed_deg_s, mvacc=100, wait=True, is_radian=False)
        except KeyboardInterrupt:
            arm.set_state(4)                # stop: the arm holds where it is
            code2, after = arm.get_servo_angle(is_radian=False)
            return (f"stopped by Ctrl-C during {'the move' if steps == 1 else f'step {k}'}: holding at "
                    f"{fmt([float(v) for v in after[:7]])} (neither pose; jog it to one)")
        code2, after = arm.get_servo_angle(is_radian=False)
        now = [float(v) for v in after[:7]]
        miss = max(abs(x - t) for x, t in zip(now, target))
        if code != 0 or code2 != 0 or arm.error_code != 0 or miss > arrive_tol_deg:
            return (f"step {k} failed: code {code}, error {arm.error_code}, joints {fmt(now)}, up to {miss:.1f} deg from "
                    "its target; stopped")
        log(f"step {k}/{steps} reached: {fmt(now)}")
    return f"at {names[1]}: joints {fmt(now)}"


def fold(a, site, path, mount, ask, floor_z, back=False):
    """--fold / --unfold: home (the mounting's start pose) to the saved folding pose, or back, in a.fold_steps steps."""
    if "fold_joints" not in site:
        raise SystemExit(f"no folding pose in {path}: put the arm there and run just record-fold")
    if site.get("fold_mount", mount) != mount:
        raise SystemExit(f"the folding pose was recorded in the {site['fold_mount']} mounting, the arm is set to {mount}: "
                         "record it again in this mounting")
    others = other_arm_jobs()
    if others:
        raise SystemExit(f"not moving: another arm job is running: {others[0][:100]}")
    arm = connect_read_only()
    try:
        if mount == "forward":
            home_joints = forward_start(site, path)
        else:
            code, init = arm.get_initial_point()
            if code != 0 or len(init) < 7:
                raise SystemExit(f"cannot read the initial position (code {code})")
            home_joints = [float(v) for v in init[:7]]
            home_joints[6] += a.j7_offset_deg
        poses = [("home", home_joints), ("the folding pose", site["fold_joints"])]
        if back:
            poses.reverse()
        result = stepped_move(arm, poses[0][1], poses[1][1], a.fold_steps, ask, floor_z,
                              names=(poses[0][0], poses[1][0]), speed_deg_s=a.fold_speed)
        print(result, flush=True)
        return 0 if result.startswith("at ") else 1
    finally:
        arm.disconnect()


def other_arm_jobs(markers=tuple(filter(None, os.environ.get("ECHO_OTHER_ARM_JOBS", "").split(",")))):
    """Command lines of other processes driving the arm (names in $ECHO_OTHER_ARM_JOBS, comma-separated), leaving out this process and
    the shells that started it (their command lines may mention the markers)."""
    skip, pid = set(), os.getpid()
    while pid > 1:
        skip.add(pid)
        try:
            pid = int(next(l.split()[1] for l in open(f"/proc/{pid}/status") if l.startswith("PPid:")))
        except (OSError, StopIteration, ValueError):
            break
    found = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit() or int(d.name) in skip:
            continue
        try:
            cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if any(m in cmd for m in markers):
            found.append(cmd.strip())
    return found


def home(a, floor_z, target_joints=None):
    """--home: return to the start pose (see return_to_start; target_joints: the forward mounting's) and leave the arm
    holding there."""
    others = other_arm_jobs()
    if others:
        print(f"not returning: another arm job is running: {others[0][:100]}")
        return 1
    sys.path.insert(0, XARM_SDK)
    from xarm.wrapper import XArmAPI
    arm = XArmAPI(XARM_IP, is_radian=False)
    try:
        time.sleep(0.8)
        result = return_to_start(arm, a.j7_offset_deg, floor_z, move=not a.home_check, target_joints=target_joints)
        print(result, flush=True)
        return 0 if result.startswith(("at the start", "already", "would return")) else 1
    finally:
        arm.disconnect()


def connect_read_only():
    """An XArmAPI in degrees for reading (callers never change the controller's mode or state)."""
    sys.path.insert(0, XARM_SDK)
    from xarm.wrapper import XArmAPI
    arm = XArmAPI(XARM_IP, is_radian=False)
    time.sleep(0.8)
    return arm


def set_mount(path, mount):
    """--set-mount: save which mounting is on the arm (no motion) and say what it changes."""
    site = update_site(path, mount=mount, mount_set_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    if mount == "forward":
        start = site.get("forward_start_joints")
        floor = site.get("forward_floor_z_mm", site.get("floor_z_mm"))
        print(f"mount: forward (hand on the j7 axis), saved to {path}. Teleop, --home, just home and just stop now use the "
              f"forward start pose {start if start else '(NOT SAVED: --to-forward-start or --record-start)'}; no j7 limit; "
              f"flange floor {floor} mm (low camera {LOW_CAMERA_MM:.0f} mm below). Do not use UFactory Studio's Initial "
              "Position with the hand mounted forward: there the flange points at the table.")
    else:
        print(f"mount: down (hand on the 90 deg adapter), saved to {path}. Teleop and every return use the controller's "
              f"initial position with j7 turned by --j7-offset-deg; j7 limit {J7_MIN_DEG:g}; flange floor {site.get('floor_z_mm')} mm.")
    return 0


def record_start(path, mount):
    """--record-start: read (never move) the arm's joints and save them as the forward start pose; the flange must face
    forward (robot +y within 30 deg)."""
    if mount != "forward":
        raise SystemExit("--record-start is for the forward mounting (--set-mount forward first); the down mounting "
                         "starts at the controller's initial position with j7 turned --j7-offset-deg")
    arm = connect_read_only()
    try:
        code, joints = arm.get_servo_angle(is_radian=False)
        code2, tcp = arm.get_position(is_radian=False)
        if code != 0 or code2 != 0:
            raise SystemExit(f"cannot read the arm (codes {code}, {code2})")
        axis = xf.rpy_to_matrix(np.radians([float(v) for v in tcp[3:6]]))[:, 2]
        off = math.degrees(math.acos(max(-1.0, min(1.0, float(axis[1])))))
        if off > 30.0:
            raise SystemExit(f"the flange points {off:.0f} deg away from robot +y (axis {np.round(axis, 2).tolist()}): "
                             "this is not a forward pose; nothing saved")
        joints = [round(float(v), 2) for v in joints[:7]]
        update_site(path, forward_start_joints=joints, forward_start_tcp=[round(float(v), 2) for v in tcp[:6]],
                    forward_start_recorded_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        print(f"forward start pose recorded: joints {joints}, flange {[round(float(v), 1) for v in tcp[:3]]} mm "
              f"({off:.0f} deg from robot +y); saved to {path}")
    finally:
        arm.disconnect()
    return 0


def record_fold(path, mount):
    """--record-fold: read (never move) the arm's joints and save them as the folding pose, with the mounting they were
    taken in. Nothing moves the arm there yet."""
    arm = connect_read_only()
    try:
        code, joints = arm.get_servo_angle(is_radian=False)
        code2, tcp = arm.get_position(is_radian=False)
        if code != 0 or code2 != 0:
            raise SystemExit(f"cannot read the arm (codes {code}, {code2})")
        joints = [round(float(v), 2) for v in joints[:7]]
        update_site(path, fold_joints=joints, fold_tcp=[round(float(v), 2) for v in tcp[:6]], fold_mount=mount,
                    fold_recorded_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        print(f"folding pose recorded ({mount} mounting): joints {joints}, flange "
              f"{[round(float(v), 1) for v in tcp[:3]]} mm, rpy {[round(float(v), 1) for v in tcp[3:6]]} deg; saved to {path}")
    finally:
        arm.disconnect()
    return 0


def forward_transfer(a, path, site, mount, confirm):
    """--to-forward-start (see to_forward_start): the target is the saved forward start pose, else FORWARD_START_DEG;
    the joints reached are saved as the forward start pose when none was saved."""
    if mount == "forward":
        raise SystemExit(f"{path} says the hand is already mounted forward: the arm should be at the forward start "
                         "(just home); this move is for the down mounting with the hand off the arm")
    others = other_arm_jobs()
    if others:
        raise SystemExit(f"not moving: another arm job is running: {others[0][:100]}")
    target = [float(v) for v in site.get("forward_start_joints", FORWARD_START_DEG)]
    arm = connect_read_only()
    try:
        reached, result = to_forward_start(arm, target, float(site.get("floor_z_mm", a.z_min)), confirm,
                                          keep_j7="forward_start_joints" not in site)   # a saved pose includes its j7 (the roll)
        print(result, flush=True)
        if reached is None:
            return 1
        if "forward_start_joints" not in site:
            update_site(path, forward_start_joints=[round(v, 2) for v in reached],
                        forward_start_recorded_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
            print(f"saved as the forward start pose in {path}")
        print("next: mount the hand on the flange facing forward with the low camera down, then run --set-mount forward "
              "(and --record-start if you turn j7 for the palm)", flush=True)
        return 0
    finally:
        arm.disconnect()


def record_floor(path, mount="down"):
    """Read (never move) the arm's TCP and save its height as the teleop floor: jog the arm to the lowest acceptable
    height first (forward mounting: the low camera at the lowest acceptable height). The file also keeps the TCP pose,
    joints and TCP offset of that moment."""
    sys.path.insert(0, XARM_SDK)
    from xarm.wrapper import XArmAPI
    arm = XArmAPI(XARM_IP, is_radian=False)
    try:
        time.sleep(0.8)
        code, tcp = arm.get_position(is_radian=False)
        code2, joints = arm.get_servo_angle(is_radian=False)
        if code != 0 or code2 != 0:
            raise SystemExit(f"cannot read the arm (codes {code}, {code2})")
        k = "forward_floor" if mount == "forward" else "floor"
        update_site(path, **{f"{k}_z_mm": round(float(tcp[2]), 2), f"{k}_recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                             f"{k}_tcp": [round(float(v), 2) for v in tcp[:6]], f"{k}_joints": [round(float(v), 2) for v in joints[:7]],
                             f"{k}_tcp_offset": [float(v) for v in arm.tcp_offset]})
        print(f"{'forward mounting ' if mount == 'forward' else ''}floor recorded: TCP z {tcp[2]:.1f} mm (TCP "
              f"{[round(float(v), 1) for v in tcp[:3]]}, TCP offset {arm.tcp_offset}); saved to {path}; every "
              f"{mount}-mounted teleop run now keeps the TCP at or above it")
    finally:
        arm.disconnect()
    return 0


def limit_rotation(target, start_rpy, max_rad):
    """Scale the tool's rotation back toward its start orientation if it exceeds max_rad."""
    R0 = xf.rpy_to_matrix(start_rpy)
    v = xf.rotvec(xf.rpy_to_matrix(target[3:6]) @ R0.T)
    th = float(np.linalg.norm(v))
    if th <= max_rad:
        return target, False
    out = target.copy()
    out[3:6] = xf.matrix_to_rpy(xf.rotvec_to_matrix(v * (max_rad / th)) @ R0)
    return out, True


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", action="store_true", help="connect to and move the xArm (default: dry run)")
    p.add_argument("--udp", default="127.0.0.1:5560", help="pose datagrams from live_slam.py")
    p.add_argument("--forward", default="+y", choices=sorted(xf.FORWARD_AXES),
                   help="the robot axis the operator faces and pushes along (user's choice 2026-10-23: +y)")
    p.add_argument("--frame", default="glove", choices=("glove", "push"),
                   help="glove: directions from the glove's IMU axes at each engage via the --calibrate mapping (default since "
                        "2026-10-24); push: a levelled heading from a push every session")
    p.add_argument("--hand-directions", action="store_true",
                   help="forward mounting: the glove's forward / up / left drive the hand's own axes as it sits at the start "
                        "(the directions rotated from the level forward hand to the start pose), not the robot's fixed axes")
    p.add_argument("--calibrate", action="store_true", help="measure the glove-IMU-to-robot mapping (no arm) and save it to --mapping")
    p.add_argument("--mapping", type=Path, help="glove mapping file (default: LOG/glove_mapping.json)")
    p.add_argument("--start-tcp", default="320.8,41.3,125.5,3.14159,0,1.5708",
                   help="dry run: the virtual TCP start pose (mm, rad); default the arm's initial pose with j7 turned -90 deg (tool yaw +90), the user's start pose of 2026-10-23")
    p.add_argument("--scale", type=float, default=1.0, help="glove translation -> TCP translation")
    p.add_argument("--rot-scale", type=float, default=1.0, help="glove rotation angle multiplier (0: keep the tool orientation)")
    p.add_argument("--speed", type=float, default=150.0, help="TCP speed limit mm/s (also the per-step translation limit)")
    p.add_argument("--acc", type=float, default=1000.0, help="TCP acceleration mm/s^2")
    p.add_argument("--rot-speed-deg", type=float, default=60.0, help="per-step rotation limit, deg/s")
    p.add_argument("--max-rot-deg", type=float, default=100.0,
                   help="largest tool rotation away from the start orientation (45 until 2026-10-24: too little for a "
                        "90 deg roll of the hand, which the arm itself can make)")
    p.add_argument("--box", default=None,
                   help="workspace, mm relative to the start TCP: x0,x1,y0,y1,z0,z1 (downward the floor is the limit; "
                        f"default per mounting: down {BOX_DEFAULTS['down']}, forward {BOX_DEFAULTS['forward']})")
    p.add_argument("--z-min", type=float, help="absolute TCP floor, mm (default: the floor saved by --record-floor in --site)")
    p.add_argument("--record-floor", action="store_true", help="read the arm's TCP height now (no motion) and save it as the floor")
    p.add_argument("--site", type=Path, help="site file with the floor (default: LOG/arm_site.json)")
    p.add_argument("--j7-offset-deg", type=float, default=-90.0,
                   help="--arm start pose: the initial position with j7 turned by this (the tool's mounting)")
    p.add_argument("--j7-min-deg", type=float, default=J7_MIN_DEG,
                   help=f"j7 lower limit, deg; {J7_MIN_DEG:g} or stricter (higher) only")
    p.add_argument("--no-start-move", action="store_true", help="--arm: start from wherever the arm is")
    p.add_argument("--mount", choices=MOUNTS, help="the hand's mounting; must match the site file's (set with --set-mount; default down)")
    p.add_argument("--set-mount", choices=MOUNTS, help="save which mounting is on the arm in the site file (no motion); after remounting the hand")
    p.add_argument("--record-start", action="store_true", help="forward mounting: read the arm's joints now (no motion) and save them as the forward start pose")
    p.add_argument("--record-fold", action="store_true", help="read the arm's joints now (no motion) and save them as the folding pose")
    p.add_argument("--fold", action="store_true", help="home to the saved folding pose in steps along the joint-space line, Enter before each step")
    p.add_argument("--unfold", action="store_true", help="the folding pose back to home, the same way")
    p.add_argument("--fold-speed", type=float, default=20.0,
                   help=f"joint speed for --fold / --unfold, deg/s (default 20, as --home; at most {FOLD_SPEED_MAX_DEG_S:g})")
    p.add_argument("--fold-steps", type=int, default=1, help="steps for --fold / --unfold: 1 (default) one continuous move, up to 50 with Enter before each")
    p.add_argument("--to-forward-start", action="store_true",
                   help="the one move from the controller's initial position to the forward start pose, with the hand off the arm (asks first)")
    p.add_argument("--home", action="store_true", help="return the arm to the start pose now (no prompt; `just stop` uses it)")
    p.add_argument("--home-check", action="store_true", help="plan the return to the start pose and print it; no motion")
    p.add_argument("--jump-m", type=float, default=0.08, help="SLAM pose jump between frames that disengages")
    p.add_argument("--jump-deg", type=float, default=20.0)
    p.add_argument("--slam-control", default="127.0.0.1:5562",
                   help="live_slam.py's reset address: a jump disengage asks it to reset the map ('' to not ask)")
    p.add_argument("--stale-s", type=float, default=0.3, help="no pose for this long: hold; 1 s: disengage")
    p.add_argument("--heading-file", type=Path, help="reuse a saved operator heading (same SLAM map only)")
    p.add_argument("--log", type=Path, default=Path("teleop_logs"), help="session log directory")
    p.add_argument("--tcp-load", default=None, help="weight_kg,cx,cy,cz of the mounted tool")
    p.add_argument("--speed-cap", type=float, default=250.0, help=argparse.SUPPRESS)
    a = p.parse_args()
    if not 0 < a.speed <= a.speed_cap or a.acc <= 0 or a.scale <= 0 or not 0 <= a.rot_scale <= 1.0:
        p.error(f"need 0 < --speed <= {a.speed_cap}, --acc > 0, --scale > 0, 0 <= --rot-scale <= 1")
    if a.fold and a.unfold:
        p.error("--fold or --unfold, not both")
    if not 0 < a.fold_speed <= FOLD_SPEED_MAX_DEG_S:
        p.error(f"--fold-speed must be above 0 and at most {FOLD_SPEED_MAX_DEG_S:g} deg/s")
    if not 1 <= a.fold_steps <= 50:
        p.error("--fold-steps must be 1 to 50")
    if a.j7_min_deg < J7_MIN_DEG:
        p.error(f"--j7-min-deg can only be stricter than the hard limit {J7_MIN_DEG:g}")

    a.log.mkdir(parents=True, exist_ok=True)
    log_path = a.log / time.strftime("teleop_%Y%m%dT%H%M%SZ.jsonl", time.gmtime())
    log = log_path.open("w", buffering=1)
    write = lambda **kv: log.write(json.dumps(dict(t=time.time(), **kv), default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")
    site_path = a.site or a.log / "arm_site.json"
    if a.set_mount:
        return set_mount(site_path, a.set_mount)
    site = read_site(site_path)
    mount = site.get("mount", "down")
    if a.mount and a.mount != mount:
        raise SystemExit(f"{site_path} says the hand is mounted {mount}, not --mount {a.mount}: after remounting the hand, "
                         f"run --set-mount {a.mount}")
    a.mount = mount
    a.box = a.box or BOX_DEFAULTS[mount]
    box = np.array([float(v) for v in a.box.split(",")]).reshape(3, 2)
    if a.record_floor:
        return record_floor(site_path, mount)
    if a.record_start:
        return record_start(site_path, mount)
    if a.record_fold:
        return record_fold(site_path, mount)
    floor_key = "forward_floor_z_mm" if mount == "forward" and "forward_floor_z_mm" in site else "floor_z_mm"
    if a.z_min is None:
        if floor_key in site:
            a.z_min = float(site[floor_key])
            print(f"floor {a.z_min:.1f} mm from {site_path} (recorded {site.get(floor_key.replace('z_mm', 'recorded_utc'))})", flush=True)
            if mount == "forward" and floor_key == "floor_z_mm":
                print(f"forward mounting: the down mounting's flange floor keeps the low camera ({LOW_CAMERA_MM:.0f} mm below the "
                      f"j7 axis) at {a.z_min - LOW_CAMERA_MM:.0f} mm or higher; --record-floor with the low camera at the "
                      "lowest acceptable height sets the forward floor", flush=True)
        elif a.arm or a.home or a.home_check or a.to_forward_start or a.fold or a.unfold:
            raise SystemExit(f"no floor recorded: jog the arm to the lowest acceptable height and run with --record-floor (or give --z-min)")
        else:
            a.z_min = 125.0
    if a.home or a.home_check:
        return home(a, a.z_min, forward_start(site, site_path) if mount == "forward" else None)
    kb = Keyboard()

    def confirm(text):
        print(text, flush=True)
        while (key := kb.poll()) is None:
            time.sleep(0.01)
        if key == "q":
            raise SystemExit("quit before moving")

    if a.to_forward_start:
        return forward_transfer(a, site_path, site, mount, confirm)
    if a.fold or a.unfold:
        def ask(text):
            print(text, flush=True)
            while (key := kb.poll()) is None:
                time.sleep(0.01)
            return key != "q"
        return fold(a, site, site_path, mount, ask, a.z_min, back=a.unfold)
    rx = PoseReceiver(a.udp)
    mapping_path = a.mapping or a.log / "glove_mapping.json"

    def wait_for_slam():
        print("waiting for SLAM poses with the IMU initialised (live_slam.py) ...", flush=True)
        while True:
            msg = rx.poll()
            if msg and msg.get("valid") and msg.get("imu"):
                return msg
            if kb.poll() == "q":
                raise KeyboardInterrupt
            time.sleep(0.01)

    if a.calibrate:
        if a.arm:
            p.error("--calibrate does not use the arm: drop --arm")
        write(kind="start", args=vars(a), mode="calibrate")
        try:
            return calibrate_glove(a, rx, kb, write, wait_for_slam, mapping_path)
        except KeyboardInterrupt:
            print("calibration abandoned"); return 1
    M = None
    if a.frame == "glove":
        if not mapping_path.is_file():
            raise SystemExit(f"no glove mapping at {mapping_path}: run with --calibrate first (or use --frame push)")
        saved = json.loads(mapping_path.read_text())
        if saved.get("robot_forward") != a.forward:
            raise SystemExit(f"{mapping_path} maps the glove to the robot's {saved.get('robot_forward')}, not --forward {a.forward}: calibrate again")
        M = np.asarray(saved["M"], dtype=float)
        print(f"glove axes from {mapping_path} ({saved.get('created_utc')}): forward = IMU {saved['forward_axis']} -> robot "
              f"{a.forward}, up = IMU {saved['up_axis']} -> robot +z", flush=True)
    if a.arm:
        arm = XArm(XARM_IP, [float(v) for v in a.tcp_load.split(",")] if a.tcp_load else None)
        arm.j7_min = a.j7_min_deg if mount == "down" else -math.inf    # forward: no j7 limit; the guard holds only on no IK
        if not a.no_start_move:
            if mount == "down":
                arm.go_to_start(a.j7_offset_deg, confirm)
            else:
                arm.go_to_joints(forward_start(site, site_path), confirm, "FORWARD START POSE (saved in the site file)",
                                 "the forward start pose", "jog it there (never via UFactory Studio's Initial Position with "
                                 "the hand mounted forward) or run --record-start where it is")
        joints = arm.joints_deg()
        if mount == "down":
            if j7_past_limit(joints, arm.j7_min, J7_PLAN_MARGIN_DEG):
                arm.stop("j7 at the limit before teleop")
                raise SystemExit(f"j7 is at {joints[6]:.1f} deg, at or past the limit {arm.j7_min:g}: bring it back first "
                                 "(drop --no-start-move to use the start move)")
            print(f"mount down: j7 limit {arm.j7_min:g} deg, j7 now {joints[6]:.1f} deg", flush=True)
        else:
            print(f"mount forward: hand on the j7 axis, no j7 limit; j7 now {joints[6]:.1f} deg", flush=True)
            model_ik(arm.position(), joints)                      # load the model now, not at the first refusal
        arm.go_online()
    else:
        if mount == "forward" and a.start_tcp == p.get_default("start_tcp"):
            a.start_tcp = FORWARD_DRY_START_TCP
        arm = DryArm([float(v) for v in a.start_tcp.split(",")])
    start_tcp = arm.position()
    lo, hi = start_tcp[:3] + box[:, 0], start_tcp[:3] + box[:, 1]
    lo[2] = max(lo[2], a.z_min)
    if start_tcp[2] < a.z_min - 1.0:                      # the box clamp would lift the arm the moment it engages
        arm.stop("start pose below --z-min")
        raise SystemExit(f"the TCP starts at z {start_tcp[2]:.1f} mm, below the floor --z-min {a.z_min:.1f} mm: move it up first")
    write(kind="start", args=vars(a), start_tcp=start_tcp, box_lo=lo, box_hi=hi, mode="arm" if a.arm else "dry", mount=mount)
    print(f"{'ARM' if a.arm else 'DRY RUN'}: start TCP {np.round(start_tcp, 3).tolist()}; workspace {lo.round(0).tolist()}..{hi.round(0).tolist()} mm; "
          f"log {log_path}")

    try:
        msg = wait_for_slam()
        print(f"SLAM ready: map {msg['map']}, age {msg.get('age_ms')} ms", flush=True)
        # ---------------- operator frame
        heading = np.array([1.0, 0.0, 0.0]) if a.frame == "glove" else None     # glove: the frame comes at each engage
        if heading is None and a.heading_file and a.heading_file.is_file():
            saved = json.loads(a.heading_file.read_text())
            if saved.get("map") == msg["map"]:
                heading = np.asarray(saved["heading_W"])
                print(f"operator heading from {a.heading_file}")
            else:
                print(f"{a.heading_file} was for SLAM map {saved.get('map')}, now {msg['map']}: calibrate again")
        while heading is None:
            print(f"CALIBRATE: face the robot's {a.forward}, hold the glove still and press Enter", flush=True)
            while (key := kb.poll()) is None:
                rx.poll(); time.sleep(0.01)
            if key == "q":
                raise KeyboardInterrupt
            path, t_end = [], None
            print(f"now push the glove ~20 cm straight along the robot's {a.forward}, hold it still, press Enter", flush=True)
            while True:
                m = rx.poll()
                if m and m.get("valid"):
                    path.append(m["p"])
                if (key := kb.poll()) is not None:
                    break
                time.sleep(0.005)
            if key == "q":
                raise KeyboardInterrupt
            try:
                heading, report = xf.push_heading(path)
                write(kind="heading", heading_W=heading, report=report, map=rx.latest["map"])
                saved_to = a.log / "heading.json"
                saved_to.write_text(json.dumps(dict(heading_W=heading.tolist(), map=rx.latest["map"], report=report)) + "\n")
                print(f"operator frame set: push {report}; saved to {saved_to}")
            except ValueError as exc:
                print(f"push rejected: {exc}; try again")
        R_dir = np.eye(3)
        if a.hand_directions:
            if mount != "forward":
                raise SystemExit("--hand-directions is for the forward mounting")
            R_dir = xf.hand_directions_rotation(start_tcp[3:6], a.forward)
            names = dict(forward=R_dir @ np.array(xf.FORWARD_AXES[a.forward]), up=R_dir @ xf.UP)
            print(f"hand directions: the start hand is {math.degrees(xf.rotation_angle(R_dir)):.0f} deg from the level "
                  f"forward hand; glove forward -> robot {np.round(names['forward'], 2).tolist()}, glove up -> robot "
                  f"{np.round(names['up'], 2).tolist()}", flush=True)
            write(kind="hand_directions", R=R_dir, start_tcp=start_tcp)
        mapping = xf.ClutchMapping(np.eye(3), a.scale, a.rot_scale, R_dir @ M) if a.frame == "glove" else \
            xf.ClutchMapping(xf.operator_frame(heading), a.scale, a.rot_scale, R_dir @ xf.base_from_operator(a.forward))
        print("ready: Enter engages / disengages, q + Enter quits", flush=True)

        engaged_map = engaged_rev = None
        last_msg, last_T, command = None, None, start_tcp.copy()
        last_target = None                                        # the mapping's target before limits and clamping
        rot_held = False                                          # the rotation cap is holding the tool back
        j7_state, j7_note = None, StateNote()                     # the j7 guard's state; its printed line
        engaged_resets = seen_resets = None                       # live SLAM map resets (the datagrams' count)
        slam_out = False                                          # a reset happened and SLAM is not back yet
        control = None
        if a.slam_control:
            host, port = a.slam_control.rsplit(":", 1)
            control = (host, int(port)), socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        last_t = time.monotonic()
        while True:
            key = kb.poll()
            if key == "q":
                break
            problem = arm.check()
            if problem:
                raise RuntimeError(problem)
            msg = rx.poll()
            now = time.monotonic()
            if msg is not None:
                resets = msg.get("resets", 0)
                if seen_resets is not None and resets != seen_resets:
                    slam_out = True
                    print("SLAM map reset: the arm holds; wait for 'SLAM back', then Enter", flush=True)
                    write(kind="slam_reset", resets=resets)
                seen_resets = resets
                if slam_out and msg.get("valid") and msg.get("imu") and msg.get("state") == 2 and not mapping.engaged:
                    slam_out = False
                    print("SLAM back: Enter engages", flush=True)
                    write(kind="slam_back", resets=resets)
            stale = rx.received_at is None or now - rx.received_at > a.stale_s
            if key == "":                                         # Enter alone toggles
                if mapping.engaged:
                    mapping.disengage(); print("disengaged: robot holds", flush=True); write(kind="disengage", reason="operator")
                elif slam_out:
                    print("cannot engage: SLAM is restarting after a map reset; wait for 'SLAM back'", flush=True)
                elif stale or not (rx.latest and rx.latest.get("valid") and rx.latest.get("imu")):
                    print("cannot engage: no current SLAM pose", flush=True)
                elif a.frame == "glove" and imu_matrix(rx.latest) is None:
                    print("cannot engage: the SLAM stream has no glove IMU orientation (qi)", flush=True)
                else:
                    command = arm.position()
                    mapping.engage(pose_matrix(rx.latest), command, R_WO=imu_matrix(rx.latest) if a.frame == "glove" else None)
                    last_target = command.copy()
                    engaged_map, engaged_rev = rx.latest["map"], rx.latest["rev"]
                    engaged_resets = rx.latest.get("resets", 0)
                    last_T = pose_matrix(rx.latest)
                    print(f"ENGAGED at TCP {np.round(command, 1).tolist()}", flush=True)
                    write(kind="engage", tcp=command, slam=rx.latest)
            if mapping.engaged and stale and now - rx.received_at > 1.0:
                mapping.disengage(); print("disengaged: no SLAM pose for 1 s", flush=True); write(kind="disengage", reason="stale")
            if msg is None or not mapping.engaged:
                last_msg = msg or last_msg
                time.sleep(0.002)
                continue
            reason = None
            jumped = False
            if msg.get("resets", 0) != engaged_resets:
                reason = "SLAM map reset"
            elif not (msg.get("valid") and msg.get("imu") and msg.get("state") == 2):
                reason = f"SLAM not tracking (state {msg.get('state')}, valid {msg.get('valid')})"
            elif msg["map"] != engaged_map:
                reason = f"SLAM switched to map {msg['map']}"
            else:
                T = pose_matrix(msg)
                jump = float(np.linalg.norm(T[:3, 3] - last_T[:3, 3]))
                turn = math.degrees(xf.rotation_angle(T[:3, :3] @ last_T[:3, :3].T))
                if msg["rev"] != engaged_rev:
                    # The whole map was corrected (loop closure, global BA, an inertial init step; not the local BA
                    # after each keyframe): re-anchor so the target carries on from the last one, which keeps the robot
                    # still and any step-limited lag; only this frame's own glove motion is dropped.
                    mapping.engage(T, last_target)
                    engaged_rev = msg["rev"]
                    write(kind="reanchor", rev=msg["rev"], jump_m=jump)
                    print(f"map re-optimised (rev {msg['rev']}): re-anchored", flush=True)
                elif jump > a.jump_m or turn > a.jump_deg:
                    reason = f"SLAM pose jumped {jump * 100:.1f} cm / {turn:.1f} deg in one frame"
                    jumped = True
                last_T = T
            if reason:
                mapping.disengage(); print(f"disengaged: {reason}; robot holds", flush=True); write(kind="disengage", reason=reason)
                if jumped and control:
                    control[1].sendto(f"reset teleop {reason}".encode(), control[0])
                    print("asked live SLAM to reset its map", flush=True)
                continue
            dt = max(1e-3, now - last_t); last_t = now
            last_target = mapping.target(T)
            target = last_target.copy()
            target, rot_limited = limit_rotation(target, start_tcp[3:6], math.radians(a.max_rot_deg))
            if rot_limited and not rot_held:
                print(f"rotation held at {a.max_rot_deg:g} deg from the start pose (--max-rot-deg): turn back to free it",
                      flush=True)
            rot_held = rot_limited
            limits = [("floor" if k == 2 else f"-{'xy'[k]} edge") for k in range(3) if target[k] < lo[k]] + \
                     [("top" if k == 2 else f"+{'xy'[k]} edge") for k in range(3) if target[k] > hi[k]]
            target[:3], clamped = xf.clamp_to_box(target[:3], lo, hi)
            step, step_limited = xf.limit_step(command, target, a.speed * max(dt, 0.05), math.radians(a.rot_speed_deg) * max(dt, 0.05))
            j7_pred = q_pred = joints = None
            if a.arm:
                joints = arm.joints_deg()                         # reported (the SDK's report stream, 0.2 s)
                src = {"src": "controller"}
                predict = arm.predict if mount == "down" else with_model_ik(arm.predict, joints, src)
                guarded, state, q_pred = j7_guard(step, command, predict, arm.j7_min)
                j7_pred = None if q_pred is None else float(q_pred[6])
                if state != j7_state:
                    write(kind="j7_limit", state=state, j7_pred=j7_pred, pred=q_pred, joints=joints)
                j7_state = state
                j7_note.update(state, j7_message(state, q_pred, arm.j7_min, j7_note.shown), now)
                if guarded is None:                               # hold: the controller keeps the last command
                    write(kind="hold", reason=state, slam_t_ns=msg["t_ns"], step=step, pred=q_pred, joints=joints,
                          ik_code=getattr(arm, "ik_code", None))
                    continue
                step = guarded
            arm.move(step, a.speed, a.acc)
            command = step
            write(kind="cmd", slam_t_ns=msg["t_ns"], age_ms=msg.get("age_ms"), target=target, command=step, actual=arm.actual(),
                  clamped=clamped, limits=limits, step_limited=step_limited, rot_limited=rot_limited, j7_pred=j7_pred,
                  j7_held=j7_state is not None, pred=q_pred, joints=joints, pred_src=src["src"] if a.arm else None,
                  ik_code=getattr(arm, "ik_code", None) if a.arm else None)
            if not a.arm and rx.count % 15 == 0:
                print(f"target {np.round(step, 1).tolist()}{' (at ' + ', '.join(limits) + ')' if limits else ''}"
                      f"{' (speed-limited)' if step_limited else ''}{' (rotation-limited)' if rot_limited else ''}", flush=True)
    except KeyboardInterrupt:
        arm.stop("operator interrupt"); write(kind="stop", reason="operator interrupt"); return 0
    except Exception as exc:
        arm.stop(f"{type(exc).__name__}: {exc}"); write(kind="stop", reason=str(exc)); raise
    arm.stop("operator quit"); write(kind="stop", reason="operator quit")
    return 0


if __name__ == "__main__":
    sys.exit(main())
