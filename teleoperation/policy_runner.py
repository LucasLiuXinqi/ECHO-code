#!/usr/bin/env python3
"""Run a trained policy, or replay a glove demo's labels, on the xArm and the robot hand.
SHADOW MODE unless --arm / --hand: everything is computed and logged, nothing moves.

usage (the workstation; the arm teleop, the hand teleop and live SLAM stopped):
  python3 policy_runner.py --replay EPISODE --time-scale 0.5             # shadow: reads arm and hand, logs targets
  python3 policy_runner.py --replay EPISODE --time-scale 0.5 --arm       # part 25 step 5: the demo's labels on the arm
  python3 policy_runner.py --replay EPISODE --time-scale 0.5 --arm --hand
  python3 policy_runner.py --replay EPISODE --time-scale 0.5 --arm --hand --step-s 1   # Enter plays 1 s, then holds
  python3 policy_runner.py --policy RUN                  # shadow: the policy on live robot images
  python3 policy_runner.py --policy RUN --arm --hand     # closed loop

What the policy sees is built as in training (learning/runner_core.py): the robot fisheye's views at 640 x 400, the
robot crop from
calibration/config/hand_frames.yaml, 224 px, RGB; the state is the readback travel and the view0 fisheye pose one
stride ago in the current fisheye frame, from the xArm's TCP and the robot's TCP-to-fisheye transform. A chunk comes
back as fisheye poses relative to the observation, timed from the frame's stamp; the runner follows it by time and asks
for the next chunk --replan-s before it ends. A replay anchors the episode's first fisheye pose at the robot's current
one and follows the demo's relative motion at --time-scale; once it has finished it cannot be engaged again in the
same run (the arm is no longer at the start pose).

Keys: Enter engages / disengages, q + Enter quits. Arm (mode 7, as the arm teleop; teleoperation/xarm_slam_teleop.py):
start pose by absolute joints after a confirmation (the down mounting's initial position with j7 turned, or the
forward mounting's saved start joints), another arm job refuses the start, targets clamped to the box around the start
TCP and the floor, the tool's turn from the start orientation capped at --max-rot-deg, steps limited to --speed and
--rot-speed-deg, the j7 guard on the down mounting, a controller error or mode change stops the arm. Hand: targets in
glove travel through the teleop's direction lookups, the stall guard and the temperature watchdog of
teleoperation/teleop_glove.py. A camera frame older than --stale-s holds the arm (policy mode); after 1 s it disengages.
--arm is refused with an unmeasured TCP-to-fisheye transform or a controller TCP offset other than the one the
transform assumes.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data_collection"))

import xarm_frames as xf  # noqa: E402
import xarm_slam_teleop as tele  # noqa: E402
from learning import frames as hand_frames  # noqa: E402
from learning.runner_core import (  # noqa: E402
    JOINTS, PoseHistory, ReadbackTravel, chunk_plan, fisheye_from_tcp, observation_images, policy_state, replay_plan,
    StepClock, split_views, stored_state, tcp_from_fisheye, tcp_matrix,
)
from learning.poses import rotation_angle_deg  # noqa: E402

DEFAULT_SITE = Path(os.environ.get("ECHO_ARM_SITE", "teleop_logs/arm_site.json"))
DEFAULT_UMI = Path("/dev/v4l/by-id/usb-USB_Camera_USB_Camera_01.00.00-video-index0")
DISENGAGE_STALE_S = 1.0


# --------------------------------------------------------------------------- camera

class FisheyeReader(threading.Thread):
    """The robot fisheye through the capture helper; keeps the latest packed frame (host time, JPEG bytes). With
    `record`, every frame is also written as received (packed 2560 x 800 JPEG) to record/frames/SEQUENCE.jpg and
    listed in record/frames.csv (t_frame_host_ns, sequence, file), in this reader's thread."""

    def __init__(self, device: Path, helper: Path, record: Path | None = None):
        super().__init__(daemon=True, name="fisheye")
        from capture_sources import unpack_umi_header
        self.unpack = unpack_umi_header
        self.process = subprocess.Popen([str(helper), str(device), "2560", "800", "25"], stdout=subprocess.PIPE,
                                        stderr=subprocess.DEVNULL)
        self.lock = threading.Lock()
        self.latest = None                     # (t_host_ns, sequence, jpeg)
        self.frames = 0
        self.error = None
        self.record, self.index = record, None
        if record is not None:
            (record / "frames").mkdir(parents=True, exist_ok=True)
            self.index = (record / "frames.csv").open("w", buffering=1)
            self.index.write("t_frame_host_ns,sequence,file\n")

    def run(self):
        try:
            while True:
                header = self.process.stdout.read(52)
                if len(header) != 52:
                    raise RuntimeError("the fisheye helper stopped sending frames")
                info = self.unpack(header)
                payload = self.process.stdout.read(info["size"])
                monotonic = info["flags"] & 0xE000 == 0x2000
                t_frame = info["source_ns"] if monotonic else info["receive_ns"]
                with self.lock:
                    self.latest = (t_frame, info["sequence"], payload)
                    self.frames += 1
                if self.index is not None:
                    name = f"frames/{info['sequence']:07d}.jpg"
                    (self.record / name).write_bytes(payload)
                    self.index.write(f"{t_frame},{info['sequence']},{name}\n")
        except Exception as exc:               # noqa: BLE001 -- reported by the main loop through `error`
            self.error = f"{type(exc).__name__}: {exc}"

    def frame(self):
        with self.lock:
            return self.latest

    def close(self):
        self.process.terminate()
        try:
            self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.process.kill()
        if self.index is not None:
            self.index.close()


# --------------------------------------------------------------------------- policy

class PolicyWorker(threading.Thread):
    """LeRobot policy (a learning/train.py checkpoint) in a thread: submit an observation, collect a Plan later."""

    def __init__(self, run: Path, checkpoint: str, device: str, task: str):
        super().__init__(daemon=True, name="policy")
        import torch
        from lerobot.policies import make_pre_post_processors
        from lerobot.policies.factory import get_policy_class
        from learning.representation import Representation
        ckpt = (Path(run) / "checkpoints" / checkpoint / "pretrained_model").resolve()
        self.ckpt = ckpt
        self.rep = Representation.from_dict(json.loads((ckpt / "echo_representation.json").read_text()))
        if len(self.rep.obs_indices) != 1:
            raise SystemExit("this runner feeds one observation step (ACT); the checkpoint wants "
                             f"{len(self.rep.obs_indices)}")
        config = json.loads((ckpt / "config.json").read_text())
        self.views = [k.rsplit(".", 1)[1] for k in config.get("input_features", {}) if k.startswith("observation.images.")]
        if not self.views:
            raise SystemExit(f"{ckpt}: no camera inputs in its config")
        self.torch, self.task, self.device = torch, task, device
        self.policy = get_policy_class(config["type"]).from_pretrained(str(ckpt))
        self.policy.to(device).eval()
        self.pre, self.post = make_pre_post_processors(policy_cfg=self.policy.config, pretrained_path=str(ckpt))
        self.requests: queue.Queue = queue.Queue(maxsize=1)
        self.results: queue.Queue = queue.Queue()
        self.busy = False

    def infer(self, images: dict, state: np.ndarray) -> np.ndarray:
        torch = self.torch
        batch = {"observation.state": torch.from_numpy(np.asarray(state, np.float32))[None], "task": [self.task]}
        for v, rgb in images.items():
            batch[f"observation.images.{v}"] = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255)[None]
        if hasattr(self.policy, "reset"):
            self.policy.reset()                 # a fresh chunk from this observation, no queued actions
        with torch.no_grad():
            chunk = self.policy.predict_action_chunk(self.pre(batch))
        return np.asarray(self.post(chunk).detach().cpu().numpy()[0], float)

    def submit(self, obs: dict) -> bool:
        if self.busy:
            return False
        self.busy = True
        self.requests.put(obs)
        return True

    def run(self):
        while True:
            obs = self.requests.get()
            t0 = time.monotonic()
            try:
                actions = self.infer(obs["images"], obs["policy_state"])
                plan = chunk_plan(self.rep, obs["t_obs_ns"], obs["stored_state"], actions)
                self.results.put(dict(plan=plan, actions=actions, ms=(time.monotonic() - t0) * 1000, t_obs_ns=obs["t_obs_ns"]))
            except Exception as exc:            # noqa: BLE001 -- the main loop stops on it
                self.results.put(dict(error=f"{type(exc).__name__}: {exc}"))
            finally:
                self.busy = False


# --------------------------------------------------------------------------- hand

class RobotHand:
    """The robot hand's five servos: positions every tick (as glove travel) and, with `move`, targets in glove travel
    through the teleop's lookups, stall guards and watchdog (teleop_glove.py's settings). Without `move` nothing is
    written to the bus: positions and temperatures are only read."""

    def __init__(self, move: bool, rate: float):
        import teleop_glove as tg
        from echo.config import load_yaml
        from echo.controller import HandController, parse_motors
        from echo.motorbus import HLSBus
        from echo.motorconfig import load_motor_config, resolve_baud, resolve_port
        self.tg, self.move = tg, move
        cfg, _ = load_motor_config()
        self.motors = [m for m in parse_motors(cfg) if m.name in JOINTS]
        if {m.name for m in self.motors} != set(JOINTS):
            raise SystemExit(f"motor config lacks {sorted(set(JOINTS) - {m.name for m in self.motors})}")
        self.lookups, curves = {}, {}
        for m in self.motors:
            m.enabled = True                    # runtime only, as teleop_glove.py
            m.speed, m.acc, m.max_step_counts = (1000, 200, 60) if m.name.endswith("_tip") else (240, 200, 60)
            if m.model.upper().startswith("STS"):
                m.speed = round(m.max_step_counts * rate)
            if m.name in ("index_main", "ring_main"):
                folder = ROOT / "calibration" / "output" / f"{m.name}_lookup"
                meta = load_yaml(folder / f"{m.name}_metadata.yaml")["endpoints"]
                if (meta["motor_open_command"], meta["motor_close_command"]) != (m.motor_open_position, m.motor_closed_position):
                    raise SystemExit(f"{m.name}: lookup is stale against motors.yaml; repeat the sweep")
                lk = tg.Lookup(folder / f"{m.name}_lookup_table.csv")
                self.lookups[m.name] = lk
                curves[m.name] = {d: (np.array([p for _, p in c]), np.array([q for q, _ in c])) for d, c in lk.curves.items()}
        self.readback = ReadbackTravel({m.name: (m.motor_open_position, m.motor_closed_position) for m in self.motors}, curves)
        self.bus = HLSBus(resolve_port(cfg), resolve_baud(cfg))
        self.watchdog = tg.Watchdog(self.bus, self.motors)
        self.counts = {m.name: None for m in self.motors}
        first = self.read()
        if any(v is None for v in first.values()):
            raise SystemExit(f"could not read every hand servo: {first}")
        self.read_dirs = {m.name: tg.Direction(self.readback.travel(m.name, first[m.name])) for m in self.motors}
        self.cmd_dirs = {n: tg.Direction(self.readback.travel(n, first[n])) for n in self.lookups}
        self.hand, self.guards, self.last_targets = None, {}, dict(first)
        if move:
            self.hand = HandController(self.motors, self.bus, disable_torque_on_disarm=True, apply_runtime_tuning=True,
                                       allow_start_outside_limits=True)
            self.hand.open()
            for m in self.motors:               # stale goals replaced with torque off, then armed where they are
                self.bus.enable_torque(m.servo_id, False)
                position = tg.startup_target(m, self.bus.read_position(m.servo_id))
                self.bus.write_position(m.servo_id, position, speed=m.speed, acc=m.acc, torque=m.current_limit, limit=m.limit)
                self.last_targets[m.name] = position
            self.hand.arm()
            self.guards = {m.name: tg.StallGuard() for m in self.motors}

    def read(self) -> dict:
        name, present = self.watchdog.poll()
        fresh = {name: present}
        fresh.update(self.tg.read_other_positions(self.bus, self.motors, name, self.watchdog.present))
        for n, v in fresh.items():
            if v is not None:
                self.counts[n] = v
        return dict(self.counts)

    def effort(self) -> dict:
        """Per servo, the latest read (each servo is read every fifth tick): the current register (labelled mA; the
        scale is unverified on these servos, as is the cap's), load (sign decoding known wrong), temperature,
        position and the target sent (counts), how far the servo is short of that target (err, counts, in the
        closing sense when known) and whether the stall guard holds it at a contact (+25 counts preload). Pressing
        shows as contact with a steady err and a high current; holding a grasp is the same with a moderate current."""
        w, out = self.watchdog, {}
        for m in self.motors:
            target = self.hand.states[m.name].commanded_target if self.hand is not None else None
            pos = self.counts.get(m.name)
            err = None
            if target is not None and pos is not None:
                err = (target - pos) * (1 if m.motor_closed_position >= m.motor_open_position else -1)
            guard = self.guards.get(m.name)
            out[m.name] = dict(ma=w.current_ma.get(m.name), load=w.load.get(m.name), temp=w.temperature.get(m.name),
                               pos=pos, target=target, err=err, contact=bool(guard is not None and guard.contact is not None),
                               cap=m.current_limit)
        return out

    def travel(self) -> np.ndarray:
        """The last positions as glove travel; a main joint's curve follows its own measured motion."""
        q = []
        for n in JOINTS:
            p = self.readback.travel(n, self.counts[n])
            curve = self.read_dirs[n].update(p) if n in self.lookups else None
            q.append(self.readback.travel(n, self.counts[n], curve))
        return np.array(q)

    def targets_for(self, q_target: np.ndarray) -> dict:
        """Motor counts for glove-travel targets (teleop_glove.py's mapping)."""
        out = {}
        for m, q in zip(sorted(self.motors, key=lambda m: JOINTS.index(m.name)), q_target):
            q = float(np.clip(q, 0, 1))
            p = self.lookups[m.name].fraction(q, self.cmd_dirs[m.name].update(q)) if m.name in self.lookups else q
            out[m.name] = round(m.motor_open_position + p * (m.motor_closed_position - m.motor_open_position))
        return out

    def command(self, q_target: np.ndarray, now: float) -> dict:
        targets = self.targets_for(q_target)
        if not self.move:
            return targets
        for n, guard in self.guards.items():
            guard.observe(now, self.counts[n], self.hand.states[n].commanded_target)
            targets[n] = guard.target(targets[n])
        self.hand.set_motor_targets(targets)
        self.hand.update()
        if any(s.last_error for s in self.hand.states.values()):
            raise RuntimeError("hand motor command failed")
        self.last_targets.update(targets)
        return targets

    def close(self):
        if self.hand is not None:
            self.hand.close()                   # disarm releases torque
        self.bus.close()


class TargetHand:
    """No hand bus (--no-hand-read): the joints the policy sees are the last commanded targets."""

    def __init__(self):
        self.q = np.zeros(5)

    def read(self):
        return {}

    def effort(self):
        return {}

    def travel(self):
        return self.q.copy()

    def command(self, q_target, now):
        self.q = np.clip(np.asarray(q_target, float), 0, 1)
        return {}

    def close(self):
        pass


# --------------------------------------------------------------------------- arm

class ReadOnlyArm:
    """The xArm's TCP from its report stream; never changes the controller's mode or state (shadow mode)."""

    def __init__(self, ip):
        sys.path.insert(0, tele.XARM_SDK)
        from xarm.wrapper import XArmAPI
        self.arm = XArmAPI(ip, is_radian=True)
        time.sleep(0.8)
        if not self.arm.connected:
            raise SystemExit("not connected to the xArm (shadow mode reads it; --no-arm-read runs without it)")

    def position(self):
        code, pose = self.arm.get_position(is_radian=True)
        if code != 0:
            raise RuntimeError(f"get_position code {code}")
        return np.asarray(pose[:6], float)

    def joints_deg(self):
        """The arm's joints from its report stream (deg; no request)."""
        return [math.degrees(float(v)) for v in self.arm.angles[:7]]

    def check(self):
        return None

    def stop(self, reason):
        print(f"(shadow) end: {reason}")
        self.arm.disconnect()


def default_log_dir() -> Path:
    """Replay logs and robot fisheye frames are large: point $ECHO_POLICY_LOGS at a disk with room."""
    return Path(os.environ.get("ECHO_POLICY_LOGS", "policy_logs"))


def tcp_offset_matches(offset, expected_mm_deg, radians: bool) -> tuple[bool, list]:
    """The controller's TCP offset (xArm SDK `tcp_offset`, angles in rad when the API was opened with is_radian) against
    the one hand_frames.yaml's robot transform assumes, to 1 mm and 0.5 deg. A unit mix-up fails it, so the arm does
    not move."""
    offset = [float(v) for v in offset[:6]]
    if radians:
        offset = offset[:3] + [math.degrees(v) for v in offset[3:]]
    ok = all(abs(a - b) <= 1.0 for a, b in zip(offset[:3], expected_mm_deg[:3])) and \
        all(abs((a - b + 180) % 360 - 180) <= 0.5 for a, b in zip(offset[3:], expected_mm_deg[3:]))
    return ok, offset


# --------------------------------------------------------------------------- main

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--policy", type=Path, help="a learning/train.py run folder")
    src.add_argument("--replay", type=Path, help="an aligned episode (learning/build_episode.py output)")
    p.add_argument("--checkpoint", default="last")
    p.add_argument("--device", default="cuda")
    p.add_argument("--task", default="pick up the bottle and place it in the bin")
    p.add_argument("--time-scale", type=float, default=0.5, help="replay speed, at most 1 (default half speed)")
    p.add_argument("--record-fisheye", action="store_true", help="save every robot fisheye frame (with its host time) "
                   "next to the log, policy_STAMP_fisheye/: for comparing the robot's view with the glove's")
    p.add_argument("--step-s", type=float, help="replay in steps of this many demo seconds: each Enter plays the next "
                   "step and the arm holds at its end; Enter while a step plays pauses it, the next Enter resumes it")
    p.add_argument("--arm", action="store_true", help="move the xArm (default: shadow, nothing moves)")
    p.add_argument("--hand", action="store_true", help="move the robot hand (default: shadow, its servos are only read)")
    p.add_argument("--no-arm-read", action="store_true", help="shadow without the xArm: a virtual arm at --dry-start-tcp")
    p.add_argument("--dry-start-tcp", default=tele.FORWARD_DRY_START_TCP)
    p.add_argument("--no-hand-read", action="store_true", help="shadow without the hand bus: joints = last targets")
    p.add_argument("--umi-device", type=Path, default=DEFAULT_UMI, help="the robot fisheye")
    p.add_argument("--umi-helper", type=Path, default=ROOT / "data_collection" / "build" / "umi_capture")
    p.add_argument("--frames", type=Path, help="default calibration/config/hand_frames.yaml")
    p.add_argument("--allow-unmeasured-frames", action="store_true", help="shadow only: an unmeasured robot transform")
    p.add_argument("--site", type=Path, default=DEFAULT_SITE, help="the arm teleop's site file (mounting, floor, start)")
    p.add_argument("--speed", type=float, default=100.0, help="TCP speed limit mm/s (also the per-step limit)")
    p.add_argument("--acc", type=float, default=500.0)
    p.add_argument("--rot-speed-deg", type=float, default=45.0)
    p.add_argument("--max-rot-deg", type=float, default=60.0, help="largest tool turn away from the start orientation")
    p.add_argument("--box", help="x0,x1,y0,y1,z0,z1 mm around the start TCP (default: the teleop's per mounting)")
    p.add_argument("--z-min", type=float, help="TCP floor, mm (default: the site file's)")
    p.add_argument("--j7-offset-deg", type=float, default=-90.0, help="down mounting: the start pose's j7 turn")
    p.add_argument("--tcp-load", help="weight_kg,cx,cy,cz of the mounted hand")
    p.add_argument("--joint-offsets", help="compensate the arm's joint zero offsets (deg): 7 values or jN=deg pairs, "
                   "e.g. j4=3.3 (the xArm's J4, 2026-11-24); targets are true flange poses, each sent as the pose the "
                   "controller needs (teleoperation/joint_offsets.py). Needs the arm's joints (not --no-arm-read)")
    p.add_argument("--rate", type=float, default=50.0)
    p.add_argument("--stale-s", type=float, default=0.3)
    p.add_argument("--replan-s", type=float, default=0.25, help="ask for the next chunk when this much is left")
    p.add_argument("--lead-s", type=float, default=0.0, help="follow the plan this far ahead (latency compensation)")
    p.add_argument("--log", type=Path, default=default_log_dir(),
                   help="log folder (default: $ECHO_POLICY_LOGS, else ./policy_logs)")
    a = p.parse_args(argv)
    if not 0 < a.speed <= 150 or not 0 < a.time_scale <= 1 or not 1 <= a.rate <= 100:
        p.error("need 0 < --speed <= 150 mm/s, 0 < --time-scale <= 1, 1 <= --rate <= 100")
    if (a.arm or a.hand) and a.allow_unmeasured_frames:
        p.error("--allow-unmeasured-frames is for shadow runs only: never with --arm or --hand")
    if a.step_s is not None and (a.policy or not a.step_s > 0):
        p.error("--step-s is for --replay only, and must be > 0")

    site = tele.read_site(a.site)
    mount = site.get("mount", "down")
    cfg = hand_frames.load(a.frames)
    T_tf, tf_info = hand_frames.robot_tcp_to_fisheye(cfg, mount, allow_unmeasured=a.allow_unmeasured_frames)
    crops = hand_frames.crops(cfg, "robot")
    a.log.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    log_path = a.log / f"policy_{stamp}.jsonl"
    obs_dir = a.log / f"policy_{stamp}_obs"
    log = log_path.open("w", buffering=1)
    write = lambda **kv: log.write(json.dumps(dict(t_ns=time.monotonic_ns(), **kv), default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")

    # Source of targets.
    worker = steps = None
    if a.policy:
        worker = PolicyWorker(a.policy, a.checkpoint, a.device, a.task)
        worker.start()
        views = worker.views
        print(f"policy {worker.ckpt}: views {views}, chunk {len(worker.rep.action_indices)} x stride {worker.rep.stride} "
              f"at {worker.rep.fps} fps", flush=True)
    else:
        from learning.episode import load_episode
        ep_meta, steps = load_episode(a.replay)
        views = ep_meta["views"]
        print(f"replay {a.replay}: {len(steps['valid'])} steps, {ep_meta.get('session')} demo {ep_meta.get('demo')}, "
              f"x{a.time_scale:g} speed", flush=True)
    write(kind="start", args=vars(a), mount=mount, tcp_to_fisheye=tf_info, crops=crops, views=views,
          policy=str(worker.ckpt) if worker else None, replay=str(a.replay) if a.replay else None)

    hand = arm = camera = None
    try:
        # Hand.
        hand = TargetHand() if a.no_hand_read else RobotHand(move=a.hand, rate=a.rate)
        print(f"hand: {'MOVES' if a.hand else 'read only' if not a.no_hand_read else 'none (joints = targets)'}", flush=True)
        # Arm.
        kb = tele.Keyboard()

        def confirm(text):
            print(text, flush=True)
            while (key := kb.poll()) is None:
                time.sleep(0.01)
            if key == "q":
                raise SystemExit("quit before moving")

        floor_key = "forward_floor_z_mm" if mount == "forward" and "forward_floor_z_mm" in site else "floor_z_mm"
        z_min = a.z_min if a.z_min is not None else site.get(floor_key)
        if a.arm:
            others = tele.other_arm_jobs()
            if others:
                raise SystemExit(f"another arm job is running: {others[0][:100]}")
            if z_min is None:
                raise SystemExit(f"no floor in {a.site}: record it with the arm teleop's --record-floor, or give --z-min")
            arm = tele.XArm(tele.XARM_IP, [float(v) for v in a.tcp_load.split(",")] if a.tcp_load else None)
            ok, offset = tcp_offset_matches(arm.arm.tcp_offset, tf_info["tcp_offset_mm"], radians=True)  # XArm: is_radian
            if not ok:
                raise SystemExit(f"the controller's TCP offset {offset} is not the {tf_info['tcp_offset_mm']} that "
                                 "hand_frames.yaml's robot transform assumes")
            arm.j7_min = tele.J7_MIN_DEG if mount == "down" else -math.inf
            if mount == "down":
                arm.go_to_start(a.j7_offset_deg, confirm)
            else:
                arm.go_to_joints(tele.forward_start(site, a.site), confirm, "FORWARD START POSE (saved in the site file)",
                                 "the forward start pose", "jog it there or record it with the arm teleop's --record-start")
            if mount == "forward":
                tele.model_ik(arm.position(), arm.joints_deg())
            arm.go_online()
        elif a.no_arm_read:
            arm = tele.DryArm([float(v) for v in a.dry_start_tcp.split(",")])
        else:
            arm = ReadOnlyArm(tele.XARM_IP)
        z_min = float(z_min) if z_min is not None else -math.inf
        comp = None
        if a.joint_offsets:
            from joint_offsets import JointOffsets, parse as parse_offsets
            if not hasattr(arm, "joints_deg"):
                raise SystemExit("--joint-offsets needs the arm's joints (not with --no-arm-read)")
            comp = JointOffsets(parse_offsets(a.joint_offsets))
            D = comp.correction(arm.joints_deg())
            print(f"joint offsets {np.degrees(comp.offsets).round(2).tolist()} deg compensated: at the start the flange is "
                  f"{np.linalg.norm(D[:3, 3]) * 1000:.1f} mm from where the controller believes", flush=True)
            write(kind="joint_offsets", offsets_deg=np.degrees(comp.offsets), start_correction_mm=float(np.linalg.norm(D[:3, 3]) * 1000))
        start_tcp = comp.true_tcp(arm.joints_deg()) if comp else arm.position()
        box = np.array([float(v) for v in (a.box or tele.BOX_DEFAULTS[mount]).split(",")]).reshape(3, 2)
        lo, hi = start_tcp[:3] + box[:, 0], start_tcp[:3] + box[:, 1]
        lo[2] = max(lo[2], z_min)
        if start_tcp[2] < z_min - 1.0:
            raise SystemExit(f"the TCP starts at z {start_tcp[2]:.1f} mm, below the floor {z_min:.1f} mm")
        # Camera.
        if a.policy or a.record_fisheye:
            if not a.umi_device.exists():
                raise SystemExit(f"robot fisheye {a.umi_device} not found")
            camera = FisheyeReader(a.umi_device, a.umi_helper, a.log / f"policy_{stamp}_fisheye" if a.record_fisheye else None)
            camera.start()
        write(kind="ready", start_tcp=start_tcp, box_lo=lo, box_hi=hi, mode=dict(arm=a.arm, hand=a.hand))
        print(f"{'ARM MOVES' if a.arm else 'SHADOW (arm does not move)'}: start TCP {np.round(start_tcp, 1).tolist()}, "
              f"box {lo.round(0).tolist()}..{hi.round(0).tolist()} mm; log {log_path}\n"
              + ("Enter engages / disengages, q + Enter quits" if a.step_s is None else
                 f"STEPS of {a.step_s:g} demo s: Enter plays the next step (the arm holds at its end), Enter while it "
                 "plays pauses, q + Enter quits"), flush=True)

        history = PoseHistory()
        period = 1.0 / a.rate
        engaged, plan, command, last_t = False, None, start_tcp.copy(), time.monotonic()
        j7_state, j7_note, stale_since, inferences = None, tele.StateNote(), None, 0
        replay_done = False
        clock, end_at = None, None                  # --step-s: the replay's step clock; when its last step ended

        def preview(t0, t1):
            """Where the next step goes: the targets at 11 points of plan time t0..t1, limited as below."""
            far, turn, edge = 0.0, 0.0, 0
            for t in np.linspace(t0, t1, 11):
                T_t, _ = plan.at(int(t))
                tgt = tcp_from_fisheye(T_t, T_tf)
                tgt, _ = tele.limit_rotation(tgt, start_tcp[3:6], math.radians(a.max_rot_deg))
                tgt[:3], cl = xf.clamp_to_box(tgt[:3], lo, hi)
                far = max(far, float(np.linalg.norm(tgt[:3] - command[:3])))
                turn = max(turn, float(rotation_angle_deg(tcp_matrix(command)[:3, :3].T @ tcp_matrix(tgt)[:3, :3])))
                edge += bool(cl)
            _, h = plan.at(int(t1))
            return (f"goes up to {far:.0f} mm from here, turns up to {turn:.0f} deg, {edge}/11 points at the box "
                    f"edge; hand at its end {np.round(h, 2).tolist()}")

        def step_text():
            d0, d1 = (clock.step - 1) * clock.step_ns, clock.seg_end
            return f"step {clock.step}/{clock.steps} (demo {d0 * a.time_scale / 1e9:.1f}-{d1 * a.time_scale / 1e9:.1f} s)"

        while True:
            tick = time.monotonic()
            now_ns = time.monotonic_ns()
            key = kb.poll()
            if key == "q":
                break
            problem = arm.check()
            if problem:
                raise RuntimeError(problem)
            if camera is not None and camera.error:
                raise RuntimeError(f"robot fisheye: {camera.error}")
            tcp = arm.position()
            q_now = arm.joints_deg() if comp else None
            tcp_ctrl = tcp
            if comp:                                   # the true flange (joints + offsets) drives the plan and the limits
                tcp = comp.true_tcp(q_now)
            T_now = fisheye_from_tcp(tcp, T_tf)
            history.add(now_ns, T_now)
            hand.read()
            q_meas = hand.travel()
            frame = camera.frame() if camera is not None else None
            age_s = (now_ns - frame[0]) / 1e9 if frame else None
            if key == "" and engaged and clock is not None:
                event = clock.enter()
                if event == "paused":
                    print(f"PAUSED in {step_text()}: robot holds; Enter resumes", flush=True)
                elif event == "resumed":
                    print(f"resumed {step_text()}", flush=True)
                elif event == "step":
                    print(f"STEP {step_text()}: {preview(clock.cursor, clock.seg_end)}", flush=True)
                write(kind="step", event=event, step=clock.step, cursor_ns=clock.cursor, seg_end_ns=clock.seg_end)
            elif key == "":
                if engaged:
                    engaged = False
                    print("disengaged: robot holds", flush=True)
                    write(kind="disengage", reason="operator")
                    if steps is not None:
                        # engaging again would anchor the demo's first pose where the arm stopped (the 11-20 case)
                        replay_done = True
                elif replay_done:
                    # 2026-11-20: a second Enter after a finished replay started it again from where the arm had
                    # stopped, and the arm ran into the box's edge.
                    print("the replay has finished or was stopped: quit (q + Enter), return the arm to the start pose and "
                          "start the runner again to replay once more", flush=True)
                elif a.policy and (age_s is None or age_s > a.stale_s):
                    print("cannot engage: no current robot fisheye frame", flush=True)
                else:
                    engaged, command, plan = True, tcp.copy(), None
                    if steps is not None and a.step_s is not None:
                        plan = replay_plan(steps, T_now, 0, a.time_scale)      # plan time runs on the step clock
                        clock = StepClock(plan.end_ns, int(round(a.step_s * 1e9 / a.time_scale)))
                    elif steps is not None:
                        plan = replay_plan(steps, T_now, now_ns + 300_000_000, a.time_scale)
                    print(f"ENGAGED at TCP {np.round(tcp, 1).tolist()}", flush=True)
                    write(kind="engage", tcp=tcp, plan=None if plan is None else plan.source)
                    if clock is not None:
                        clock.enter()
                        print(f"STEP {step_text()}: {preview(clock.cursor, clock.seg_end)}", flush=True)
                        write(kind="step", event="step", step=clock.step, cursor_ns=clock.cursor, seg_end_ns=clock.seg_end)
            if worker is not None:
                while not worker.results.empty():
                    res = worker.results.get()
                    if "error" in res:
                        raise RuntimeError(f"policy: {res['error']}")
                    inferences += 1
                    write(kind="chunk", t_obs_ns=res["t_obs_ns"], ms=res["ms"], actions=res["actions"])
                    if engaged:
                        plan = res["plan"]
                stale = age_s is None or age_s > a.stale_s
                if engaged and stale:
                    stale_since = stale_since or tick
                    if tick - stale_since > DISENGAGE_STALE_S:
                        engaged = False
                        print("disengaged: no robot fisheye frame for 1 s", flush=True)
                        write(kind="disengage", reason="stale camera")
                else:
                    stale_since = None
                need = plan is None or plan.remaining_s(now_ns) < a.replan_s
                if engaged and need and not stale and not worker.busy:
                    t_obs = int(frame[0])
                    T_obs, T_prev = history.at(t_obs), history.at(t_obs - int(worker.rep.stride * 1e9 / worker.rep.fps))
                    views_bgr = split_views(frame[2])
                    if T_obs is not None and T_prev is not None and views_bgr is not None:
                        images = observation_images(views_bgr, crops, 224, views)
                        worker.submit(dict(t_obs_ns=t_obs, images=images, policy_state=policy_state(q_meas, T_obs, T_prev),
                                           stored_state=stored_state(q_meas, T_obs)))
                        if inferences % 10 == 0:
                            import cv2
                            obs_dir.mkdir(exist_ok=True)
                            for v, rgb in images.items():
                                cv2.imwrite(str(obs_dir / f"{t_obs}_{v}.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            dt = max(1e-3, tick - last_t)
            last_t = tick
            row = dict(kind="tick", engaged=engaged, tcp=tcp, q=q_meas, frame_age_s=age_s, hand=hand.effort())
            if hasattr(arm, "joints_deg"):      # the arm's joints with its TCP (2026-11-24: to test the arm's own
                row["joints_deg"] = [round(v, 4) for v in arm.joints_deg()]   # kinematics, J4 offset, against the tags
            if engaged and clock is not None:
                event = clock.advance(int(dt * 1e9))
                if event == "step done":
                    print(f"done {step_text()}: robot holds. Enter: next step; q + Enter quits\n  hand: "
                          + ", ".join(f"{n} {e['ma']} (cap {e['cap']}) short {e['err']}{' CONTACT' if e['contact'] else ''}"
                                      for n, e in hand.effort().items()), flush=True)
                elif event == "end":
                    end_at = tick
                    print(f"done {step_text()}, the last one", flush=True)
                if event:
                    write(kind="step", event=event, step=clock.step, cursor_ns=clock.cursor)
                row.update(step=clock.step, cursor_ns=clock.cursor, playing=clock.playing)
            if engaged and plan is not None and (worker is None or not stale):
                t_plan = clock.cursor if clock is not None else now_ns + int(a.lead_s * 1e9)
                T_target, hand_target = plan.at(t_plan)
                if plan.source == "replay":                # the demo moment being followed, in the glove's host time
                    row["demo_host_ns"] = int(steps["t_host_ns"][0]) + int(round(max(0, t_plan - int(plan.t[0])) * a.time_scale))
                target = tcp_from_fisheye(T_target, T_tf)
                target, rot_limited = tele.limit_rotation(target, start_tcp[3:6], math.radians(a.max_rot_deg))
                target[:3], clamped = xf.clamp_to_box(target[:3], lo, hi)
                step, step_limited = xf.limit_step(command, target, a.speed * max(dt, 0.02),
                                                   math.radians(a.rot_speed_deg) * max(dt, 0.02))
                held = None
                if a.arm:
                    predict = arm.predict if mount == "down" else tele.with_model_ik(arm.predict, arm.joints_deg(), {"src": ""})
                    send, send_cmd = (comp.to_controller(step, q_now), comp.to_controller(command, q_now)) if comp else (step, command)
                    guarded, j7_state, q_pred = tele.j7_guard(send, send_cmd, predict, arm.j7_min)
                    j7_note.update(j7_state, tele.j7_message(j7_state, q_pred, arm.j7_min, j7_note.shown), tick)
                    if guarded is None:
                        held = j7_state
                    else:
                        arm.move(guarded, a.speed, a.acc)
                        if comp:
                            row["sent"] = guarded
                        step = comp.from_controller(guarded, q_now) if comp else guarded
                if held is None:
                    command = step
                motors = hand.command(hand_target, tick)        # shadow: the counts it would send, nothing written
                if comp:
                    row["tcp_controller"] = tcp_ctrl
                row.update(target=target, command=step, clamped=clamped, rot_limited=rot_limited,
                           step_limited=step_limited, held=held, hand_target=hand_target, motors=motors)
                if plan.source == "replay" and (now_ns > plan.end_ns + 500_000_000 if clock is None else
                                                end_at is not None and tick - end_at > 0.5):
                    engaged, replay_done = False, True
                    print("replay finished: robot holds (q + Enter quits)", flush=True)
                    write(kind="disengage", reason="replay finished")
            write(**row)
            time.sleep(max(0.0, period - (time.monotonic() - tick)))
    except KeyboardInterrupt:
        write(kind="stop", reason="operator interrupt")
    except Exception as exc:
        write(kind="stop", reason=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if arm is not None:
            arm.stop("policy runner ended")
        if hand is not None:
            hand.close()
        if camera is not None:
            camera.close()
        log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
