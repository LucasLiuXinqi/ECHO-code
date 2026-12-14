#!/usr/bin/env python3
"""Live ORB-SLAM3 stereo-inertial on the ECHO board: decode, pair and track in real time, publish poses over UDP.

usage (on the host the board is plugged into, e.g. the workstation):
  live_slam.py --calibration CAL_DIR --runner .../echo_live_runner --vocabulary .../ORBvoc.txt --out SESSION_DIR
               [--imu-warm-start BIAS_JSON] [--udp 127.0.0.1:5560] [--replay EPISODE_DIR [--speed 1.0]]

Sources: the board (adb-forwarded vendor video stream and ECHO IMU daemon, the same endpoints as the recorder; do not
record at the same time, the board drops packets for a second video client and the daemon serves one client), or a
recorded episode's raw MCAPs replayed at recorded speed (--replay) to test the pipeline offline.
Pipeline: each camera's H.265 stream is decoded on its own thread as the offline export does it (stateful decoder;
the luma plane, which differs from the export's swscale gray by at most 6 levels of dither; then the half-size
resize ORB-SLAM3 would apply itself), frames are paired by source sequence
(left time, skew <= 1 ms), the IMU goes through imu_live.LiveImu (causal clock fit, SI, camera clock, accelerometer
delay). One frame is in flight at a time: when the runner finishes a frame it gets the newest pair, and the IMU
samples of the pairs skipped meanwhile go with it, so the SLAM rate adapts to the CPU without growing latency.
Every pose is published as one JSON datagram (see `publish`) and logged with host timings in SESSION_DIR/poses.tsv
(the IMU samples as sent to the runner in imu.tsv: camera clock, SI, IMU axes);
at the end the runner writes SESSION_DIR/keyframes.tsv (slam/orbslam3/imu_bias.py makes a warm-start file of it).
Resets (JumpReset): when the pose runs away faster than --reset-speed, when the arm teleop asks (it disengaged on a
jump), or by hand (`just slam-reset`: "reset manual" to --control), the runner clears its map and starts a new one
(about 2.5 s without SLAM); each reset goes to SESSION_DIR/events.tsv and the datagrams count them (`resets`).
"""
import argparse
from collections import deque
from fractions import Fraction
import json
import queue
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "data_collection")]
from imu_live import LiveImu  # noqa: E402
from protocol import END, READY, RESET, pack_frame, parse_pose  # noqa: E402

LEFT, RIGHT = "/ego/camera/1", "/ego/camera/0"
IMU_TOPICS = ("/echo/imu/0/raw", "/echo/imu/0/info")
PAIR_SKEW_NS = 1_000_000
DECODE_BACKLOG = 45            # packets (1.5 s): a decoder this far behind skips to the next keyframe
NOISE_KEYS = ("IMU.NoiseGyro", "IMU.NoiseAcc", "IMU.GyroWalk", "IMU.AccWalk")


def now_ns():
    return time.monotonic_ns()


def is_keyframe(data):
    """True if an Annex-B H.265 access unit contains an IRAP picture (as preview_board.py)."""
    head = bytes(data[:4096]); i = 0
    while (j := head.find(b"\x00\x00\x01", i)) >= 0 and j + 3 < len(head):
        if 16 <= (head[j + 3] >> 1) & 0x3F <= 21:
            return True
        i = j + 3
    return False


def luma(frame):
    """A decoded frame's luma plane as a (height, width) uint8 view. The board's streams are full-range yuvj420p, so
    this is the gray image; the offline export's to_ndarray(format="gray") goes through swscale, which costs 6 to
    9.5 ms a frame on the workstation and dithers by up to 6 grey levels."""
    plane = frame.planes[0]
    rows = np.frombuffer(plane, np.uint8, count=frame.height * plane.line_size).reshape(frame.height, plane.line_size)
    return rows[:, :frame.width]


def quat_to_matrix(q):
    x, y, z, w = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def matrix_to_quat(R):
    """Rotation matrix -> (x, y, z, w), w >= 0."""
    R = np.asarray(R, dtype=float)
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def imu_extrinsic(settings):
    """R_IC, the left camera's orientation in the IMU frame (IMU.T_b_c1 of an ORB-SLAM3 settings file), or None."""
    fs = cv2.FileStorage(str(settings), cv2.FILE_STORAGE_READ)
    try:
        node = fs.getNode("IMU.T_b_c1")
        return None if node.empty() else np.asarray(node.mat(), dtype=float)[:3, :3]
    finally:
        fs.release()


def session_settings(calibration, out, noise_scale, warm, features=None):
    """The runner's orb.yaml: the calibration's, IMU noise scaled (ORB default x10), ORB features per image if given,
    warm-start keys appended."""
    from run_slam import warm_start_settings
    lines = []
    for line in (calibration / "orb.yaml").read_text().splitlines():
        key = line.split(":")[0].strip()
        if key in NOISE_KEYS:
            line = f"{key}: {float(line.split(':', 1)[1]) * noise_scale!r}"
        elif key == "ORBextractor.nFeatures" and features:
            line = f"{key}: {int(features)}"
        lines.append(line)
    if warm:
        lines += warm_start_settings(warm)
    path = out / "orb.yaml"
    path.write_text("\n".join(lines) + "\n")
    return path


class Camera:
    """One camera's decoder thread: packets in, (ns, sequence, gray image, received_ns) out."""

    def __init__(self, side, size, threads, on_frame):
        import av
        self.side, self.size, self.on_frame = side, size, on_frame
        self.ctx = av.CodecContext.create("hevc", "r")
        if threads:
            self.ctx.thread_type, self.ctx.thread_count = "FRAME", threads
        self.packets = queue.Queue()
        self.started = False
        self.sequences = {}
        self.stats = dict(packets=0, decoded=0, errors=0, skipped_waiting_keyframe=0, backlog_resets=0)
        self.thread = threading.Thread(target=self.run, name=f"decode-{side}", daemon=True)

    def run(self):
        import av
        while True:
            item = self.packets.get()
            if item is None:
                return
            data, ns, seq, rx = item
            if self.packets.qsize() > DECODE_BACKLOG:
                self.started = False                       # too far behind: drop to the next keyframe
                self.stats["backlog_resets"] += 1
            if not self.started:
                if not is_keyframe(data):
                    self.stats["skipped_waiting_keyframe"] += 1
                    continue
                self.started = True
            self.sequences[ns] = (seq, rx)
            packet = av.Packet(data)
            packet.pts, packet.time_base = ns, Fraction(1, 1_000_000_000)
            try:
                frames = self.ctx.decode(packet)
            except av.error.InvalidDataError:
                self.stats["errors"] += 1
                continue
            for frame in frames:
                fns = int(frame.pts * frame.time_base * 1_000_000_000)
                seq_rx = self.sequences.pop(fns, None)
                if seq_rx is None:
                    continue
                gray = luma(frame)
                if self.size and (gray.shape[1], gray.shape[0]) != self.size:
                    gray = cv2.resize(gray, self.size)     # INTER_LINEAR, the resize ORB-SLAM3 applies itself
                else:
                    gray = np.ascontiguousarray(gray)
                self.stats["decoded"] += 1
                self.on_frame(self.side, fns, seq_rx[0], gray, seq_rx[1])
            if len(self.sequences) > 200:                  # PTS the decoder never returned
                for k in sorted(self.sequences)[:100]:
                    self.sequences.pop(k)


class JumpReset:
    """When to reset the runner's map: SLAM diverging, a request from the arm teleop, or by hand.

    Diverging, as in the 2026-10-24 sessions: consecutive poses 3 to 18 m/s apart (camera time), in runs of 4.5 to
    16 s, the rotation still matching the gyro, while ORB-SLAM3 reported tracking. A pair counts when both poses are
    valid, IMU-initialised and on the same map and revision (a map-wide correction moves the pose on purpose), so a
    dropped frame does not make a fast hand look like a jump. No automatic reset (a jump or a teleop request) until the
    map has tracked with the IMU initialised for `settle_s` without a break; a manual reset is always taken.
    """
    def __init__(self, speed_m_s=3.0, settle_s=2.0, auto=True):
        self.speed, self.settle_s, self.auto = speed_m_s, settle_s, auto
        self.lock = threading.Lock()
        self.prev = None           # the last valid, IMU-initialised pose
        self.stable_since = None   # camera t_ns from which poses have been valid and IMU-initialised without a break
        self.last_t = None
        self.pending = None        # reason of a reset not yet sent to the runner
        self.resets = 0
        self.out_since = None      # host time.monotonic() of the last reset, until SLAM is back

    def observe(self, pose):
        """Feed every pose; returns (reason to reset or None, seconds SLAM was out if it just came back, else None).
        A pose whose frame went out before the latest reset (its `resets` is older) belongs to the old map: ignored."""
        with self.lock:
            if pose.get("resets", self.resets) != self.resets:
                return None, None
            self.last_t = pose["t_ns"]
            if not (pose["valid"] and pose["imu"]):
                self.prev = self.stable_since = None
                return None, None
            back = None
            if self.out_since is not None and not self.pending:
                back, self.out_since = time.monotonic() - self.out_since, None
            if self.stable_since is None:
                self.stable_since = pose["t_ns"]
            prev, self.prev = self.prev, pose
            if not self.auto or prev is None or (prev["map"], prev["rev"]) != (pose["map"], pose["rev"]):
                return None, back
            dt = (pose["t_ns"] - prev["t_ns"]) * 1e-9
            step = float(np.linalg.norm(np.subtract(pose["p"], prev["p"])))
            if dt <= 0 or step / dt <= self.speed:
                return None, back
            return f"jump: {step * 100:.1f} cm in {dt * 1000:.0f} ms ({step / dt:.1f} m/s)", back

    def settled(self):
        return self.stable_since is not None and self.last_t is not None and \
            (self.last_t - self.stable_since) * 1e-9 >= self.settle_s

    def request(self, reason, manual=False):
        """Ask for a reset; True if it will be sent with the next frame."""
        with self.lock:
            if self.pending or (not manual and (self.out_since is not None or not self.settled())):
                return False
            self.pending = reason
            return True

    def take(self):
        """The sender's turn: the reason of a reset to send now, or None."""
        with self.lock:
            reason, self.pending = self.pending, None
            if reason:
                self.resets += 1
                self.prev = self.stable_since = None
                self.out_since = time.monotonic()
            return reason


class LiveSlam:
    def __init__(self, args):
        self.args = args
        self.out = Path(args.out)
        if (self.out / "poses.tsv").exists():                  # a real session: never overwrite; a failed start can be reused
            raise SystemExit(f"{self.out} already holds a session: pick another name")
        self.out.mkdir(parents=True, exist_ok=True)
        self.stop = threading.Event()
        self.runner_ready = threading.Event()
        model = yaml.safe_load((args.calibration / "calibration.yaml").read_text())
        self.model = model
        self.imu = LiveImu(int(model["imu_time_offset_ns"]), int(model.get("accel_delay_ns") or 0),
                           model.get("imu_scale_to_si") or [1.0] * 6)
        self.imu_decoder = None
        self.R_IC = None                                   # set from the session's settings in run()
        self.imu_log = (self.out / "imu.tsv").open("w", buffering=1 << 16)
        self.imu_log.write("t_ns\tgx\tgy\tgz\tax\tay\taz\n")
        self.lock = threading.Condition()
        self.pending = {"left": {}, "right": {}}
        self.pairs = deque()                               # newest last: (t_ns, seq, left, right, received_ns)
        self.imu_queue = deque()                           # (t_ns, 6 values) not yet sent
        self.imu_latest = None
        self.runner_idle = True
        self.first_sent = False
        self.inflight = {}                                 # t_ns -> host timings of the frame being tracked
        self.stats = dict(pairs=0, pairs_rejected_skew=0, sent=0, dropped=0, poses=0, valid=0, imu_samples=0)
        self.latency = deque(maxlen=300)
        self.proc = deque(maxlen=300)
        self.last_pose = None
        self.resetter = JumpReset(args.reset_speed, auto=not args.no_auto_reset)
        self.events = None                                 # events.tsv, opened in run()
        size = None if args.full_size else (args.width, args.height)
        self.cameras = {"left": Camera("left", size, args.decode_threads, self.on_frame),
                        "right": Camera("right", size, args.decode_threads, self.on_frame)}
        host, port = args.udp.rsplit(":", 1)
        self.udp = (host, int(port))
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    # ---------------- sources
    def feed_video(self, topic, schema_name, schema, payload, seq):
        from mcap_protobuf import payload_type
        side = "left" if topic == LEFT else "right" if topic == RIGHT else None
        if side is None:
            return
        video = payload_type(schema_name, schema).FromString(payload)
        cam = self.cameras[side]
        cam.stats["packets"] += 1
        cam.packets.put((video.data, video.timestamp.ToNanoseconds(), seq, now_ns()))

    def feed_imu_bytes(self, data):
        from imu_stream import ImuDecoder
        if self.imu_decoder is None:
            self.imu_decoder = ImuDecoder()
        samples = self.imu.feed(self.imu_decoder.feed(data))
        if samples:
            if self.imu_log:                               # what the runner gets: camera clock, SI, accel delay applied
                self.imu_log.write("".join(f"{s[0]}\t" + "\t".join(f"{x:.6g}" for x in s[1:]) + "\n" for s in samples))
            with self.lock:
                self.imu_queue.extend((s[0], s[1:]) for s in samples)
                self.imu_latest = samples[-1][0]
                self.stats["imu_samples"] += len(samples)
                self.lock.notify_all()

    def board_video(self):
        from record_episode import board_source
        for packet in board_source("127.0.0.1", self.args.video_port, self.stop):
            if packet.topic in (LEFT, RIGHT):
                self.feed_video(packet.topic, packet.schema_name, packet.schema, packet.payload, packet.source_sequence)
            if self.stop.is_set():
                return

    def board_imu(self):
        with socket.create_connection(("127.0.0.1", self.args.imu_port), timeout=5) as sock:
            sock.settimeout(1.0)
            while not self.stop.is_set():
                try:
                    chunk = sock.recv(65536)
                except socket.timeout:
                    continue
                if not chunk:
                    raise RuntimeError("IMU daemon closed the connection")
                self.feed_imu_bytes(chunk)

    def replay(self):
        """Both raw MCAPs merged and paced by the recorder's host receive times: every data message is followed by its
        /echo/capture/receipt (the video and IMU daemon log times are on different clocks), so the replay reproduces
        the order and timing in which the recorder received the streams."""
        import heapq
        from capture_core import capture_type
        from mcap.reader import make_reader
        from mcap_protobuf import payload_type
        Sample, _ = capture_type()
        raw = Path(self.args.replay) / "raw"
        files = [p.open("rb") for p in sorted(raw.glob("board_*.mcap")) + sorted(raw.glob("imu_daemon_*.mcap"))]

        def received(f, i):
            held = None
            for k, (schema, channel, msg) in enumerate(make_reader(f).iter_messages(log_time_order=False)):
                if channel.topic == "/echo/capture/receipt":
                    if held is not None:
                        receipt = Sample.FromString(msg.data)
                        if receipt.stream_id == held[1].topic:
                            yield receipt.host_receive_ns, i, k, held
                        held = None
                elif channel.topic in (LEFT, RIGHT) + IMU_TOPICS:
                    held = (schema, channel, msg)

        first, origin, start = None, None, time.monotonic()
        for receive_ns, _, _, (schema, channel, msg) in heapq.merge(*(received(f, i) for i, f in enumerate(files))):
            if self.stop.is_set():
                break
            first = receive_ns if first is None else first
            if receive_ns < first + self.args.start_s * 1e9:      # --start-s: skip, but keep the IMU register readback
                if channel.topic == "/echo/imu/0/info":
                    self.feed_imu_bytes(payload_type(schema.name, schema.data).FromString(msg.data).payload)
                continue
            if origin is None:
                origin, start = receive_ns, time.monotonic()
            wait = start + (receive_ns - origin) / 1e9 / self.args.speed - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            if channel.topic in IMU_TOPICS:
                self.feed_imu_bytes(payload_type(schema.name, schema.data).FromString(msg.data).payload)
            else:
                self.feed_video(channel.topic, schema.name, schema.data, msg.data, msg.sequence)
        for f in files:
            f.close()
        time.sleep(1.0)
        self.stop.set()

    # ---------------- pairing and the runner
    def on_frame(self, side, ns, seq, gray, rx):
        other = "right" if side == "left" else "left"
        with self.lock:
            mine, theirs = self.pending[side], self.pending[other]
            if seq in theirs:
                ons, ogray, orx = theirs.pop(seq)
                left, right = ((ns, gray, rx), (ons, ogray, orx)) if side == "left" else ((ons, ogray, orx), (ns, gray, rx))
                if abs(right[0] - left[0]) > PAIR_SKEW_NS:
                    self.stats["pairs_rejected_skew"] += 1
                    return
                self.pairs.append((left[0], seq, left[1], right[1], max(left[2], right[2])))
                self.stats["pairs"] += 1
                self.lock.notify_all()
            else:
                mine[seq] = (ns, gray, rx)
                for d in (mine, theirs):                   # forget unmatched frames older than a second
                    for k in [k for k, v in d.items() if v[0] < ns - 1_000_000_000]:
                        d.pop(k)

    def take_batch(self, t_ns):
        """IMU samples for the frame at t_ns (lock held): through the first sample at/after it, as the offline runner."""
        if not self.first_sent:
            while len(self.imu_queue) > 1 and self.imu_queue[1][0] <= t_ns:
                self.imu_queue.popleft()                   # keep the last sample at/before the first frame
            self.first_sent = True
            return []
        batch = []
        while self.imu_queue:
            t, v = self.imu_queue.popleft()
            batch.append((t, *v))
            if t >= t_ns:
                break
        return batch

    def sender(self, runner):
        while not self.stop.is_set():
            with self.lock:
                imu_ok = lambda: self.args.no_imu or (self.imu_latest is not None and self.imu_latest >= self.pairs[-1][0])
                ready = lambda: self.runner_idle and self.pairs and imu_ok()
                if not self.lock.wait_for(lambda: self.stop.is_set() or ready(), timeout=0.5):
                    continue
                if self.stop.is_set():
                    break
                t_ns, seq, left, right, rx = self.pairs.pop()
                self.stats["dropped"] += len(self.pairs)
                self.pairs.clear()
                batch = self.take_batch(t_ns)
                self.runner_idle = False
                reason = self.resetter.take()                   # a reset goes out just before this frame
                self.inflight[t_ns] = dict(rx=rx, sent=now_ns(), seq=seq, n_imu=len(batch), resets=self.resetter.resets)
            try:
                if reason:
                    runner.stdin.write(RESET)
                    self.log_reset(reason)
                runner.stdin.write(pack_frame(t_ns, left, right, batch))
                runner.stdin.flush()
            except (BrokenPipeError, ValueError):
                self.stop.set()
                break
            self.stats["sent"] += 1

    def reader(self, lines, poses, log):
        for line in lines:
            pose = parse_pose(line)
            if pose is None:
                if line.startswith(READY):
                    self.runner_ready.set()
                log.write(line)
                continue
            got = now_ns()
            with self.lock:
                timing = self.inflight.pop(pose["t_ns"], {})
                self.runner_idle = True
                self.lock.notify_all()
            pose.update(seq=timing.get("seq"), n_imu=timing.get("n_imu"), host_ns=got, resets=timing.get("resets", self.resetter.resets),
                        age_ms=(got - timing["rx"]) / 1e6 if timing else None)
            if pose["valid"] and self.R_IC is not None:            # the glove's IMU orientation, R_WI = R_WC R_IC^T
                pose["qi"] = matrix_to_quat(quat_to_matrix(pose["q"]) @ self.R_IC.T).tolist()
            self.stats["poses"] += 1
            self.stats["valid"] += pose["valid"]
            if timing:
                self.latency.append(pose["age_ms"])
            self.proc.append(pose["proc_ms"])
            self.last_pose = pose
            self.publish(pose)
            jump, back = self.resetter.observe(pose)
            if jump and self.resetter.request(jump):
                print(f"{time.strftime('%H:%M:%S')} SLAM {jump}: resetting the map", flush=True)
            if back is not None:
                print(f"{time.strftime('%H:%M:%S')} SLAM back {back:.1f} s after reset {self.resetter.resets} "
                      "(tracking, IMU initialised)", flush=True)
                self.event(f"back after {back:.2f} s")
            poses.write("\t".join(str(x) for x in (pose["t_ns"], timing.get("rx", ""), timing.get("sent", ""), got, pose["state"],
                                                   int(pose["imu"]), pose["map"], pose["rev"], f"{pose['proc_ms']:.2f}", int(pose["valid"]),
                                                   *(pose.get("p", [""] * 3)), *(pose.get("q", [""] * 4)))) + "\n")
        self.stop.set()

    def publish(self, pose):
        """One datagram per frame: t_ns (camera clock), state (2 = tracking), imu (initialised), map, rev (counts
        map-wide corrections: loop closure, global BA, inertial init steps), valid, p (m) and q (x, y, z, w) of T_WC (left camera in the SLAM map frame, z up once imu is true),
        qi (x, y, z, w): the glove's IMU orientation in the same frame (R_WC R_IC^T, IMU.T_b_c1 of the calibration),
        age_ms (host time from the later camera packet's arrival to this pose), proc_ms, host_ns (CLOCK_MONOTONIC)."""
        msg = {k: pose.get(k) for k in ("t_ns", "state", "imu", "map", "rev", "valid", "p", "q", "qi", "age_ms", "proc_ms", "host_ns", "seq")}
        msg["resets"] = pose.get("resets")                  # map resets before this frame: a change means a new map
        try:
            self.sock.sendto(json.dumps(msg).encode(), self.udp)
        except OSError:
            pass

    def event(self, what):
        if self.events:
            self.events.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime())}\t{self.resetter.last_t or ''}\t"
                              f"{self.resetter.resets}\t{what}\n")

    def log_reset(self, reason):
        print(f"{time.strftime('%H:%M:%S')} SLAM reset {self.resetter.resets} ({reason}): new map from the next frame",
              flush=True)
        self.event(f"reset: {reason}")

    def control(self):
        """'reset manual' (always taken) or 'reset teleop REASON' (the arm teleop disengaged on a jump) on --control."""
        host, port = self.args.control.rsplit(":", 1)
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.bind((host, int(port)))
        except OSError as exc:
            print(f"control {self.args.control} unavailable ({exc}): no teleop or manual resets", flush=True)
            return
        sock.settimeout(0.5)
        while not self.stop.is_set():
            try:
                words = sock.recv(512).decode(errors="replace").split(None, 2)
            except socket.timeout:
                continue
            if words[:1] != ["reset"]:
                continue
            who = words[1] if len(words) > 1 else "manual"
            reason = f"{who}: {words[2]}" if len(words) > 2 else who
            if self.resetter.request(reason, manual=who == "manual"):
                print(f"{time.strftime('%H:%M:%S')} SLAM reset requested ({reason})", flush=True)
            else:
                print(f"{time.strftime('%H:%M:%S')} SLAM reset request ignored ({reason}): already resetting or the "
                      "new map has not settled", flush=True)

    def test_resets(self):
        while not self.stop.wait(self.args.test_reset_every):
            self.resetter.request("test", manual=True)

    def report(self):
        while not self.stop.wait(self.args.report_s):
            cam = {s: c.stats for s, c in self.cameras.items()}
            lat = np.percentile(self.latency, [50, 95]) if self.latency else [float("nan")] * 2
            last = self.last_pose or {}
            print(f"{time.strftime('%H:%M:%S')} pairs {self.stats['pairs']} sent {self.stats['sent']} dropped {self.stats['dropped']} "
                  f"valid {self.stats['valid']}/{self.stats['poses']} | state {last.get('state')} imu {last.get('imu')} map {last.get('map')} "
                  f"rev {last.get('rev')} resets {self.resetter.resets} | proc p50 {np.median(self.proc) if self.proc else float('nan'):.1f} ms, age p50/p95 "
                  f"{lat[0]:.0f}/{lat[1]:.0f} ms | IMU {self.stats['imu_samples']} | decode errors "
                  f"{cam['left']['errors']}/{cam['right']['errors']}, backlog resets {cam['left']['backlog_resets']}/{cam['right']['backlog_resets']}",
                  flush=True)

    def run(self):
        a = self.args
        warm = None
        if a.imu_warm_start:
            w = json.loads(a.imu_warm_start.read_text())
            warm = dict(gyro_bias_rad_s=w["gyro_bias_rad_s"], acc_bias_m_s2=w["acc_bias_m_s2"],
                        sigma_gyro_rad_s=a.warm_sigma_gyro or w["sigma_gyro_rad_s"], sigma_acc_m_s2=a.warm_sigma_acc or w["sigma_acc_m_s2"],
                        refine=a.warm_refine, bias_file=str(a.imu_warm_start.resolve()))
        settings = session_settings(a.calibration, self.out, a.imu_noise_scale, warm, a.features)
        self.R_IC = imu_extrinsic(settings)
        session = dict(started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), args={k: str(v) for k, v in vars(a).items()},
                       calibration_id=self.model.get("calibration_id"), imu_time_offset_ns=self.model["imu_time_offset_ns"],
                       accel_delay_ns=self.model.get("accel_delay_ns"), warm_start=warm, settings=str(settings))
        (self.out / "session.json").write_text(json.dumps(session, indent=1) + "\n")
        if not a.replay and not a.no_forward:
            # A freshly started adb server lists the board a moment later; forwarding before that fails ("not found").
            subprocess.run([a.adb, "start-server"], check=True)
            try:
                subprocess.run([a.adb, "-s", a.serial, "wait-for-device"], check=True, timeout=20)
            except subprocess.TimeoutExpired:
                raise SystemExit(f"board {a.serial} not seen by adb within 20 s: is it plugged in? ({a.adb} devices -l)")
            for local, remote in ((a.video_port, 50001), (a.imu_port, 9002)):
                subprocess.run([a.adb, "-s", a.serial, "forward", f"tcp:{local}", f"tcp:{remote}"], check=True)
        log = (self.out / "runner.log").open("w", buffering=1)
        poses = (self.out / "poses.tsv").open("w", buffering=1)
        poses.write("t_ns\trx_ns\tsent_ns\tpose_ns\tstate\timu_initialized\tmap_id\tmap_rev\tproc_ms\tvalid\ttx\tty\ttz\tqx\tqy\tqz\tqw\n")
        self.events = (self.out / "events.tsv").open("w", buffering=1)
        self.events.write("utc\tt_ns\tresets\tevent\n")
        runner = subprocess.Popen([str(a.runner), str(a.vocabulary), str(settings), str(a.calibration / "rect_rotation.txt"), str(self.out),
                                   "stereo" if a.no_imu else "stereo_imu"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                  start_new_session=True)   # Ctrl-C ends the session through stdin, so keyframes.tsv gets written
        lines = (raw.decode(errors="replace") for raw in iter(runner.stdout.readline, b""))
        threads = [threading.Thread(target=self.reader, args=(lines, poses, log), name="runner-out", daemon=True),
                   threading.Thread(target=self.sender, args=(runner,), name="sender", daemon=True),
                   threading.Thread(target=self.report, name="report", daemon=True),
                   threading.Thread(target=self.control, name="control", daemon=True)]
        if a.test_reset_every:
            threads.append(threading.Thread(target=self.test_resets, name="test-resets", daemon=True))
        sources = [threading.Thread(target=self.guard(self.replay), name="replay", daemon=True)] if a.replay else \
                  [threading.Thread(target=self.guard(self.board_video), name="video", daemon=True),
                   threading.Thread(target=self.guard(self.board_imu), name="imu", daemon=True)]
        for c in self.cameras.values():
            c.thread.start()
        for t in threads:
            t.start()
        signal.signal(signal.SIGINT, lambda *_: self.stop.set())
        signal.signal(signal.SIGTERM, lambda *_: self.stop.set())
        t0 = time.monotonic()                               # the sources start once ORB-SLAM3 has loaded (2 to 4 s)
        while not self.runner_ready.wait(0.2) and not self.stop.is_set():
            if runner.poll() is not None or time.monotonic() - t0 > 300:
                self.stop.set()
        if self.runner_ready.is_set():
            session["runner_ready_s"] = round(time.monotonic() - t0, 2)
            for t in sources:
                t.start()
        print(f"live SLAM: {'replay ' + str(a.replay) if a.replay else 'board ' + a.serial}, poses to udp {a.udp}, session {self.out}"
              f"{'' if self.runner_ready.is_set() else ' -- the runner never became ready'}", flush=True)
        while not self.stop.wait(0.2):
            if runner.poll() is not None:
                print(f"runner exited {runner.returncode}; see {self.out / 'runner.log'}", flush=True)
                self.stop.set()
        for c in self.cameras.values():
            c.packets.put(None)
        try:
            runner.stdin.write(END)
            runner.stdin.close()
        except (BrokenPipeError, ValueError, OSError):
            pass
        try:
            code = runner.wait(timeout=120)
        except subprocess.TimeoutExpired:
            runner.kill(); code = runner.wait()
        self.imu_log.close()
        session.update(finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), runner_exit=code, stats=self.stats,
                       resets=self.resetter.resets,
                       cameras={s: c.stats for s, c in self.cameras.items()}, imu_dropped_nonincreasing=self.imu.dropped_nonincreasing,
                       latency_ms_p50_p95=list(np.percentile(self.latency, [50, 95])) if self.latency else None)
        (self.out / "session.json").write_text(json.dumps(session, indent=1, default=str) + "\n")
        print(f"done: runner exit {code}; {self.stats}", flush=True)
        return 0 if code == 0 else 1

    def guard(self, fn):
        def run():
            try:
                fn()
            except Exception as exc:                       # a dead source ends the session
                print(f"source {fn.__name__} failed: {type(exc).__name__}: {exc}", flush=True)
                self.stop.set()
        return run


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--calibration", type=Path, required=True, help="kalibr_to_slam.py directory (orb.yaml, calibration.yaml, rect_rotation.txt)")
    p.add_argument("--runner", type=Path, required=True, help="echo_live_runner of the warm-start build")
    p.add_argument("--vocabulary", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="new session directory")
    p.add_argument("--replay", type=Path, help="recorded episode directory (raw/board_*.mcap, raw/imu_daemon_*.mcap) instead of the board")
    p.add_argument("--speed", type=float, default=1.0, help="replay speed")
    p.add_argument("--start-s", type=float, default=0.0, help="replay: start this many seconds into the recording")
    p.add_argument("--imu-warm-start", type=Path, help="bias JSON (slam/orbslam3/imu_bias.py): start at rest, no init motion")
    p.add_argument("--warm-sigma-gyro", type=float); p.add_argument("--warm-sigma-acc", type=float)
    p.add_argument("--warm-refine", action="store_true")
    p.add_argument("--imu-noise-scale", type=float, default=10.0, help="ORB IMU noise multiplier (x10 is the ECHO default)")
    p.add_argument("--features", type=int, help="ORB features per image (calibration default 1500; the workstation holds 30 fps at 1000 to 1200)")
    p.add_argument("--no-imu", action="store_true", help="stereo only")
    p.add_argument("--udp", default="127.0.0.1:5560", help="where pose datagrams go")
    p.add_argument("--serial", default=__import__("os").environ.get("ECHO_BOARD_SERIAL", "")); p.add_argument("--adb", default="adb")
    p.add_argument("--video-port", type=int, default=15001); p.add_argument("--imu-port", type=int, default=15002)
    p.add_argument("--no-forward", action="store_true", help="the adb forwards are already set up")
    p.add_argument("--width", type=int, default=960); p.add_argument("--height", type=int, default=540)
    p.add_argument("--full-size", action="store_true", help="send 1920x1080 and let ORB-SLAM3 resize")
    p.add_argument("--decode-threads", type=int, default=0, help="frame threads per decoder (0: library default; frames add latency)")
    p.add_argument("--report-s", type=float, default=5.0)
    p.add_argument("--reset-speed", type=float, default=3.0,
                   help="reset the map when consecutive poses are this far apart per second (m/s): SLAM diverging")
    p.add_argument("--no-auto-reset", action="store_true",
                   help="no reset on a detected jump (requests from the arm teleop and by hand still work)")
    p.add_argument("--control", default="127.0.0.1:5562", help="UDP address for reset requests (teleop, just slam-reset)")
    p.add_argument("--test-reset-every", type=float, default=0.0, help="test: reset the map every this many seconds")
    return LiveSlam(p.parse_args()).run()


if __name__ == "__main__":
    sys.exit(main())
