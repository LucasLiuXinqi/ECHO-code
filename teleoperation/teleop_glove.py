#!/usr/bin/env python3
"""Conservative glove teleop over sensor-board ADB; --arm enables motors."""
from __future__ import annotations

import argparse
import csv
import math
import queue
import statistics
import sys
import threading
import time
from contextlib import ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from echo.as5600 import StreamReader, check_adb, direction_state, magnet_healthy, normalize
from echo.config import default_encoder_endpoints_path, load_yaml
from echo.encoder_stream import DaemonEncoders, daemon_buses, daemon_running, prepare_glove_daemon  # noqa: F401 (re-exported for tests)
from echo.controller import HandController, parse_motors
from echo.motorbus import HLSBus, MotorBusError
from echo.motorconfig import load_motor_config, resolve_baud, resolve_port


class Lookup:
    """Direction-specific inverse curves, with explicit endpoint anchors."""
    def __init__(self, path):
        with Path(path).open() as f:
            rows = list(csv.DictReader(f))
        self.curves = {}
        for direction in ('opening', 'closing'):
            groups = {}
            for row in rows:
                if row['direction'] != direction:
                    continue
                q, p = float(row['q']), float(row['p_cmd'])
                if not math.isfinite(q) or not math.isfinite(p) or not 0 <= p <= 1:
                    raise ValueError(f'Invalid lookup row in {path}')
                if 0 < q < 1:
                    groups.setdefault(q, []).append(p)
            curve = [(0., 0.)] + sorted((q, statistics.median(ps)) for q, ps in groups.items()) + [(1., 1.)]
            if len(curve) < 3 or any(b[1] < a[1] for a, b in zip(curve, curve[1:])):
                raise ValueError(f'Invalid/non-monotonic {direction} lookup: {path}')
            self.curves[direction] = curve

    def fraction(self, q, direction):
        q = max(0., min(1., q))
        curve = self.curves[direction]
        for (qa, pa), (qb, pb) in zip(curve, curve[1:]):
            if q <= qb:
                return pa + (q - qa) / (qb - qa) * (pb - pa)
        return 1.


class Direction:
    """Which lookup curve applies, from the glove's motion since its last extreme.

    The main joints have free play: after a closing motion the joint rests on
    the closing curve (the open end of the zone), after an opening motion on
    the opening curve, and a grasped object pushes it onto the closing curve
    whatever came before (measured 2026-10-23). Guessing "closing" wrongly
    leaves the finger slightly more closed; guessing "opening" wrongly at the
    moment of contact lands the grasp short by the whole zone, 4 to 8 % of
    travel on index. So the switch is asymmetric: back to closing on any
    closing motion above the noise, to opening only after `open_threshold`.
    `threshold` sets both, for callers that want the old symmetric behaviour.
    """
    def __init__(self, q, threshold=None, close_threshold=.005, open_threshold=.03):
        self.anchor = q
        self.close_threshold = threshold if threshold is not None else close_threshold
        self.open_threshold = threshold if threshold is not None else open_threshold
        self.value = 'closing'

    @property
    def threshold(self):
        return self.open_threshold

    @threshold.setter
    def threshold(self, value):
        self.close_threshold = self.open_threshold = value

    def update(self, q):
        delta = q - self.anchor
        if self.value == 'closing' and delta > 0:
            self.anchor = q
        elif self.value == 'opening' and delta < 0:
            self.anchor = q
        else:
            threshold = self.open_threshold if self.value == 'closing' else self.close_threshold
            if abs(delta) >= threshold:
                self.value = 'opening' if self.value == 'closing' else 'closing'
                self.anchor = q
        return self.value


class StableInput:
    """Smooth main-joint noise, then hold a target inside a small input band.

    Also tracks the glove velocity (travel fraction per second, same filter) so
    the loop can command ahead of a moving glove by `lead_s` seconds, which
    offsets the filter, loop and servo lag during a fast close.
    """
    def __init__(self, q, now, tau=.06, deadband=.01):
        self.filtered = self.held = q
        self.velocity = 0.
        self.stamp = now
        self.tau, self.deadband = tau, deadband

    def update(self, q, now):
        dt = max(0., now - self.stamp)
        self.stamp = now
        alpha = 1. if self.tau == 0 else -math.expm1(-dt / self.tau)
        previous = self.filtered
        self.filtered += alpha * (q - self.filtered)
        if dt > 0:
            self.velocity += alpha * ((self.filtered - previous) / dt - self.velocity)
        if abs(self.filtered - self.held) >= self.deadband or q in (0., 1.):
            self.held = q if q in (0., 1.) else self.filtered
        return self.held

    def ahead(self, lead_s):
        """The held value projected `lead_s` seconds ahead, clamped to travel."""
        if lead_s <= 0 or self.velocity == 0:
            return self.held
        return max(0., min(1., self.held + lead_s * self.velocity))


def clock(t=None):
    """Wall-clock HH:MM:SS.mmm, to line the hand's messages up with the arm and SLAM logs."""
    t = time.time() if t is None else t
    return time.strftime('%H:%M:%S', time.localtime(t)) + f'.{int(t % 1 * 1000):03d}'


def read_inputs(readers, encoders, now, timeout, states=None):
    """Glove input per joint, 0 (open) .. 1 (closed); a stale or magnet-unhealthy encoder stops the run.

    A reading in the mirror of the calibrated range (the AS5600's DIR state changed) also stops the run, unless
    `states` is given: then each joint's (direction state, raw) goes into it and the caller holds a mirrored joint
    (FlipHold); that joint's value in the result is meaningless.
    """
    result = {}
    for name, reader in readers.items():
        samples = reader.recent(1)
        if not samples or now - samples[-1].monotonic_s > timeout:
            raise RuntimeError(f'{name}: encoder data stale/missing; stopping')
        sample = samples[-1]
        if not magnet_healthy(sample.status):
            raise RuntimeError(f'{name}: encoder magnet unhealthy; stopping')
        record = encoders[name]
        state = direction_state(sample.raw, record['open_raw'], record['closed_raw'])
        if states is not None:
            states[name] = state, sample.raw
        elif state == 'MIRROR':
            raise RuntimeError(
                f'{name}: encoder direction flipped (raw {sample.raw} lies in the mirror of the calibrated '
                f'range {record["open_raw"]}..{record["closed_raw"]}); stopping. Check with '
                'calibration/diagnostics/watch_encoder_flip.py, then recalibrate or fix the DIR pin')
        result[name] = normalize(sample.raw, record['open_raw'], record['closed_raw'])
    return result


class FlipHold:
    """Holds only the joint whose glove encoder reads mirrored, instead of stopping the hand.

    The thumb's AS5600 sometimes counts the other way (every reading 4095 - raw, a DIR flip, 2026-10-24). Its joint
    keeps the target it had; the other joints keep following the glove. It follows again once its encoder has read
    inside the calibrated range (CAL) for `resume_s` without a break, so a DIR pin that chatters does not jerk it.
    """
    def __init__(self, resume_s=1.):
        self.resume_s = resume_s
        self.started = {}     # joint -> time its encoder first read mirrored
        self.normal = {}      # joint -> time a held joint's encoder came back to CAL
        self.mirrored_s = {}  # joint -> how long the last flip read mirrored, set on resume

    def held(self, name):
        return name in self.started

    def observe(self, name, now, state):
        """One reading's state for `name`; returns 'held' (flip began), 'resumed' or None."""
        if state == 'MIRROR':
            self.normal.pop(name, None)
            if name in self.started:
                return None
            self.started[name] = now
            return 'held'
        if name not in self.started:
            return None
        if state != 'CAL':
            self.normal.pop(name, None)    # '?': in neither range, not yet a recovery
            return None
        since = self.normal.setdefault(name, now)
        if now - since < self.resume_s:
            return None
        self.mirrored_s[name] = since - self.started.pop(name)
        del self.normal[name]
        return 'resumed'


class BackgroundFile:
    """A text file written by its own thread: write() and flush() return at once, so the control loop never waits on
    the disk. On 2026-10-24 the lab's shared drive stalled for 9.5 s during a teleop view recording; the loop, blocked
    in a log write, held the robot hand for 9.2 s. close() writes what is queued, then returns."""
    _STOP = object()

    def __init__(self, file):
        self.file, self.queue = file, queue.SimpleQueue()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def write(self, text):
        self.queue.put(text)
        return len(text)

    def flush(self):
        self.queue.put(None)

    def _run(self):
        while (item := self.queue.get()) is not self._STOP:
            if item is None:
                self.file.flush()
            else:
                self.file.write(item)

    def close(self, timeout=30.):
        self.queue.put(self._STOP)
        self.thread.join(timeout)
        self.file.flush()


def background(stack, path):
    """`path` opened for CSV writing behind a BackgroundFile, drained before the file closes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    file = BackgroundFile(stack.enter_context(path.open('w', newline='')))
    stack.callback(file.close)
    return file


class EncoderRecorder:
    """Every glove encoder sample (100 Hz each through the daemon, not one per loop tick), so a flip's start and
    length are on record. Rows: wall time (epoch s, as in the arm's teleop_*.jsonl), seconds since start, joint, raw
    count, AS5600 status, the reading's direction state (CAL, MIRROR or ?), the sample time on this host's
    CLOCK_MONOTONIC in ns (the board time mapped by the daemon client), and the board's own time in µs (daemon
    source only; lets the mapping be redone offline)."""
    HEADER = ['wall_s', 't_s', 'joint', 'raw', 'status', 'state', 't_mono_ns', 'board_us']

    def __init__(self, file, readers, encoders, start):
        self.file, self.writer = file, csv.writer(file)
        self.writer.writerow(self.HEADER)
        self.readers, self.encoders, self.start = readers, encoders, start
        self.last = {}   # joint -> the last sample written (readers keep their sample objects)

    def write(self, now, wall):
        for name, reader in self.readers.items():
            new = []
            for s in reversed(reader.recent(64)):   # 2 new per 50 Hz tick; 64 covers a 0.6 s stall
                if s is self.last.get(name):
                    break
                new.append(s)
            if not new:
                continue
            self.last[name] = new[0]
            record = self.encoders[name]
            for s in reversed(new):
                board_s = getattr(s, 'board_s', None)
                self.writer.writerow([f'{wall - (now - s.monotonic_s):.3f}', f'{s.monotonic_s - self.start:.3f}', name,
                                      s.raw, f'0x{s.status:02x}',
                                      direction_state(s.raw, record['open_raw'], record['closed_raw']),
                                      round(s.monotonic_s * 1e9), '' if board_s is None else round(board_s * 1e6)])


class StallGuard:
    """Stops pushing a joint that is blocked (an object, a hand, a hard stop).

    Blocked means: the target sent to the servo stays at least `err_counts`
    ahead of where the servo is, and the servo has not moved more than
    `move_counts` for `hold_s`. The target is then held at the contact point
    plus `preload_counts` in the pushing direction, so a grasp still squeezes
    but the target no longer runs away from the finger. It is released when the
    requested target comes back `release_counts` past the contact point, i.e.
    the operator opens the hand. Position only: on these servos the load
    register's sign bit differs from what the driver decodes, and the per-move
    current cap is not verified, so neither is relied on here.
    """
    def __init__(self, err_counts=40, move_counts=6, hold_s=.3, preload_counts=25, release_counts=10):
        self.err, self.move, self.hold_s = err_counts, move_counts, hold_s
        self.preload, self.release = preload_counts, release_counts
        self.since = self.anchor = None
        self.contact = None     # present position when the block was detected
        self.direction = 0      # +1 / -1: the direction the servo was pushing

    @property
    def held(self):
        return self.contact is not None

    def observe(self, now, present, commanded):
        """Feed one feedback reading (present position) and the target last sent."""
        if self.held or present is None or commanded is None:
            return
        if abs(commanded - present) < self.err:
            self.since = None
            return
        if self.since is None or abs(present - self.anchor) > self.move:
            self.since, self.anchor = now, present
            return
        if now - self.since >= self.hold_s:
            self.contact = present
            self.direction = 1 if commanded > present else -1

    def target(self, desired):
        """The target to send instead of `desired`."""
        if not self.held:
            return desired
        beyond = (desired - self.contact) * self.direction
        if beyond < -self.release:
            self.contact = None     # operator opened past the contact: free again
            self.since = None
            return desired
        return desired if beyond <= self.preload else self.contact + self.direction * self.preload


class Watchdog:
    """Reads one servo per tick (round robin) for the stall guards and temperature.

    A temperature acts only when CONFIRM_READS reads of that servo in a row agree. On 2026-10-24 the thumb (STS3215)
    sent single reads of 50 to 78 °C and stopped the hand while it felt cool; three minutes after a 78 it read 34 °C,
    with its own 70 °C protection never flagged (status 0x00). Real heating takes tens of seconds, each servo is read
    about 10 times a second, and every servo also protects itself (its EEPROM limit: thumb 70 °C, HLS 80 °C). A lone
    high read is printed with the rest of its reply, to tell a sensor glitch from a garbled reply.
    """
    WARN_C, STOP_C = 50, 60
    CONFIRM_READS = 5

    def __init__(self, bus, motors):
        self.bus, self.motors = bus, list(motors)
        self.index = 0
        self.present = {m.name: None for m in self.motors}
        self.temperature = {m.name: None for m in self.motors}
        self.warned = set()
        self.high = {m.name: [] for m in self.motors}   # the latest reads at WARN_C or above, in a row
        self.noted = set()                               # servos whose current high run reached STOP_C
        self.current_ma = {m.name: None for m in self.motors}   # the latest read's current and load (2026-11-23: kept
        self.load = {m.name: None for m in self.motors}         # so a replay can tell holding from pressing)

    def poll(self):
        """Read the next servo; returns (name, present position) or (name, None) on a failed read."""
        motor = self.motors[self.index]
        self.index = (self.index + 1) % len(self.motors)
        try:
            fb = self.bus.feedback(motor.servo_id)
        except Exception:   # a dropped reply is tolerated; commanding errors are caught elsewhere
            return motor.name, None
        self.present[motor.name], self.temperature[motor.name] = fb.position, fb.temperature_c
        self.current_ma[motor.name], self.load[motor.name] = getattr(fb, "current_ma", None), getattr(fb, "load", None)
        high, temp = self.high[motor.name], fb.temperature_c
        if temp < self.WARN_C:
            if motor.name in self.noted and len(high) < self.CONFIRM_READS:
                print(f'\n{clock()} note: {motor.name} back to {temp} °C after {len(high)} high read(s) {high}: '
                      'ignored as a misread', flush=True)
            self.noted.discard(motor.name)
            high.clear()
            return motor.name, fb.position
        if temp >= self.STOP_C and motor.name not in self.noted:
            self.noted.add(motor.name)
            print(f'\n{clock()} note: {motor.name} read {temp} °C (reply: position {fb.position}, '
                  f'{getattr(fb, "voltage_v", "?")} V, {getattr(fb, "current_ma", "?")} mA); acts only if '
                  f'{self.CONFIRM_READS} reads in a row agree', flush=True)
        high.append(temp)
        del high[:-self.CONFIRM_READS]
        if len(high) == self.CONFIRM_READS:
            if min(high) >= self.STOP_C:
                raise RuntimeError(f'{motor.name}: servo at {high} °C in {self.CONFIRM_READS} reads in a row '
                                   f'(stop at {self.STOP_C}); stopping')
            if motor.name not in self.warned:
                self.warned.add(motor.name)
                print(f'\n{clock()} WARNING: {motor.name} servo at {temp} °C ({self.CONFIRM_READS} reads in a row at '
                      f'{self.WARN_C}+)', flush=True)
        return motor.name, fb.position


class RobotEncoder:
    """Robot-side AS5600 on one joint, normalized with the endpoints of that joint's stage 3 sweep.

    Only for logging: the hand has one such encoder, moved between joints, so the
    controller never depends on it. Shortest-way unwrapping handles a travel that
    crosses the encoder's zero.
    """
    def __init__(self, reader, open_raw, close_raw):
        self.reader, self.open_raw, self.close_raw = reader, int(open_raw), int(close_raw)
        if self.open_raw == self.close_raw:
            raise ValueError('robot encoder endpoints are identical')

    def read(self, now, timeout):
        samples = self.reader.recent(1)
        if not samples or now - samples[-1].monotonic_s > timeout:
            return None, None
        raw = samples[-1].raw
        delta = (raw - self.open_raw + 2048) % 4096 - 2048
        span = (self.close_raw - self.open_raw + 2048) % 4096 - 2048
        return raw, delta / span


def open_glove_daemon(adb_path, buses, local_port, board_port, stack):
    """Connect to the board encoder daemon (starting it if needed); return {bus: reader}.

    The daemon samples every glove encoder at 100 Hz with board timestamps; the
    adb i2cget path manages about 10 Hz each with five (2026-10-23).
    """
    status = prepare_glove_daemon([adb_path], buses, local_port, board_port,
                                  hint='   (or use --glove-source adb)')
    hub = DaemonEncoders('127.0.0.1', local_port)
    try:
        hub.start()
    except ConnectionError as exc:
        raise RuntimeError(f'{exc}\n  board status: {status()}') from exc
    stack.callback(hub.close)
    return {bus: hub.channel(bus) for bus in buses}


def log_header(names, robot_joint):
    header = ['t_s']
    for n in names:
        header += [f'{n}_glove_q', f'{n}_glove_age_ms', f'{n}_q', f'{n}_direction', f'{n}_target',
                   f'{n}_present', f'{n}_held', f'{n}_temp_c']
    if robot_joint:
        header += [f'{robot_joint}_robot_raw', f'{robot_joint}_robot_q']
    return header + ['t_mono_ns']


def read_other_positions(bus, motors, skip, present):
    """--read-all: read every servo but `skip` (the one the watchdog just read). Returns {name: position, or None
    for a failed read}; successful reads also go into `present` (the log's last known positions)."""
    fresh = {}
    for motor in motors:
        if motor.name == skip:
            continue
        try:
            fresh[motor.name] = present[motor.name] = bus.read_pos_speed(motor.servo_id)[0]
        except MotorBusError:
            fresh[motor.name] = None
    return fresh


def startup_target(motor, position):
    target = motor.limit.clamp(position)
    if abs(target - position) > 12:
        raise RuntimeError(f'{motor.name}: outside calibrated limits; jog back inside')
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', action='store_true', help='Enable physical motion; default monitors glove only')
    parser.add_argument('--duration', type=float, default=0, help='Seconds to run; 0 until Ctrl-C')
    parser.add_argument('--joints', default='thumb,index_main,index_tip,ring_main,ring_tip')
    # Defaults from the 2026-10-24 speed tests (finger_lag.py, servo readback): at 50 Hz with
    # 60 counts/tick and acc 200 the index main reached about 3000 counts/s and kept 94 % of a
    # 1.2 s sine at 140 ms lag; the old 20 Hz, 40 counts/tick, acc 80 gave 350 to 390 ms.
    parser.add_argument('--speed', type=int, default=240,
                        help='Servo speed register for HLS mains (already above what the motor reaches)')
    parser.add_argument('--acc', type=int, default=200)
    parser.add_argument('--max-step', type=int, default=60, help='Maximum counts per loop tick (see --rate)')
    parser.add_argument('--sts-speed', type=int, default=0,
                        help='Servo speed for STS-family servos (the thumb since 2026-10-23), counts/s; '
                             '0 = the host step cap, max-step x rate, so the servo is not the slower limit')
    parser.add_argument('--tip-speed', type=int, default=1000)
    parser.add_argument('--tip-acc', type=int, default=200)
    parser.add_argument('--tip-max-step', type=int, default=60)
    parser.add_argument('--tip-torque-limit', type=int, default=0,
                        help='Torque limit register for the tips, 0.1 %% of max output; 0 (default) keeps the motor '
                             'config value (index_tip 200, ring_tip 300). It caps motor power, so top speed and force: '
                             '200 gave 0.6 travel/s on index_tip, 500 gave 1.4 (2026-10-24). There are no spare tip '
                             'motors; raise it only with the stall guard on')
    parser.add_argument('--main-deadband', type=float, default=.01, help='Main glove hold band, fraction of travel')
    parser.add_argument('--main-reversal', type=float, default=.03,
                        help='Glove opening needed before a main joint switches to the opening curve, fraction of travel')
    parser.add_argument('--main-close-reversal', type=float, default=.005,
                        help='Glove closing needed to switch back to the closing curve; small on purpose, a wrong '
                             'closing guess only leaves the finger slightly more closed')
    parser.add_argument('--main-smoothing', type=float, default=.06, help='Main glove filter time constant, seconds')
    parser.add_argument('--lead-s', type=float, default=0.,
                        help='Command the main joints this many seconds ahead of the glove velocity (0 disables)')
    parser.add_argument('--rate', type=float, default=50., help='Host loop rate, Hz; step limits are per tick')
    parser.add_argument('--timeout', type=float, default=.75, help='Maximum encoder age in seconds')
    parser.add_argument('--adb-path', default='adb')
    parser.add_argument('--glove-source', choices=('daemon', 'adb'), default='daemon',
                        help='daemon: board encoder daemon, 100 Hz per encoder with board timestamps (default); '
                             'adb: busybox i2cget over adb, about 10 Hz each with five encoders')
    parser.add_argument('--daemon-port', type=int, default=15001, help='Local port forwarded to the daemon')
    parser.add_argument('--daemon-board-port', type=int, default=9001, help="The daemon's port on the board")
    parser.add_argument('--no-stall-guard', action='store_true',
                        help='Disable the stall guard (blocked joint: hold the target at contact plus a preload)')
    parser.add_argument('--stall-preload', type=int, default=25,
                        help='Counts the target is kept past the contact point of a blocked joint')
    parser.add_argument('--log', type=Path, default=None,
                        help='CSV of every tick: glove q, filtered q, curve, target per joint (plus the robot encoder)')
    parser.add_argument('--encoder-log', type=Path, default=None,
                        help='CSV of every glove encoder sample: wall time, joint, raw, status, CAL/MIRROR/?')
    parser.add_argument('--flip-resume-s', type=float, default=1.,
                        help='A joint held for a mirrored (DIR-flipped) glove encoder follows again after its encoder '
                             'reads in its calibrated range for this long')
    parser.add_argument('--robot-encoder-bus', type=int, default=None,
                        help='I2C bus of the robot-side encoder to log, mounted on --robot-encoder-joint')
    parser.add_argument('--robot-encoder-joint', default='index_main',
                        help='Joint the robot-side encoder sits on; its stage 3 endpoints normalize the reading')
    parser.add_argument('--read-all', action='store_true',
                        help='Read every servo position each tick (not one per tick), for the log and the stall '
                             'guards; for recordings that need the robot joints at camera rate')
    args = parser.parse_args()
    if min(args.speed, args.acc, args.max_step, args.tip_speed, args.tip_acc,
           args.tip_max_step, args.timeout) <= 0 or args.duration < 0 or args.sts_speed < 0:
        parser.error('Motion limits/timeout must be positive and duration non-negative')
    if not (0 <= args.main_deadband < args.main_reversal <= 1) or args.main_smoothing < 0:
        parser.error('Require 0 <= main-deadband < main-reversal <= 1 and smoothing >= 0')
    if not (0 <= args.main_close_reversal <= args.main_reversal) or args.lead_s < 0 or not (1 <= args.rate <= 50):
        parser.error('Require 0 <= main-close-reversal <= main-reversal, lead-s >= 0 and 1 <= rate <= 50 Hz')
    period = 1. / args.rate
    if max(args.acc, args.tip_acc) > 255 or max(args.speed, args.tip_speed) > 32767:
        parser.error('Acceleration must be <=255 and speed <=32767')
    if not 0 <= args.tip_torque_limit <= 1000:
        parser.error('--tip-torque-limit must be in 0..1000')
    if args.tip_torque_limit and args.no_stall_guard:
        parser.error('a raised --tip-torque-limit needs the stall guard; drop --no-stall-guard')
    if not 0 <= args.stall_preload <= 200:
        parser.error('--stall-preload must be in 0..200 counts')
    if args.flip_resume_s < 0:
        parser.error('--flip-resume-s must be non-negative')
    names = args.joints.split(',')
    if len(set(names)) != len(names):
        parser.error('Duplicate joint names')
    cfg, _ = load_motor_config()
    encoders = load_yaml(default_encoder_endpoints_path())['encoders']
    selected = [m for m in parse_motors(cfg) if m.name in names]
    if set(names) != {m.name for m in selected} or not set(names) <= encoders.keys():
        raise ValueError('Every selected joint must have motor and glove calibration')
    if len({encoders[n]['bus'] for n in names}) != len(names):
        raise ValueError('Glove mapping contains duplicate buses; recalibrate')
    lookups = {}
    for motor in selected:
        motor.enabled = True  # Runtime only; the calibration config stays unchanged.
        motor.speed, motor.acc, motor.max_step_counts = args.speed, args.acc, args.max_step
        if motor.name.endswith('_tip'):
            motor.speed, motor.acc, motor.max_step_counts = args.tip_speed, args.tip_acc, args.tip_max_step
            if args.tip_torque_limit:
                motor.torque_limit = args.tip_torque_limit
        if motor.model.upper().startswith('STS'):
            # STS speed is counts/s (speed 60 moved 60 counts/s, 2026-10-23); on the HLS servos the
            # same number is several times faster, so the shared default would make this joint crawl.
            motor.speed = args.sts_speed or round(motor.max_step_counts * args.rate)
        if motor.name in ('index_main', 'ring_main'):
            folder = ROOT / 'calibration/output' / f'{motor.name}_lookup'
            meta = load_yaml(folder / f'{motor.name}_metadata.yaml')
            endpoints = meta['endpoints']
            if (meta['motor']['servo_id'] != motor.servo_id or
                endpoints['motor_open_command'] != motor.motor_open_position or
                endpoints['motor_close_command'] != motor.motor_closed_position):
                raise ValueError(f'{motor.name}: lookup is stale; repeat sweep')
            lookups[motor.name] = Lookup(folder / f'{motor.name}_lookup_table.csv')
        span = abs(motor.motor_closed_position - motor.motor_open_position)
        print(f'{motor.name}: glove bus {encoders[motor.name]["bus"]} -> servo {motor.servo_id} ({motor.model}), '
              f'{motor.motor_open_position}..{motor.motor_closed_position}; '
              f'at most {motor.max_step_counts * args.rate:.0f} counts/s, full travel in '
              f'{span / (motor.max_step_counts * args.rate):.2f} s; servo speed {motor.speed} acc {motor.acc} '
              f'torque limit {motor.torque_limit or "servo default"} current cap {motor.current_limit}')
    print(f'loop {args.rate:g} Hz; main joints: filter {args.main_smoothing * 1000:.0f} ms, hold band '
          f'{args.main_deadband:.3f}, to opening curve after {args.main_reversal:.3f}, back to closing after '
          f'{args.main_close_reversal:.3f}, lead {args.lead_s * 1000:.0f} ms')
    robot = None
    if args.robot_encoder_bus is not None:
        if args.robot_encoder_bus in {int(encoders[n]['bus']) for n in names}:
            raise ValueError('robot encoder bus collides with a glove encoder bus')
        meta = load_yaml(ROOT / 'calibration/output' / f'{args.robot_encoder_joint}_lookup'
                         / f'{args.robot_encoder_joint}_metadata.yaml')['endpoints']
    check_adb(args.adb_path)
    with ExitStack() as stack:
        readers = {}
        if args.glove_source == 'daemon':
            by_bus = open_glove_daemon(args.adb_path, [int(encoders[n]['bus']) for n in names],
                                       args.daemon_port, args.daemon_board_port, stack)
            readers = {name: by_bus[int(encoders[name]['bus'])] for name in names}
        else:
            for name in names:
                record = encoders[name]
                reader = StreamReader(args.adb_path, int(record['bus']), int(str(record['address']), 0))
                stack.callback(reader.close)
                reader.start()
                readers[name] = reader
        print(f'glove input: {args.glove_source}')
        if args.robot_encoder_bus is not None:
            reader = StreamReader(args.adb_path, args.robot_encoder_bus)
            stack.callback(reader.close)
            reader.start()
            robot = RobotEncoder(reader, meta['encoder_open_raw'], meta['encoder_close_raw'])
            readers['_robot'] = reader
        for reader in readers.values():
            reader.wait_for_stream(timeout_s=5)
        readers.pop('_robot', None)
        log = None
        if args.log:
            log = csv.writer(background(stack, args.log))
            log.writerow(log_header(names, args.robot_encoder_joint if robot else None))
        # A flipped encoder does not stop the start: the loop holds that joint from its first tick.
        inputs = read_inputs(readers, encoders, time.monotonic(), args.timeout, {})
        directions = {n: Direction(q) for n, q in inputs.items()}
        stable = {n: StableInput(inputs[n], time.monotonic(), args.main_smoothing,
                                 args.main_deadband) for n in lookups}
        for n in lookups:
            directions[n].open_threshold = args.main_reversal
            directions[n].close_threshold = args.main_close_reversal
        hand = None
        last_targets = {m.name: m.motor_open_position for m in selected}   # what a flipped joint holds
        if args.arm:
            bus = HLSBus(resolve_port(cfg), resolve_baud(cfg))
            stack.callback(bus.close)
            hand = HandController(selected, bus, disable_torque_on_disarm=True,
                                  apply_runtime_tuning=True, allow_start_outside_limits=True)
            stack.callback(hand.close)
            hand.open()
            # Replace stale servo goals while torque is OFF, then arm at current pose.
            for motor in selected:
                bus.enable_torque(motor.servo_id, False)
                position = bus.read_position(motor.servo_id)
                position = startup_target(motor, position)
                bus.write_position(motor.servo_id, position, speed=motor.speed,
                                   acc=motor.acc, torque=motor.current_limit, limit=motor.limit)
                last_targets[motor.name] = position
            read_inputs(readers, encoders, time.monotonic(), args.timeout, {})
            hand.arm()
        watchdog = Watchdog(bus, selected) if hand else None
        guards = {} if args.no_stall_guard or not hand else {
            m.name: StallGuard(preload_counts=args.stall_preload) for m in selected}
        if hand:
            print(f'watchdog: temperature warn {Watchdog.WARN_C} °C, stop {Watchdog.STOP_C} °C, each only on '
                  f'{Watchdog.CONFIRM_READS} reads in a row; stall guard '
                  + ('off' if not guards else f'on (blocked: 40 counts behind for 0.3 s; preload {args.stall_preload})'))
        print('ARMED: robot follows glove. Ctrl-C stops and releases torque.' if hand else
              'MONITOR ONLY: no motor port opened. Ctrl-C stops.')
        start = last_display = time.monotonic()
        recorder = None
        if args.encoder_log:
            recorder = EncoderRecorder(background(stack, args.encoder_log), readers, encoders, start)
            print(f'recording every glove encoder sample to {args.encoder_log}')
        flips = FlipHold(args.flip_resume_s)
        print(f'encoder direction flip: holds only that joint, follows again after {args.flip_resume_s:g} s in range')
        work_ms = []
        stack.callback(lambda: work_ms and print(
            f'loop: {len(work_ms)} ticks at {args.rate:g} Hz, work median {statistics.median(work_ms):.1f} ms, '
            f'max {max(work_ms):.1f} ms, {sum(w > period * 1000 for w in work_ms)} ticks over the {period * 1000:.0f} ms '
            'period'))
        while not args.duration or time.monotonic() - start < args.duration:
            tick = time.monotonic()
            states = {}
            inputs = read_inputs(readers, encoders, tick, args.timeout, states)
            if recorder:
                recorder.write(tick, time.time())
            for n, (state, raw) in states.items():
                event = flips.observe(n, tick, state)
                if event == 'held':
                    if hand and hand.states[n].commanded_target is not None:
                        last_targets[n] = hand.states[n].commanded_target   # stop where the servo is going now
                    print(f'\n{clock()} FLIP: {n} encoder reads mirrored (raw {raw}, calibrated '
                          f'{encoders[n]["open_raw"]}..{encoders[n]["closed_raw"]}): {n} holds at '
                          f'{last_targets[n]}, the other joints keep following', flush=True)
                elif event == 'resumed':
                    print(f'\n{clock()} {n}: encoder back in its calibrated range (read mirrored for '
                          f'{flips.mirrored_s[n]:.2f} s); {n} follows the glove again', flush=True)
                    directions[n] = Direction(inputs[n])
                    if n in stable:
                        directions[n].open_threshold = args.main_reversal
                        directions[n].close_threshold = args.main_close_reversal
                        stable[n] = StableInput(inputs[n], tick, args.main_smoothing, args.main_deadband)
            targets = {}
            logged = {}
            for motor in selected:
                q = inputs[motor.name]
                age_ms = (tick - readers[motor.name].recent(1)[-1].monotonic_s) * 1000
                if flips.held(motor.name):
                    targets[motor.name] = last_targets[motor.name]
                    logged[motor.name] = [f'{q:.4f}', f'{age_ms:.1f}', '', 'HELD']   # curve column: held for a flip
                    continue
                if motor.name in stable:
                    q = stable[motor.name].update(q, tick)
                direction = directions[motor.name].update(q)
                if motor.name in stable:
                    q = stable[motor.name].ahead(args.lead_s)
                p = lookups[motor.name].fraction(q, direction) if motor.name in lookups else q
                targets[motor.name] = round(motor.motor_open_position + p *
                                           (motor.motor_closed_position - motor.motor_open_position))
                logged[motor.name] = [f'{inputs[motor.name]:.4f}', f'{age_ms:.1f}', f'{q:.4f}', direction]
            if hand:
                name, present = watchdog.poll()
                fresh = {name: present}       # None for a failed read: the stall guard skips it
                if args.read_all:
                    fresh.update(read_other_positions(bus, selected, name, watchdog.present))
                for n in (n for n in fresh if n in guards):
                    was_held = guards[n].held
                    guards[n].observe(tick, fresh[n], hand.states[n].commanded_target)
                    if guards[n].held and not was_held:
                        print(f'\n{clock()} stall guard: {n} blocked at {guards[n].contact}; holding with '
                              f'{args.stall_preload} counts of preload until the glove opens', flush=True)
                for n, guard in guards.items():
                    was_held = guard.held
                    targets[n] = guard.target(targets[n])
                    if was_held and not guard.held:
                        print(f'\n{clock()} stall guard: {n} released', flush=True)
                hand.set_motor_targets(targets)
                hand.update()
                if any(s.last_error for s in hand.states.values()):
                    raise RuntimeError('Motor command failed; stopping')
            if log:
                # Columns follow `names`, the header's order (the selected motors come in config order).
                row = [f'{tick - start:.3f}']
                for n in names:
                    present = watchdog.present[n] if watchdog else None
                    guard = guards.get(n)
                    temp = watchdog.temperature[n] if watchdog else None
                    row += logged[n] + [targets[n], '' if present is None else present,
                                        '' if guard is None else int(guard.held), '' if temp is None else temp]
                if robot:
                    raw, rq = robot.read(tick, args.timeout)
                    row += ['' if raw is None else raw, '' if rq is None else f'{rq:.4f}']
                log.writerow(row + [round(tick * 1e9)])
            last_targets.update(targets)
            if tick - last_display >= 1.:
                print(' | '.join(f'{n}=HELD(raw {states[n][1]} {states[n][0]}) -> {targets[n]}' if flips.held(n) else
                                 f'{n}={inputs[n]:.2f} -> {targets[n]}' for n in names), flush=True)
                if recorder:
                    recorder.file.flush()
                last_display = tick
            work_ms.append((time.monotonic() - tick) * 1000)
            time.sleep(max(0, period - (time.monotonic() - tick)))
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print(f'\n{clock()} Stopped; motor torque release requested.')
        sys.exit(130)
    except Exception as exc:
        print(f'{clock()} ERROR: {exc}', file=sys.stderr)
        sys.exit(1)
