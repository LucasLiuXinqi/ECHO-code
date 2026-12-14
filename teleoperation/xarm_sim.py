"""Kinematic xArm7 for trying teleop changes off the arm (no dynamics, no collision model, no table).

Kinematics: the standard-DH table fitted to this controller's forward kinematics (xarm7_dh_fit.json, copied from the
arm's kinematics in another project: 2.0 mm RMS, 4.4 mm max over 121 poses).
IK: damped least squares started from the arm's current joints, like the controller's get_inverse_kinematics on
firmware 2.4.0, which solves from the arm's joints.
Motion: mode 7 (online Cartesian planning) is modelled as the TCP following the latest command, first order with time
constant `tau_s` and capped at the command's speed; every control tick's joints come from the same IK started at the
previous tick's joints. A tick that needs a joint faster than `joint_speed_max_deg` counts as the controller's error 24
(Speed Exceeds Limit); the sim keeps going so that a run shows how often it would happen.

Reports: like the SDK's default report stream ('rich', port 30002, a sample every 0.2 s on this arm:
2026-10-28), joints_deg() and actual() return the last report sample, every `report_period_s`; position() (a request)
and predict() (computed on the controller) use the arm's current state.

SimArm has the XArm methods the teleop loop uses (position, actual, joints_deg, predict, move, check, stop) plus
advance(t_s), which moves the arm to time t_s."""
import json
import math
from pathlib import Path

import numpy as np

import xarm_frames as xf

DH_PATH = Path(__file__).with_name("xarm7_dh_fit.json")
#: xArm7 joint limits from the user manual (deg); 1, 3, 5, 7 are +-360.
JOINT_LO_DEG = np.array([-360.0, -118.0, -360.0, -11.0, -360.0, -97.0, -360.0])
JOINT_HI_DEG = np.array([360.0, 120.0, 360.0, 225.0, 360.0, 180.0, 360.0])
JOINT_SPEED_MAX_DEG = 180.0


class Kinematics:
    """FK, geometric Jacobian and seeded IK of the fitted DH model. Poses are (x, y, z mm, roll, pitch, yaw rad)."""

    def __init__(self, path=DH_PATH):
        d = json.loads(Path(path).read_text())
        self.d = np.asarray(d["d_m"], float) * 1000.0
        self.a = np.asarray(d["a_m"], float) * 1000.0
        self.alpha = np.asarray(d["alpha_rad"], float)
        self.offset = np.asarray(d["theta_offset_rad"], float)

    def frames(self, q_deg):
        """The 8 frames 0..7 (4x4, mm) of the chain for joints q (deg)."""
        T = np.eye(4)
        out = [T]
        for th, d, a, al in zip(np.radians(q_deg) + self.offset, self.d, self.a, self.alpha):
            c, s, ca, sa = math.cos(th), math.sin(th), math.cos(al), math.sin(al)
            T = T @ np.array([[c, -s * ca, s * sa, a * c], [s, c * ca, -c * sa, a * s], [0, sa, ca, d], [0, 0, 0, 1]])
            out.append(T)
        return out

    def fk_matrix(self, q_deg):
        return self.frames(q_deg)[-1]

    def fk(self, q_deg):
        T = self.fk_matrix(q_deg)
        return np.concatenate([T[:3, 3], xf.matrix_to_rpy(T[:3, :3])])

    def jacobian(self, q_deg):
        """6x7: rows mm/rad (linear) and rad/rad (angular, base axes)."""
        F = self.frames(q_deg)
        p = F[-1][:3, 3]
        J = np.zeros((6, 7))
        for i in range(7):
            z, o = F[i][:3, 2], F[i][:3, 3]
            J[:3, i] = np.cross(z, p - o)
            J[3:, i] = z
        return J

    def ik(self, pose, seed_deg, iters=60, tol_mm=0.01, tol_rad=1e-5, damping=0.02, max_step_deg=10.0):
        """Joints (deg) reaching `pose`, found from `seed_deg` by damped least squares (smallest joint change), or None
        if it does not converge. Position errors are weighted per 100 mm against 1 rad."""
        q = np.asarray(seed_deg, float).copy()
        p_t = np.asarray(pose[:3], float)
        R_t = xf.rpy_to_matrix(pose[3:6])
        W = np.diag([0.01] * 3 + [1.0] * 3)
        for _ in range(iters):
            T = self.fk_matrix(q)
            e_p = p_t - T[:3, 3]
            e_r = xf.rotvec(R_t @ T[:3, :3].T)
            if np.linalg.norm(e_p) < tol_mm and np.linalg.norm(e_r) < tol_rad:
                return q
            J = W @ self.jacobian(q)
            e = W @ np.concatenate([e_p, e_r])
            dq = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(6), e)
            dq = np.degrees(dq)
            n = np.abs(dq).max()
            if n > max_step_deg:
                dq *= max_step_deg / n
            q = q + dq
        return None


class SimArm:
    """Mode-7 stand-in: see the module docstring."""

    def __init__(self, q_start_deg, kin=None, tau_s=0.08, tick_s=0.01, rot_speed_max_deg=180.0,
                 joint_speed_max_deg=JOINT_SPEED_MAX_DEG, j7_min=-110.0, report_period_s=0.2):
        self.kin = kin or Kinematics()
        self.q = np.asarray(q_start_deg, float).copy()
        self.tcp = self.kin.fk(self.q)
        self.command, self.speed = self.tcp.copy(), 100.0
        self.tau, self.tick = float(tau_s), float(tick_s)
        self.rot_speed_max = math.radians(rot_speed_max_deg)
        self.joint_speed_max = float(joint_speed_max_deg)
        self.t = None
        self.j7_min = j7_min
        self.events = []            # (t, kind, detail): speed limit, IK failure, joint limit
        self.trace = []             # (t, q, tcp) per tick
        self.peak_joint_speed = np.zeros(7)
        self.report_period = float(report_period_s)
        self.report_q, self.report_tcp, self.next_report = self.q.copy(), self.tcp.copy(), None

    # --- the XArm methods the teleop loop calls
    def position(self):
        return self.tcp.copy()

    def actual(self):
        return self.report_tcp.tolist()

    def joints_deg(self):
        return self.report_q.tolist()

    def predict(self, pose):
        q = self.kin.ik(pose, self.q)
        return None if q is None else q.tolist()

    def move(self, target, speed, acc):
        self.command, self.speed = np.asarray(target, float).copy(), float(speed)

    def check(self):
        return None

    def stop(self, reason):
        self.events.append((self.t, "stop", reason))

    # --- time
    def advance(self, t_s):
        """Run the controller ticks up to time t_s."""
        if self.t is None:
            self.t, self.next_report = t_s, t_s
            return
        while self.t + self.tick <= t_s + 1e-9:
            self._tick()
            self.t += self.tick
            if self.t >= self.next_report - 1e-9:
                self.report_q, self.report_tcp = self.q.copy(), self.tcp.copy()
                self.next_report += self.report_period

    def _tick(self):
        h = self.tick
        k = 1.0 - math.exp(-h / self.tau)
        dp = self.command[:3] - self.tcp[:3]
        n = float(np.linalg.norm(dp))
        step_p = dp * k
        if np.linalg.norm(step_p) > self.speed * h:
            step_p = dp / n * self.speed * h
        R0, R1 = xf.rpy_to_matrix(self.tcp[3:6]), xf.rpy_to_matrix(self.command[3:6])
        v = xf.rotvec(R1 @ R0.T) * k
        th = float(np.linalg.norm(v))
        if th > self.rot_speed_max * h:
            v *= self.rot_speed_max * h / th
        nxt = np.concatenate([self.tcp[:3] + step_p, xf.matrix_to_rpy(xf.rotvec_to_matrix(v) @ R0)])
        q = self.kin.ik(nxt, self.q)
        if q is None:
            self.events.append((self.t, "ik", "no solution for the next tick"))
            return
        rate = np.abs(q - self.q) / h
        self.peak_joint_speed = np.maximum(self.peak_joint_speed, rate)
        if rate.max() > self.joint_speed_max:
            self.events.append((self.t, "speed", f"j{int(rate.argmax()) + 1} {rate.max():.0f} deg/s"))
        if np.any(q < JOINT_LO_DEG) or np.any(q > JOINT_HI_DEG):
            self.events.append((self.t, "joint_limit", str(np.round(q, 1).tolist())))
        self.q, self.tcp = q, nxt
        self.trace.append((self.t, self.q.copy(), self.tcp.copy()))
