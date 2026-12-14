#!/usr/bin/env python3
"""Fisheye images of the hand's wrist cameras in MuJoCo.

MuJoCo renders pinhole cameras only. Each wrist camera's optical frame carries six 90 deg pinhole cameras (a cube,
named <camera>_cube0 .. _cube5, added by check_hand_urdf.py); every output pixel is turned into its ray through the
calibrated fisheye model (OpenCV fisheye: equidistant with k1..k4; cameras/wrist_fisheye_*.yaml for the up camera,
cameras/wrist_fisheye_low_*.yaml for the low one) and read from the cube
face that ray goes through. Pixels past the lens's image circle (MAX_DEG = 77 deg from the axis, about 154 deg across,
as measured on real frames) are black. Both camera modules are the same lens, so one file serves both cameras.

    import mujoco, fisheye
    m = mujoco.MjModel.from_xml_path("hardware/urdf/echo_hand.xml"); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    cam = fisheye.Fisheye(m, "wrist_cam_up")             # 640 x 400 like the recordings; size="full" for 1280 x 800
    image = cam.render(d)                                # H x W x 3 uint8

The optical frame (z along the view, x to the image's right, y down) is the image's frame, so its roll in the URDF is
the image's roll, measured on real frames of the up camera (the sensor sits 90 deg to its board's long edge; the same
for both modules). `roll_deg` turns the image about the axis on top of that. Beyond about 65 deg from the axis the
calibration had no board corners, so the lens there is extrapolated.
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import re

import numpy as np

HERE = Path(__file__).resolve().parent
#: each camera's calibrated lens: the up camera = robot view0 (calibrated on the hand); the low camera = the robot's former
#: view1 module, calibrated on the glove (glove view1). Same lens type, each module with its own centre and coefficients.
LENS = {("up", "half"): HERE / "cameras" / "wrist_fisheye_640x400.yaml",
        ("up", "full"): HERE / "cameras" / "wrist_fisheye_1280x800.yaml",
        ("low", "half"): HERE / "cameras" / "wrist_fisheye_low_640x400.yaml",
        ("low", "full"): HERE / "cameras" / "wrist_fisheye_low_1280x800.yaml"}
MAX_DEG = 77.0           # the real lens's image circle: on robot view0 frames the image ends in a thin dark ring at
                         # 296 px from the centre at 640 x 400 = 77 deg through the calibrated lens (74-77 deg in the
                         # clean directions of two frames); beyond it the image is black. The holders start at 82 deg.
FACE = 512               # pixels per cube face


def lens(size: str = "half", camera: str = "up") -> dict:
    """A camera's calibrated lens ("up" or "low", or a camera name ending in one) at 640 x 400 ("half") or 1280 x 800
    ("full"), from its ROS camera_info file (read without a YAML library: the file's fields are fixed)."""
    side = "low" if camera.endswith("low") else "up"
    t = LENS[(side, size)].read_text()
    num = lambda key: float(re.search(rf"^{key}:\s*([\d.]+)", t, re.M).group(1))
    arr = lambda key: [float(v) for v in re.search(rf"^{key}:\n(?:  .*\n)*?  data: \[([^\]]*)\]", t, re.M).group(1).split(",")]
    K, D = arr("camera_matrix"), arr("distortion_coefficients")
    return dict(width=int(num("image_width")), height=int(num("image_height")), fx=K[0], fy=K[4], cx=K[2], cy=K[5], D=np.array(D))


def theta_of(theta_d: np.ndarray, D: np.ndarray, iters: int = 20) -> np.ndarray:
    """Undistorted angle theta from the distorted one: theta * (1 + k1 t^2 + k2 t^4 + k3 t^6 + k4 t^8) = theta_d (Newton)."""
    t = theta_d.copy()
    for _ in range(iters):
        t2 = t * t
        f = t * (1 + t2 * (D[0] + t2 * (D[1] + t2 * (D[2] + t2 * D[3])))) - theta_d
        df = 1 + t2 * (3 * D[0] + t2 * (5 * D[1] + t2 * (7 * D[2] + t2 * 9 * D[3])))
        t = t - f / df
    return t


def project(ray: np.ndarray, L: dict) -> np.ndarray:
    """Pixel of rays in the optical frame (N x 3) through the lens: the forward model, for checks."""
    x, y, z = ray.T
    r = np.hypot(x, y); t = np.arctan2(r, z); t2 = t * t
    td = t * (1 + t2 * (L["D"][0] + t2 * (L["D"][1] + t2 * (L["D"][2] + t2 * L["D"][3]))))
    s = np.where(r > 1e-12, td / np.maximum(r, 1e-12), 1.0)
    return np.stack([L["fx"] * x * s + L["cx"], L["fy"] * y * s + L["cy"]], 1)


def rays(L: dict, roll_deg: float = 0.0):
    """Unit rays (H x W x 3, optical frame) of every pixel, and the mask of pixels inside the lens's field."""
    u, v = np.meshgrid(np.arange(L["width"]) + 0.5, np.arange(L["height"]) + 0.5)
    xd, yd = (u - L["cx"]) / L["fx"], (v - L["cy"]) / L["fy"]
    td = np.hypot(xd, yd); t = theta_of(td, L["D"]); phi = np.arctan2(yd, xd) + np.radians(roll_deg)
    R = np.stack([np.sin(t) * np.cos(phi), np.sin(t) * np.sin(phi), np.cos(t)], -1)
    return R, (t < np.radians(MAX_DEG)) & (td < 3.0)


def cube_axes():
    """xyaxes of the six cube cameras in the optical frame: each looks along one of +-x, +-y, +-z."""
    out = []
    for f in np.vstack([np.eye(3), -np.eye(3)]):
        up = np.array([0.0, -1.0, 0.0]) if abs(f[1]) < 0.5 else np.array([0.0, 0.0, 1.0])
        zc = -f; yc = up - up.dot(f) * f; yc /= np.linalg.norm(yc); xc = np.cross(yc, zc)
        out.append(np.concatenate([xc, yc]))
    return out


class Fisheye:
    def __init__(self, m: mujoco.MjModel, camera: str, size: str = "half", roll_deg: float = 0.0, face: int = FACE,
                 extra: np.ndarray | None = None):
        """extra: a rotation (3 x 3) of the camera in its optical frame on top of the model's (used to fit a camera's
        direction on a real frame)."""
        self.m, self.L = m, lens(size, camera)
        self.ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, f"{camera}_cube{i}") for i in range(6)]
        if min(self.ids) < 0:
            raise ValueError(f"{camera}: no cube cameras in the model (check_hand_urdf.py writes them)")
        self.body = m.cam_bodyid[self.ids[0]]
        self.face, self.r = face, mujoco.Renderer(m, face, face)
        R, self.inside = rays(self.L, roll_deg)
        if extra is not None:
            R = R @ np.asarray(extra).T
        # the cube cameras are fixed in the optical frame: map once, in that frame
        d = mujoco.MjData(m); mujoco.mj_forward(m, d)
        Rb = d.xmat[self.body].reshape(3, 3)
        depth = []
        for i in self.ids:
            Rc = Rb.T @ d.cam_xmat[i].reshape(3, 3)              # cube camera axes in the optical frame
            c = R @ Rc                                           # ray in the cube camera's frame
            depth.append((-c[..., 2], c))
        k = np.argmax(np.stack([z for z, _ in depth]), 0)
        c = np.choose(k[..., None], [cc for _, cc in depth])
        z = -c[..., 2]
        self.k = k
        self.px = (c[..., 0] / z + 1) / 2 * face - 0.5
        self.py = (1 - c[..., 1] / z) / 2 * face - 0.5

    def render(self, d: mujoco.MjData, opt: mujoco.MjvOption | None = None) -> np.ndarray:
        faces = []
        for i in self.ids:
            self.r.update_scene(d, camera=i, scene_option=opt) if opt is not None else self.r.update_scene(d, camera=i)
            faces.append(self.r.render().astype(np.float32))
        F = np.stack(faces)
        x0 = np.clip(np.floor(self.px).astype(int), 0, self.face - 2); y0 = np.clip(np.floor(self.py).astype(int), 0, self.face - 2)
        ax = np.clip(self.px - x0, 0, 1)[..., None]; ay = np.clip(self.py - y0, 0, 1)[..., None]
        g = lambda dy, dx: F[self.k, y0 + dy, x0 + dx]
        img = (g(0, 0) * (1 - ax) + g(0, 1) * ax) * (1 - ay) + (g(1, 0) * (1 - ax) + g(1, 1) * ax) * ay
        img[~self.inside] = 0
        return img.astype(np.uint8)
