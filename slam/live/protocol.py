"""Wire format between the live front end (live_slam.py) and echo_live_runner (slam/orbslam3/live_runner.cc).

Front end -> runner (stdin, little-endian), per stereo frame:
  b"ECHL" u32 version(1) i64 t_ns u32 width u32 height u32 n_imu
  n_imu x (i64 t_ns, f32 gx gy gz ax ay az)        camera clock, SI
  width*height bytes left gray, width*height bytes right gray
b"ECHR" between frames resets the runner's active map (a new map starts with the next frame).
b"ECHE" ends the session. Runner -> front end (stdout): one line per frame,
  P t_ns state imu_initialized map_id map_change_index processing_ms valid [tx ty tz qx qy qz qw]
mixed with ORB-SLAM3's own log lines, which do not start with "P\\t".
"""
import struct

import numpy as np

MAGIC, END, RESET, VERSION = b"ECHL", b"ECHE", b"ECHR", 1
HEADER = struct.Struct("<4sIqIII")
IMU_DTYPE = np.dtype([("t_ns", "<i8"), ("v", "<f4", (6,))])


def pack_frame(t_ns, left, right, imu):
    """`left`/`right` uint8 HxW arrays; `imu` a sequence of (t_ns, gx, gy, gz, ax, ay, az)."""
    if left.shape != right.shape or left.dtype != np.uint8 or right.dtype != np.uint8 or left.ndim != 2:
        raise ValueError("stereo images must be equal-size uint8 gray")
    samples = np.zeros(len(imu), dtype=IMU_DTYPE)
    if len(imu):
        arr = np.asarray(imu, dtype=np.float64)
        samples["t_ns"] = np.asarray([s[0] for s in imu], dtype=np.int64)
        samples["v"] = arr[:, 1:7]
    h, w = left.shape
    return b"".join((HEADER.pack(MAGIC, VERSION, int(t_ns), w, h, len(imu)), samples.tobytes(),
                     np.ascontiguousarray(left).tobytes(), np.ascontiguousarray(right).tobytes()))


def unpack_frame(data):
    """Inverse of pack_frame (tests and debugging): (t_ns, left, right, imu structured array)."""
    magic, version, t_ns, w, h, n = HEADER.unpack_from(data)
    if magic != MAGIC or version != VERSION:
        raise ValueError("not a frame message")
    off = HEADER.size
    imu = np.frombuffer(data, dtype=IMU_DTYPE, count=n, offset=off)
    off += n * IMU_DTYPE.itemsize
    left = np.frombuffer(data, dtype=np.uint8, count=w * h, offset=off).reshape(h, w)
    right = np.frombuffer(data, dtype=np.uint8, count=w * h, offset=off + w * h).reshape(h, w)
    return t_ns, left, right, imu


READY = "ECHO-LIVE: ready"                 # the runner's first stdout line of its own, once ORB-SLAM3 is loaded


def parse_pose(line):
    """A runner pose line -> dict, or None for ORB-SLAM3's own log lines."""
    if not line.startswith("P\t"):
        return None
    f = line.rstrip("\n").split("\t")
    pose = dict(t_ns=int(f[1]), state=int(f[2]), imu=f[3] == "1", map=int(f[4]), rev=int(f[5]), proc_ms=float(f[6]),
                valid=f[7] == "1")
    if pose["valid"]:
        v = [float(x) for x in f[8:15]]
        pose.update(p=v[:3], q=v[3:7])
    return pose
