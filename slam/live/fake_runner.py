#!/usr/bin/env python3
"""Stand-in for echo_live_runner to test live_slam.py without ORB-SLAM3: same arguments and protocol; answers every
frame with a valid identity-ish pose after --delay-ms and writes what it received to OUT/fake_frames.jsonl. A reset
(ECHR) makes the next 5 frames untracked, then the map is IMU-initialised again."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from protocol import HEADER, IMU_DTYPE, MAGIC, END, READY, RESET  # noqa: E402

import numpy as np  # noqa: E402

out = Path(sys.argv[4])
delay = float(sys.argv[6]) / 1000.0 if len(sys.argv) > 6 else 0.02
stdin = sys.stdin.buffer
log = (out / "fake_frames.jsonl").open("w")
n = 0
untracked = 0
print(READY, flush=True)
while True:
    head = stdin.read(4)
    if len(head) < 4 or head == END:
        break
    if head == RESET:
        log.write(json.dumps(dict(reset_after=n)) + "\n")
        untracked = 5
        continue
    rest = stdin.read(HEADER.size - 4)
    magic, version, t_ns, w, h, n_imu = HEADER.unpack(head + rest)
    assert magic == MAGIC
    imu = np.frombuffer(stdin.read(n_imu * IMU_DTYPE.itemsize), dtype=IMU_DTYPE)
    images = stdin.read(2 * w * h)
    assert len(images) == 2 * w * h
    time.sleep(delay)
    log.write(json.dumps(dict(t_ns=t_ns, w=w, h=h, imu_t=imu["t_ns"].tolist(), mean=float(np.frombuffer(images, np.uint8).mean()))) + "\n")
    if untracked:
        untracked -= 1
        print(f"P\t{t_ns}\t1\t0\t0\t0\t{delay * 1000:.1f}\t0", flush=True)
    else:
        print(f"P\t{t_ns}\t2\t1\t0\t1\t{delay * 1000:.1f}\t1\t0.0\t0.0\t{n * 0.001}\t0\t0\t0\t1", flush=True)
    n += 1
(out / "keyframes.tsv").write_text("map_id\tkf_id\n")
