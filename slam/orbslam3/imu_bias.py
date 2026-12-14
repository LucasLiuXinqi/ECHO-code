#!/usr/bin/env python3
"""IMU bias for the ORB-SLAM3 warm start, from runs of the warm-start build (their keyframes.tsv).

usage:
  imu_bias.py RUN_DIR [RUN_DIR ...] --out bias.json [--sigma-gyro S] [--sigma-acc S]   # a calibration file
  imu_bias.py RUN_DIR [RUN_DIR ...] --table                                             # one row per run

Each RUN_DIR is a stereo-IMU run of the echo-imu-warmstart build (slam/orbslam3/build_warm.sh), whose
runner writes every keyframe's bias to keyframes.tsv. Calibrate from recordings that start with the initialisation
motion, run without a warm start: their bias was estimated without a prior by VIBA 2 and then kept by the local
inertial BA. Per run, the map with the most inertial keyframes that completed VIBA 2 gives the median bias over those
keyframes; several runs (e.g. a day's calibration recordings) are combined by the median of the run medians.
run_slam.py --imu-warm-start reads the JSON; its sigmas are the warm prior's standard deviations.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

# Prior standard deviations of a warm start: how far the bias may have moved since the calibration (temperature,
# power cycles), not the calibration's own precision.
SIGMA_GYRO_RAD_S = 0.002
SIGMA_ACC_M_S2 = 0.03
AXES = ("x", "y", "z")


def read_keyframes(run_dir):
    with (Path(run_dir) / "keyframes.tsv").open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def run_bias(run_dir):
    """Median bias of the run's largest inertial map that completed VIBA 2, with its spread over keyframes."""
    run_dir = Path(run_dir)
    maps = {}
    for r in read_keyframes(run_dir):
        if r["map_viba2"] == "1" and r["kf_imu"] == "1":
            maps.setdefault(int(r["map_id"]), []).append(r)
    if not maps:
        raise ValueError(f"{run_dir}: no map completed VIBA 2 (no inertial keyframes to calibrate from)")
    map_id, kfs = max(maps.items(), key=lambda kv: len(kv[1]))
    bg = np.array([[float(r["bg" + a]) for a in AXES] for r in kfs])
    ba = np.array([[float(r["ba" + a]) for a in AXES] for r in kfs])
    t = np.array([int(r["timestamp_ns"]) for r in kfs])
    run = json.loads((run_dir / "run.json").read_text()) if (run_dir / "run.json").is_file() else {}
    iqr = lambda x: (np.percentile(x, 75, axis=0) - np.percentile(x, 25, axis=0)).tolist()
    return dict(run=str(run_dir.resolve()), name=run_dir.name, episode_id=run.get("episode_id"),
                warm_started=bool(run.get("imu_warm_start")), map_id=map_id, keyframes=len(kfs), maps_with_viba2=len(maps),
                span_s=round(float(t.max() - t.min()) / 1e9, 2), gyro_bias_rad_s=np.median(bg, axis=0).tolist(),
                acc_bias_m_s2=np.median(ba, axis=0).tolist(), gyro_iqr_rad_s=iqr(bg), acc_iqr_m_s2=iqr(ba))


def combine(runs, sigma_gyro, sigma_acc):
    bg = np.array([r["gyro_bias_rad_s"] for r in runs])
    ba = np.array([r["acc_bias_m_s2"] for r in runs])
    spread = dict(runs=len(runs), gyro_std_rad_s=bg.std(axis=0, ddof=1).tolist() if len(runs) > 1 else None,
                  acc_std_m_s2=ba.std(axis=0, ddof=1).tolist() if len(runs) > 1 else None,
                  gyro_range_rad_s=(bg.max(0) - bg.min(0)).tolist(), acc_range_m_s2=(ba.max(0) - ba.min(0)).tolist())
    return dict(schema="echo_imu_bias/1", created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                gyro_bias_rad_s=np.median(bg, axis=0).tolist(), acc_bias_m_s2=np.median(ba, axis=0).tolist(),
                sigma_gyro_rad_s=sigma_gyro, sigma_acc_m_s2=sigma_acc, across_runs=spread, runs=runs)


def table(runs):
    lines = [f"{'run':44s} {'map':>3s} {'KFs':>4s} {'span s':>7s}  {'gyro bias mrad/s (x y z)':>26s}  {'acc bias mm/s^2 (x y z)':>26s}  warm"]
    for r in runs:
        g = " ".join(f"{1e3 * v:8.3f}" for v in r["gyro_bias_rad_s"])
        a = " ".join(f"{1e3 * v:8.1f}" for v in r["acc_bias_m_s2"])
        lines.append(f"{r['name'][:44]:44s} {r['map_id']:3d} {r['keyframes']:4d} {r['span_s']:7.1f}  {g:>26s}  {a:>26s}  {'yes' if r['warm_started'] else ''}")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--out", type=Path, help="write the warm-start bias JSON")
    p.add_argument("--table", action="store_true", help="print one row per run")
    p.add_argument("--sigma-gyro", type=float, default=SIGMA_GYRO_RAD_S, help=f"warm prior sigma, rad/s (default {SIGMA_GYRO_RAD_S})")
    p.add_argument("--sigma-acc", type=float, default=SIGMA_ACC_M_S2, help=f"warm prior sigma, m/s^2 (default {SIGMA_ACC_M_S2})")
    p.add_argument("--allow-warm", action="store_true", help="calibrate from warm-started runs too (their bias leaned on a prior)")
    a = p.parse_args()
    if not a.out and not a.table:
        p.error("choose --out and/or --table")
    runs, failed = [], []
    for run_dir in a.runs:
        try:
            runs.append(run_bias(run_dir))
        except (ValueError, OSError) as exc:
            failed.append(f"{run_dir}: {exc}")
    if a.table:
        print(table(runs))
    for f in failed:
        print("skipped:", f)
    if a.out:
        use = [r for r in runs if a.allow_warm or not r["warm_started"]]
        if not use:
            raise SystemExit("no usable calibration run (warm-started runs need --allow-warm)")
        if not (a.sigma_gyro > 0 and a.sigma_acc > 0):
            raise SystemExit("sigmas must be positive")
        result = combine(use, a.sigma_gyro, a.sigma_acc)
        a.out.write_text(json.dumps(result, indent=1) + "\n")
        print(f"wrote {a.out}: gyro {np.round(result['gyro_bias_rad_s'], 5).tolist()} rad/s, "
              f"acc {np.round(result['acc_bias_m_s2'], 4).tolist()} m/s^2 from {len(use)} run(s)")


if __name__ == "__main__":
    main()
