"""label_error.py on a drawn trajectory with a known scale and hand-eye. Checks the code, says nothing about real SLAM."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "slam" / "arm_groundtruth"))
import label_error as le  # noqa: E402


def yaw(a):
    c, s = np.cos(a), np.sin(a)
    return np.stack([np.stack([c, -s, 0 * c], 1), np.stack([s, c, 0 * c], 1), np.stack([0 * c, 0 * c, 1 + 0 * c], 1)], 1)


def quat_xyzw_yaw(a):
    return np.stack([0 * a, 0 * a, np.sin(a / 2), np.cos(a / 2)], 1)


def write_run(root, name, scale, T_fc, seconds=40.0, program_after_s=2.0):
    """A flange path and the SLAM path it implies: camera = flange x T_fc, SLAM = camera positions x scale."""
    t_ns = (10_000_000_000 + np.arange(int(seconds * 30)) * 33_333_333).astype(np.int64)
    u = (t_ns - t_ns[0]) / 1e9
    a = 0.4 * np.sin(0.5 * u)
    p_f = np.stack([0.3 + 0.2 * np.sin(u), 0.1 * np.cos(0.7 * u), 0.2 + 0.05 * np.sin(0.3 * u)], 1)
    R_f = yaw(a)
    p_c = p_f + np.einsum("nij,j->ni", R_f, T_fc[:3, 3])
    R_c = np.einsum("nij,jk->nik", R_f, T_fc[:3, :3])
    assert np.allclose(R_c, R_f)  # the drawn hand-eye has no rotation, so the camera's quaternion is the flange's
    q = quat_xyzw_yaw(a)
    run = root / f"{name}_orbinit_stereo_imu"
    (run / "arm_eval_self").mkdir(parents=True)
    head = "pair_id\ttimestamp_ns\tmap_id\trevision\tbackend_state\timu_initialized\tpose_valid\tprocessing_ms\ttx_m\tty_m\ttz_m\tqx\tqy\tqz\tqw"
    rows = [head]
    for k in range(len(t_ns)):
        x, y, z = p_c[k] * scale
        rows.append("\t".join(map(str, [f"pair:{k}", int(t_ns[k]), 0, -1, 1, 1, 1, 10.0, x, y, z, *q[k]])))
    (run / "refined.tsv").write_text("\n".join(rows) + "\n")
    gt = "#timestamp [ns],x,y,z,qw,qx,qy,qz\n" + "\n".join(
        f"{int(t_ns[k])},{p_f[k, 0]},{p_f[k, 1]},{p_f[k, 2]},{q[k, 3]},{q[k, 0]},{q[k, 1]},{q[k, 2]}" for k in range(len(t_ns)))
    (run / "arm_eval_self" / "groundtruth_flange.csv").write_text(gt + "\n")
    alignment = dict(slam=dict(main_map="0"), init=dict(program_start_after_recording_start_s=program_after_s, program_pairs=int((seconds - program_after_s) * 30)),
                     sim3=dict(scale=scale), uncertainty=dict(sim3=dict(scale_handeye_t_max_corr=0.1)),
                     arm=dict(max_speed_m_s=0.3, max_angular_speed_deg_s=30.0), handeye=dict(sim3=dict(T_flange_camera=T_fc.tolist())))
    (run / "arm_eval_self" / "alignment.json").write_text(json.dumps(alignment))
    return run, name


def T_offset():
    T = np.eye(4)
    T[:3, 3] = [0.10, -0.02, -0.02]
    return T


def test_recovers_scale_and_zero_error_at_the_right_scale(tmp_path):
    T = T_offset()
    run, name = write_run(tmp_path, "xarm_lowroll_box_01", 1.08, T)
    r = le.recording(run, T, name)
    assert abs(r["scale_1s"] - 1.08) < 1e-6
    m = r["motions"]["1"]
    assert np.median(le.errors(m, 1.08)) < 1e-6
    assert np.median(le.errors(m, 1.0)) > 1.0  # 8 % of the motion is left uncorrected
    assert m["rot"].max() < 1e-3
    assert r["poses"] == pytest_program_pairs(40.0, 2.0)


def pytest_program_pairs(seconds, after_s):
    return int(seconds * 30) - int(np.ceil(after_s / (33_333_333 / 1e9)))


def test_constant_scale_comes_from_the_other_groups(tmp_path):
    T = T_offset()
    records = []
    for name, s in (("xarm_lowroll_box_01", 1.10), ("xarm_lowroll_loop_01", 1.10), ("xarm_box_02", 1.20), ("xarm_lissajous_02", 1.20)):
        run, n = write_run(tmp_path, name, s, T)
        records.append(le.recording(run, T, n))
    s = le.summarize(records)
    assert abs(s["constant_other_groups"]["lowroll"] - 1.20) < 1e-6
    assert abs(s["constant_other_groups"]["high"] - 1.10) < 1e-6
    # Each group is corrected with the other's constant, so the "constant" error stays above the "own" error.
    assert s["groups"]["all"]["1"]["constant"]["median"] > 10 * s["groups"]["all"]["1"]["own"]["median"]


def test_rotation_programs_stay_out_of_the_constant(tmp_path):
    T = T_offset()
    records = []
    for name, s in (("xarm_lowroll_rotate_01", 1.50), ("xarm_box_02", 1.10), ("xarm_low_sweep_01", 1.10)):
        run, n = write_run(tmp_path, name, s, T)
        records.append(le.recording(run, T, n))
    assert abs(le.summarize(records)["constant_all"] - 1.10) < 1e-6


def test_drop_rule_catches_an_episode_with_a_jump(tmp_path):
    T = T_offset()
    run, name = write_run(tmp_path, "xarm_lowroll_box_01", 1.0, T)
    other, _ = write_run(tmp_path / "b", "xarm_lowroll_box_01", 1.0, T)
    # Second backend agrees everywhere; the first gets a 10 cm jump at 25 s, in the second 15 s episode of the program.
    lines = (run / "refined.tsv").read_text().splitlines()
    for k in range(1 + 25 * 30, len(lines)):
        f = lines[k].split("\t")
        f[8] = str(float(f[8]) + 0.1)
        lines[k] = "\t".join(f)
    (run / "refined.tsv").write_text("\n".join(lines) + "\n")
    (tmp_path / "xarm_lowroll_box_01_second").symlink_to(other)
    records = [le.recording(run, T, name)]
    summary = le.summarize(records + [dict(records[0], group="high")])
    c = le.cross_check(tmp_path, records, summary, "orbinit_stereo_imu", "second")
    row = next(r for r in c["rows"] if r["threshold_mm"] == 30)
    assert row["bad_total"] == row["bad_caught"] == 1
    assert row["kept_worst_error_mm"] < 5


def test_hand_mode_needs_no_arm(tmp_path):
    T = T_offset()
    a, _ = write_run(tmp_path, "gate6_easy01", 1.08, T)
    b, _ = write_run(tmp_path / "b", "gate6_easy01", 1.0, T)
    (tmp_path / "second").symlink_to(b)
    h = le.hand_runs(tmp_path, [f"{a.name}:second"], 1.08)
    r = h["recordings"][0]
    assert abs(r["relative_scale"] - 1.08) < 1e-6
    assert r["disagreement_mm"]["max"] < 1e-3


def test_windows_across_an_arm_log_hole_are_left_out(tmp_path):
    T = T_offset()
    run, name = write_run(tmp_path, "xarm_lowroll_box_01", 1.0, T)
    a = json.loads((run / "arm_eval_self" / "alignment.json").read_text())
    t0 = 10_000_000_000
    log = tmp_path / "arm.jsonl"
    samples = [t0 + k * 10_000_000 for k in range(4000) if not 2000 <= k < 2200]  # no samples for 2 s from 20 s
    log.write_text("\n".join(json.dumps(dict(kind="sample", t=int(t))) for t in samples) + "\n")
    a.update(arm_log=str(log), offset=dict(refined_ns=0))
    (run / "arm_eval_self" / "alignment.json").write_text(json.dumps(a))
    r = le.recording(run, T, name)
    assert r["arm_gaps_in_program_s"] == [2.01]
    u = (r["motions"]["1"]["t_start"] - t0) / 1e9
    assert not np.any((u < 22.0) & (u + 1.0 > 20.0))
    assert np.any(u < 18.5) and np.any(u > 22.5)
