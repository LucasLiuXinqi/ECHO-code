#!/usr/bin/env python3
"""What SLAM errors would do to glove action labels: relative motion against the arm.

usage: label_error.py RUNS_DIR --handeye FILE [--own-handeye] [--variant orbinit_stereo_imu] [--cross VARIANT] [--json OUT|-]
       label_error.py RUNS_DIR --hand NAME_A:NAME_B [...] [--constant S] [--json OUT|-]

An action label is the hand's motion over a short horizon, in the hand's frame at the start of the horizon (part 12).
For every recording with RUNS_DIR/NAME_VARIANT/arm_eval_self/, this compares that motion over 0.5 s and 1 s (ACT's chunk
is about 1 s), from the refined SLAM trajectory and from the arm (groundtruth_flange.csv x one fixed hand-eye), program
segment only. Translation error is given:
  raw       as SLAM reports it;
  constant  divided by a constant scale, the median of the OTHER groups' recordings, so what we could apply to new data;
  own       divided by the recording's own scale, the best any constant can do.
Numpy only, as arm_groundtruth.py. --own-handeye uses each run's own Sim3 hand-eye instead, as a sensitivity check.

--cross tests a drop rule that needs no arm: split each recording into EPISODE_S episodes and drop any whose 1 s motion
disagrees with a second backend's by more than a threshold; reports what that catches. --hand has no arm: motion and
backend disagreement on runs with no ground truth (hand-held recordings), to compare with the arm programs.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HORIZONS_S = (0.5, 1.0)
#: Hand motion per horizon, mm: slow approach at the left, transport at the right.
DIST_BINS_MM = (0, 20, 50, 100, 200, 1e9)
#: Turning about a fixed point: the scale is confounded with the lever arm (as arm_eval_matrix.py).
SCALE_NA = ("rotate", "orbit")
WINDOW_S = 10.0
MIN_DIRECTION_MM = 20.0
EPISODE_S = 15.0
CROSS_THRESHOLDS_MM = (5, 10, 15, 20, 30, 50)
BAD_EPISODE_MM = 30.0
#: A hole in the arm log: the flange file interpolates straight across it, so that stretch has no ground truth.
ARM_GAP_S = 0.1


def group_of(name):
    for prefix, group in (("xarm_fast_", "fast"), ("xarm_lowroll_", "lowroll"), ("xarm_lowtilt_", "lowtilt"), ("xarm_low_", "low")):
        if name.startswith(prefix):
            return group
    return "high"


def matrices_xyzw(q):
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    x, y, z, w = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], 1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], 1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], 1)], 1)


def angle_deg(R):
    return np.degrees(np.arccos(np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1.0, 1.0)))


def read_slam(path, main_map):
    """Valid poses of the main map, and the first pair's timestamp."""
    lines = Path(path).read_text().splitlines()
    col = {n: i for i, n in enumerate(lines[0].split("\t"))}
    rows = [l.split("\t") for l in lines[1:]]
    first = int(rows[0][col["timestamp_ns"]])
    valid = [r for r in rows if r[col["pose_valid"]] == "1"]
    if main_map is None:
        ids = [r[col["map_id"]] for r in valid]
        main_map = max(set(ids), key=ids.count)
    keep = [r for r in valid if r[col["map_id"]] == str(main_map)]
    t = np.array([int(r[col["timestamp_ns"]]) for r in keep], np.int64)
    p = np.array([[float(r[col[k]]) for k in ("tx_m", "ty_m", "tz_m")] for r in keep]).reshape(-1, 3)
    q = np.array([[float(r[col[k]]) for k in ("qx", "qy", "qz", "qw")] for r in keep]).reshape(-1, 4)
    return t, p, matrices_xyzw(q), first


def read_flange(path):
    a = np.loadtxt(path, delimiter=",", comments="#", ndmin=2)
    return a[:, 0].astype(np.int64), a[:, 1:4], matrices_xyzw(a[:, [5, 6, 7, 4]])


def arm_gaps(a):
    """Holes in the arm log as (start, end) on the SLAM clock (arm time = SLAM time + offset, as arm_groundtruth.py)."""
    path = Path(a.get("arm_log", ""))
    if not path.is_file():
        return []
    t = np.sort(np.array([json.loads(l)["t"] for l in path.open() if l.strip() and json.loads(l).get("kind") == "sample"], np.int64))
    k = np.where(np.diff(t) > ARM_GAP_S * 1e9)[0]
    off = a["offset"]["refined_ns"]
    return [(int(t[i] - off), int(t[i + 1] - off)) for i in k]


def relative_motion(t_ns, ps, Rs, pg, Rg, horizon_s, gaps=()):
    """(SLAM motion, arm motion, rotation error deg, start index), each pair `horizon_s` apart, in the start frame."""
    t = t_ns / 1e9
    j = np.searchsorted(t, t + horizon_s)
    ok = j < len(t)
    j = np.minimum(j, len(t) - 1)
    ok &= np.abs(t[j] - t - horizon_s) < 0.05
    for lo, hi in gaps:
        ok &= ~((t_ns < hi) & (t_ns[j] > lo))
    i = np.where(ok)[0]
    j = j[i]
    ds = np.einsum("nji,nj->ni", Rs[i], ps[j] - ps[i])
    dg = np.einsum("nji,nj->ni", Rg[i], pg[j] - pg[i])
    rel_s = np.einsum("nji,njk->nik", Rs[i], Rs[j])
    rel_g = np.einsum("nji,njk->nik", Rg[i], Rg[j])
    return ds, dg, angle_deg(np.einsum("nji,njk->nik", rel_g, rel_s)), i, angle_deg(rel_g)


def fit_scale(ds, dg):
    """Least-squares s with ds = s * dg."""
    return float(np.sum(ds * dg) / max(np.sum(dg * dg), 1e-12))


def spread(v):
    v = np.asarray(v, float)
    if not len(v):
        return None
    return dict(median=float(np.median(v)), p95=float(np.percentile(v, 95)), max=float(v.max()), n=int(len(v)))


def recording(run_dir, T_fc, variant_name):
    a = json.loads((run_dir / "arm_eval_self" / "alignment.json").read_text())
    if T_fc is None:
        T_fc = np.asarray(a["handeye"]["sim3"]["T_flange_camera"], float)
    t_s, p_s, R_s, first = read_slam(run_dir / "refined.tsv", a["slam"]["main_map"])
    t_f, p_f, R_f = read_flange(run_dir / "arm_eval_self" / "groundtruth_flange.csv")
    t, ia, ib = np.intersect1d(t_s, t_f, return_indices=True)
    p_s, R_s, p_f, R_f = p_s[ia], R_s[ia], p_f[ib], R_f[ib]
    start_s = a["init"].get("program_start_after_recording_start_s")
    if start_s is not None:
        keep = t >= first + int(start_s * 1e9)
        t, p_s, R_s, p_f, R_f = t[keep], p_s[keep], R_s[keep], p_f[keep], R_f[keep]
    p_c = p_f + np.einsum("nij,j->ni", R_f, T_fc[:3, 3])
    R_c = np.einsum("nij,jk->nik", R_f, T_fc[:3, :3])
    gaps = [g for g in arm_gaps(a) if len(t) and g[1] > t[0] and g[0] < t[-1]]
    out = dict(name=variant_name, arm_gaps_in_program_s=[round((hi - lo) / 1e9, 3) for lo, hi in gaps],
               arm_gap_starts_s=[round((lo - int(t[0])) / 1e9, 2) for lo, _ in gaps], group=group_of(variant_name), poses=int(len(t)), program_pairs=a["init"].get("program_pairs"),
               sim3_scale=a["sim3"]["scale"], scale_lever_corr=a["uncertainty"]["sim3"].get("scale_handeye_t_max_corr"),
               max_speed_m_s=a["arm"]["max_speed_m_s"], max_angular_speed_deg_s=a["arm"]["max_angular_speed_deg_s"],
               scale_valid=not any(k in variant_name for k in SCALE_NA), motions={})
    for h in HORIZONS_S:
        ds, dg, rot, i, turn = relative_motion(t, p_s, R_s, p_c, R_c, h, gaps)
        s = fit_scale(ds, dg)
        out["motions"][f"{h:g}"] = dict(ds=ds, dg=dg, rot=rot, own_scale=s, start=i, t_start=t[i], turn=turn)
    ds, dg, i = (out["motions"]["1"][k] for k in ("ds", "dg", "start"))
    windows = []
    t_rel = (t[i] - t[i][0]) / 1e9 if len(i) else np.array([])
    for k in range(int(t_rel.max() // WINDOW_S) if len(i) else 0):
        w = (t_rel >= k * WINDOW_S) & (t_rel < (k + 1) * WINDOW_S)
        if w.sum() > 30 and np.median(np.linalg.norm(dg[w], axis=1)) > 0.03:
            windows.append(fit_scale(ds[w], dg[w]))
    out["window_scale_std"] = float(np.std(windows)) if len(windows) >= 3 else None
    out["scale_1s"] = out["motions"]["1"]["own_scale"]
    return out


def errors(motion, scale):
    return np.linalg.norm(motion["ds"] / scale - motion["dg"], axis=1) * 1e3


def direction_error(motion, min_mm=MIN_DIRECTION_MM):
    ds, dg = motion["ds"], motion["dg"]
    n = np.linalg.norm(dg, axis=1)
    use = n * 1e3 > min_mm
    c = np.sum(ds[use] * dg[use], axis=1) / np.maximum(np.linalg.norm(ds[use], axis=1) * n[use], 1e-9)
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def summarize(records):
    """Constants per group from the other groups, then errors per recording, group and overall."""
    groups = sorted({r["group"] for r in records})
    constants = {}
    for g in groups:
        others = [r["scale_1s"] for r in records if r["scale_valid"] and r["group"] != g]
        constants[g] = float(np.median(others)) if others else 1.0
    valid = [r["scale_1s"] for r in records if r["scale_valid"]]
    out = dict(constant_all=float(np.median(valid)), constant_other_groups=constants, scale_1s=spread(valid), recordings=[], groups={})
    pooled = {}
    for r in records:
        row = {k: r[k] for k in ("name", "group", "poses", "program_pairs", "arm_gaps_in_program_s", "arm_gap_starts_s", "sim3_scale", "scale_lever_corr", "scale_1s", "scale_valid",
                                 "window_scale_std", "max_speed_m_s", "max_angular_speed_deg_s")}
        for h, m in r["motions"].items():
            dist = np.linalg.norm(m["dg"], axis=1) * 1e3
            e = dict(raw=errors(m, 1.0), constant=errors(m, constants[r["group"]]), own=errors(m, m["own_scale"]))
            row[f"h{h}"] = dict(dist_mm=spread(dist), turn_deg=spread(m["turn"]), rot_deg=spread(m["rot"]), direction_deg=spread(direction_error(m)),
                                **{k: spread(v) for k, v in e.items()})
            for key in (r["group"], "all"):
                bucket = pooled.setdefault(key, {}).setdefault(h, dict(raw=[], constant=[], own=[], dist=[], rot=[], direction=[]))
                for k, v in e.items():
                    bucket[k].append(v)
                bucket["dist"].append(dist); bucket["rot"].append(m["rot"]); bucket["direction"].append(direction_error(m))
        out["recordings"].append(row)
    for key, by_h in pooled.items():
        out["groups"][key] = {}
        for h, b in by_h.items():
            c = {k: np.concatenate(v) for k, v in b.items()}
            bins = []
            for lo, hi in zip(DIST_BINS_MM[:-1], DIST_BINS_MM[1:]):
                w = (c["dist"] >= lo) & (c["dist"] < hi)
                bins.append(dict(from_mm=lo, to_mm=hi if hi < 1e8 else None, n=int(w.sum()), share=float(w.mean()),
                                 raw=spread(c["raw"][w]), constant=spread(c["constant"][w]), own=spread(c["own"][w])))
            out["groups"][key][h] = dict(dist_mm=spread(c["dist"]), rot_deg=spread(c["rot"]), direction_deg=spread(c["direction"]), bins=bins,
                                         **{k: spread(c[k]) for k in ("raw", "constant", "own")})
    return out


def disagreement(run_a, run_b, horizon_s=1.0):
    """1 s motion from two runs of one recording, the second scaled onto the first: (start times, mm, relative scale, A's mm, A's deg)."""
    ta, pa, Ra, _ = read_slam(run_a / "refined.tsv", None)
    tb, pb, Rb, _ = read_slam(run_b / "refined.tsv", None)
    t, ia, ib = np.intersect1d(ta, tb, return_indices=True)
    da, db, _, i, turn = relative_motion(t, pa[ia], Ra[ia], pb[ib], Rb[ib], horizon_s)
    s = fit_scale(da, db)
    return t[i], np.linalg.norm(da / s - db, axis=1) * 1e3, s, np.linalg.norm(da, axis=1) * 1e3, turn


def episodes_of(t_ns):
    return ((t_ns - t_ns[0]) / 1e9 // EPISODE_S).astype(int)


def cross_check(runs_dir, records, summary, variant, other):
    """Episode-level drop rule against the arm: errors use the constant scale from the other groups."""
    constants = summary["constant_other_groups"]
    pooled = []
    for r in records:
        a, b = runs_dir / f"{r['name']}_{variant}", runs_dir / f"{r['name']}_{other}"
        if not (b / "refined.tsv").is_file():
            continue
        t, dis, _, _, _ = disagreement(a, b)
        m = r["motions"]["1"]
        _, ia, ib = np.intersect1d(m["t_start"], t, return_indices=True)
        if len(ia) < 30:
            continue
        err = errors(m, constants[r["group"]])[ia]
        ep = episodes_of(m["t_start"][ia])
        for e in np.unique(ep):
            w = ep == e
            if w.sum() >= 150:  # at least 5 s of the episode has poses in both runs
                pooled.append(dict(name=r["name"], max_err=float(err[w].max()), max_dis=float(dis[ib][w].max()), p95_err=float(np.percentile(err[w], 95))))
    errs = np.array([p["max_err"] for p in pooled])
    dis = np.array([p["max_dis"] for p in pooled])
    bad = errs > BAD_EPISODE_MM
    rows = []
    for T in CROSS_THRESHOLDS_MM:
        drop = dis > T
        rows.append(dict(threshold_mm=T, dropped_share=float(drop.mean()), bad_caught=int((drop & bad).sum()), bad_total=int(bad.sum()),
                         kept_worst_error_mm=float(errs[~drop].max()) if (~drop).any() else None,
                         kept_median_max_error_mm=float(np.median(errs[~drop])) if (~drop).any() else None))
    return dict(other=other, episodes=len(pooled), episode_s=EPISODE_S, bad_episode_mm=BAD_EPISODE_MM, bad_share=float(bad.mean()), rows=rows,
                worst=sorted(pooled, key=lambda p: -p["max_err"])[:6])


def hand_runs(runs_dir, pairs, constant):
    """Runs with no arm: how the hand moves, and how far two backends disagree, per recording and pooled."""
    out = dict(constant=constant, recordings=[])
    pool = dict(dist=[], turn=[], dis=[])
    for pair in pairs:
        a, b = pair.split(":")
        t, dis, s, dist, turn = disagreement(runs_dir / a, runs_dir / b)
        dist = dist / constant
        ep = episodes_of(t)
        ep_max = np.array([dis[ep == e].max() for e in np.unique(ep) if (ep == e).sum() >= 150])
        out["recordings"].append(dict(pair=pair, seconds=float((t[-1] - t[0]) / 1e9), relative_scale=s, dist_mm=spread(dist), turn_deg=spread(turn), disagreement_mm=spread(dis),
                                      episodes=int(len(ep_max)), episodes_over={str(T): float((ep_max > T).mean()) for T in CROSS_THRESHOLDS_MM} if len(ep_max) else {}))
        pool["dist"].append(dist); pool["turn"].append(turn); pool["dis"].append(dis)
    c = {k: np.concatenate(v) for k, v in pool.items()}
    out["pooled"] = dict(dist_mm=spread(c["dist"]), turn_deg=spread(c["turn"]), disagreement_mm=spread(c["dis"]),
                         dist_p99_mm=float(np.percentile(c["dist"], 99)), turn_p99_deg=float(np.percentile(c["turn"], 99)))
    return out


def print_cross(c, stream):
    print(f"\nepisode drop rule against {c['other']}: {c['episodes']} episodes of {c['episode_s']:.0f} s; bad = a 1 s label off by over "
          f"{c['bad_episode_mm']:.0f} mm ({100 * c['bad_share']:.1f} % of episodes)", file=stream)
    for r in c["rows"]:
        print(f"  disagree > {r['threshold_mm']:3d} mm: drops {100 * r['dropped_share']:5.1f} %, catches {r['bad_caught']}/{r['bad_total']} bad; "
              f"kept: worst {r['kept_worst_error_mm']:.0f} mm, typical episode max {r['kept_median_max_error_mm']:.0f} mm", file=stream)
    print("  worst episodes: " + ", ".join(f"{w['name']} {w['max_err']:.0f} mm (disagree {w['max_dis']:.0f})" for w in c["worst"]), file=stream)


def print_hand(h, stream):
    print(f"{'pair':58s} {'s':>5s} {'rel':>6s} {'dist p50/p95':>13s} {'turn p50/p95':>13s} {'disagree p50/p95/max':>21s}", file=stream)
    for r in h["recordings"]:
        d, u, x = r["dist_mm"], r["turn_deg"], r["disagreement_mm"]
        print(f"{r['pair'][:58]:58s} {r['seconds']:5.0f} {r['relative_scale']:6.3f} {d['median']:6.0f}/{d['p95']:6.0f} {u['median']:6.1f}/{u['p95']:6.1f} "
              f"{x['median']:6.1f}/{x['p95']:6.1f}/{x['max']:6.0f}", file=stream)
    p = h["pooled"]
    print(f"pooled: motion in 1 s p50/p95/p99/max {p['dist_mm']['median']:.0f}/{p['dist_mm']['p95']:.0f}/{p['dist_p99_mm']:.0f}/{p['dist_mm']['max']:.0f} mm; "
          f"turn {p['turn_deg']['median']:.1f}/{p['turn_deg']['p95']:.1f}/{p['turn_p99_deg']:.1f}/{p['turn_deg']['max']:.0f} deg; "
          f"disagreement {p['disagreement_mm']['median']:.1f}/{p['disagreement_mm']['p95']:.1f}/{p['disagreement_mm']['max']:.0f} mm", file=stream)


def print_tables(s, stream):
    print(f"constant scale, all recordings: {s['constant_all']:.3f}; from other groups: "
          + ", ".join(f"{g} {v:.3f}" for g, v in s["constant_other_groups"].items()), file=stream)
    print(f"\n{'recording':28s} {'group':8s} {'sim3':>6s} {'1s scale':>8s} {'win std':>7s} {'dist':>6s} {'raw':>6s} {'const':>6s} {'own':>6s} {'p95c':>6s} {'rot':>5s} {'dir':>5s}", file=stream)
    for r in s["recordings"]:
        m = r["h1"]
        win = "   -" if r["window_scale_std"] is None else f"{r['window_scale_std']:.3f}"
        print(f"{r['name'][:28]:28s} {r['group']:8s} {r['sim3_scale']:6.3f} {r['scale_1s']:8.3f} {win:>7s} {m['dist_mm']['median']:6.0f} "
              f"{m['raw']['median']:6.1f} {m['constant']['median']:6.1f} {m['own']['median']:6.1f} {m['constant']['p95']:6.1f} "
              f"{m['rot_deg']['median']:5.2f} {m['direction_deg']['median'] if m['direction_deg'] else float('nan'):5.1f}", file=stream)
    for h in ("0.5", "1"):
        print(f"\nhorizon {h} s, pooled poses: translation error mm (median / p95)", file=stream)
        for key, by_h in s["groups"].items():
            b = by_h[h]
            print(f"  {key:8s} n {b['raw']['n']:6d} dist {b['dist_mm']['median']:5.0f}  raw {b['raw']['median']:5.1f}/{b['raw']['p95']:5.1f}  "
                  f"constant {b['constant']['median']:5.1f}/{b['constant']['p95']:5.1f}  own {b['own']['median']:5.1f}/{b['own']['p95']:5.1f}  "
                  f"rot {b['rot_deg']['median']:.2f}/{b['rot_deg']['p95']:.2f} deg  dir {b['direction_deg']['median']:.1f}/{b['direction_deg']['p95']:.1f} deg", file=stream)
    print("\nall recordings, horizon 1 s, by hand motion in that second: mm error (median / p95)", file=stream)
    for b in s["groups"]["all"]["1"]["bins"]:
        if b["raw"] is None:
            continue
        to = f"{b['to_mm']:.0f}" if b["to_mm"] else "up"
        print(f"  {b['from_mm']:4.0f} to {to:>4s} mm: {100 * b['share']:4.1f} % of poses  raw {b['raw']['median']:5.1f}/{b['raw']['p95']:5.1f}  "
              f"constant {b['constant']['median']:5.1f}/{b['constant']['p95']:5.1f}  own {b['own']['median']:5.1f}/{b['own']['p95']:5.1f}", file=stream)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs_dir", type=Path)
    p.add_argument("--handeye", type=Path)
    p.add_argument("--own-handeye", action="store_true")
    p.add_argument("--variant", default="orbinit_stereo_imu")
    p.add_argument("--cross", help="second backend's variant: test the episode drop rule")
    p.add_argument("--hand", nargs="+", help="RUN_A:RUN_B pairs with no arm (run directory names)")
    p.add_argument("--constant", type=float, default=1.0, help="with --hand: scale removed from the reported motion")
    p.add_argument("--json", help="write the summary here; - for stdout, with the tables on stderr")
    a = p.parse_args()
    stream = sys.stderr if a.json == "-" else sys.stdout
    if a.hand:
        h = hand_runs(a.runs_dir, a.hand, a.constant)
        print_hand(h, stream)
        if a.json == "-":
            json.dump(h, sys.stdout, indent=1)
        elif a.json:
            Path(a.json).write_text(json.dumps(h, indent=1) + "\n")
        return
    if not a.own_handeye and not a.handeye:
        p.error("--handeye or --own-handeye is required")
    T_fc = None if a.own_handeye else np.asarray(json.loads(a.handeye.read_text())["T_flange_camera"], float)
    suffix = "_" + a.variant
    records = []
    for run in sorted(a.runs_dir.glob(f"xarm_*{suffix}")):
        name = run.name[:-len(suffix)]
        if not name.endswith(tuple("0123456789")) or not (run / "arm_eval_self" / "alignment.json").is_file() or not (run / "refined.tsv").is_file():
            continue
        records.append(recording(run, T_fc, name))
    if not records:
        raise SystemExit(f"no recordings for variant {a.variant} in {a.runs_dir}")
    s = summarize(records)
    s.update(variant=a.variant, handeye="own Sim3 per run" if a.own_handeye else str(a.handeye), horizons_s=list(HORIZONS_S))
    print_tables(s, stream)
    if a.cross:
        s["cross"] = cross_check(a.runs_dir, records, s, a.variant, a.cross)
        print_cross(s["cross"], stream)
    if a.json == "-":
        json.dump(s, sys.stdout, indent=1)
    elif a.json:
        Path(a.json).write_text(json.dumps(s, indent=1) + "\n")


if __name__ == "__main__":
    main()
