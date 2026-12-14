#!/usr/bin/env python3
"""Run a gated headless SLAM backend (ORB-SLAM3, OpenVINS, DROID-SLAM or Basalt) on any validated ECHO processing directory."""
from __future__ import annotations
import argparse
from bisect import bisect_left, bisect_right
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid
import numpy as np
from slam_data import digest, json_write, rows, validate_inputs, write_table


def quat_rotation(q):
    q=np.asarray(q,dtype=float); q=q/np.linalg.norm(q)
    x,y,z,w=q
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


def position_error(poses, groundtruth, T_imu_left):
    """Nearest ground truth within 3 ms; camera lever arm, per-map SE(3), no scale fit."""
    gt=[]
    with Path(groundtruth).open() as f:
        for r in csv.reader(line for line in f if not line.startswith("#")):
            if not r: continue
            p=np.array(list(map(float,r[1:4])))
            w,x,y,z=map(float,r[4:8])
            p=p+quat_rotation([x,y,z,w])@np.asarray(T_imu_left)[:3,3]
            gt.append((int(r[0]),p))
    times=[g[0] for g in gt]; groups={}
    for pose in poses:
        if not pose["pose_valid"]: continue
        ns=pose["timestamp_ns"]; j=bisect_left(times,ns)
        candidates=[k for k in (j-1,j) if 0<=k<len(gt)]
        k=min(candidates,key=lambda k:abs(times[k]-ns))
        if abs(times[k]-ns)>3_000_000: continue
        groups.setdefault(pose["map_id"],[]).append((np.array([pose[k] for k in ("tx_m","ty_m","tz_m")]),gt[k][1]))
    result={}
    for map_id,values in groups.items():
        if len(values)<3: continue
        estimated,reference=map(np.array,zip(*values)); em=estimated.mean(0); rm=reference.mean(0)
        u,_,vt=np.linalg.svd((estimated-em).T@(reference-rm))
        correction=np.eye(3); correction[-1,-1]=np.linalg.det(vt.T@u.T)
        rotation=vt.T@correction@u.T
        error=np.linalg.norm((estimated-em)@rotation.T+rm-reference,axis=1)
        result[map_id]=dict(matched=len(values),ate_rmse_m=float(np.sqrt(np.mean(error**2))),
            ate_median_m=float(np.median(error)),alignment="SE3 per map, scale fixed; body->raw-left camera lever arm")
    return result


def motion_statistics(poses):
    """Path, extent and speed of valid poses per map. A filter keeps reporting poses after it diverges,
    so coverage alone cannot show failure; implausible speeds or extents can."""
    result={}
    for map_id in sorted({p["map_id"] for p in poses if p["pose_valid"]}):
        valid=[p for p in poses if p["pose_valid"] and p["map_id"]==map_id]
        if len(valid)<2: continue
        xyz=np.array([[p[k] for k in ("tx_m","ty_m","tz_m")] for p in valid])
        dt=np.diff([p["timestamp_ns"] for p in valid])*1e-9; step=np.linalg.norm(np.diff(xyz,axis=0),axis=1)
        speed=step/dt
        result[map_id]=dict(path_length_m=float(step.sum()),extent_m=(xyz.max(0)-xyz.min(0)).tolist(),
            speed_p50_m_s=float(np.percentile(speed,50)),speed_p99_m_s=float(np.percentile(speed,99)),max_speed_m_s=float(speed.max()))
    return result


def linked_libraries(binary):
    """Resolved shared libraries of a native binary: soname -> path and content hash."""
    result={}
    for line in subprocess.check_output(["ldd",str(binary)],text=True).splitlines():
        line=line.strip()
        if "not found" in line: raise ValueError(f"unresolved library: {line}")
        name,_,rest=line.partition("=>")
        path=(rest if rest else name).split("(")[0].strip()
        if not path.startswith("/"): continue
        result[name.strip() if rest else Path(path).name]=dict(path=path,sha256=digest(path))
    return result


def verify_runtime(runner,vocabulary=None):
    """Refuse a runner whose binary, vocabulary (if any) or linked libraries differ from its build record."""
    runner=Path(runner).resolve(); info_path=runner.parent/"build_info.json"
    if not info_path.is_file(): raise ValueError(f"build provenance missing: {info_path}")
    info=json.loads(info_path.read_text()); built=info.get("artifact_hashes",{})
    expected=info.get("runtime_libraries")
    if not expected: raise ValueError("build_info.json lacks runtime_libraries; regenerate it with build_info.py")
    if [h for k,h in built.items() if k.endswith("/"+runner.name)]!=[digest(runner)]:
        raise ValueError("runner binary differs from its build record")
    if vocabulary is not None and [h for k,h in built.items() if k.endswith("/ORBvoc.txt")]!=[digest(vocabulary)]:
        raise ValueError("vocabulary differs from the build record")
    actual=linked_libraries(runner)
    if actual!=expected:
        changed=sorted(k for k in expected.keys()&actual.keys() if expected[k]!=actual[k])
        raise ValueError("runtime libraries changed since the build; rebuild and rerun the MH01 regression: "
            f"changed={changed} missing={sorted(expected.keys()-actual.keys())} added={sorted(actual.keys()-expected.keys())}")
    return dict(build_info_sha256=digest(info_path),runtime_libraries_verified=len(actual),
        system_versions=info.get("system_versions"))


def verify_python_runtime(runner):
    """Refuse a Python runner whose sources, weights, extensions or installed packages differ from its build record."""
    runner=Path(runner).resolve(); info_path=runner.parent/"build_info.json"
    if not info_path.is_file(): raise ValueError(f"build provenance missing: {info_path}")
    info=json.loads(info_path.read_text()); root=Path(info["workspace"])
    hashes=info["artifact_hashes"]
    if str(runner.relative_to(root)) not in hashes: raise ValueError("runner is not the recorded build")
    changed=sorted(k for k,h in hashes.items() if digest(root/k)!=h)
    if changed: raise ValueError(f"runtime files changed since the build; rerun build_info.py and the MH01 regression: {changed}")
    freeze=subprocess.check_output([info["python"],"-m","pip","freeze"],text=True)
    if hashlib.sha256(freeze.encode()).hexdigest()!=info["pip_freeze_sha256"]: raise ValueError("installed packages changed since the build")
    return dict(build_info_sha256=digest(info_path),python=info["python"],torch=info["torch"],weights=info["weights"],
        droid_source=info["droid_source"],verified_files=len(hashes))


def verify_artifact_runtime(runner):
    """Refuse an adapter whose recorded files (adapter scripts, backend binary) differ from its build record."""
    runner=Path(runner).resolve(); info_path=runner.parent/"build_info.json"
    if not info_path.is_file(): raise ValueError(f"build provenance missing: {info_path}")
    info=json.loads(info_path.read_text()); root=Path(info["workspace"]); hashes=info["artifact_hashes"]
    if str(runner.relative_to(root)) not in hashes: raise ValueError("runner is not the recorded build")
    changed=sorted(k for k,h in hashes.items() if digest(root/k)!=h)
    if changed: raise ValueError(f"runtime files changed since the build; rerun build_info.py and the regression: {changed}")
    return dict(build_info_sha256=digest(info_path),revision=info.get("basalt_revision"),binary=info["basalt_vio"],
        linkage=info.get("linkage"),verified_files=len(hashes))


BACKENDS=("orbslam3","openvins","droid","basalt")


def default_timeout(backend,pairs):
    """DROID's cost follows pair count and input size, not duration (MH01: ~0.18 s/pair, shared RTX 5090)."""
    if backend=="droid": return max(3600,1.0*len(pairs))
    if backend=="basalt": return max(1800,4*(pairs[-1]["timestamp_ns"]-pairs[0]["timestamp_ns"])*1e-9)
    return max(600,2*(pairs[-1]["timestamp_ns"]-pairs[0]["timestamp_ns"])*1e-9)


def backend_config_dir(config,calibration_id):
    """A make_config.py directory, refused unless built from this processing's calibration."""
    config=Path(config).resolve(); source=json.loads((config/"source.json").read_text())
    if source["calibration_id"]!=calibration_id: raise ValueError("backend configuration was built from a different calibration")
    return config


def warm_start_settings(warm):
    """ORB-SLAM3 settings lines for the IMU warm start of the echo-imu-warmstart build (slam/orbslam3/
    build_warm.sh). `warm` is an imu_bias.py JSON, possibly with overridden sigmas and `refine`."""
    bg,ba=[float(v) for v in warm["gyro_bias_rad_s"]],[float(v) for v in warm["acc_bias_m_s2"]]
    sg,sa=float(warm["sigma_gyro_rad_s"]),float(warm["sigma_acc_m_s2"])
    if len(bg)!=3 or len(ba)!=3 or not np.isfinite(bg+ba).all(): raise ValueError("warm start needs finite 3-axis biases")
    if not (sg>0 and sa>0): raise ValueError("warm start sigmas must be positive")
    return ([f"IMU.WarmBiasGyro{a}: {v!r}" for a,v in zip("XYZ",bg)]+[f"IMU.WarmBiasAcc{a}: {v!r}" for a,v in zip("XYZ",ba)]
            +[f"IMU.WarmSigmaGyro: {sg!r}",f"IMU.WarmSigmaAcc: {sa!r}",f"IMU.WarmRefine: {int(bool(warm.get('refine')))}"])


def run(processing,output,runner,vocabulary=None,mode="stereo_imu",comparison_id=None,realtime=True,allow_unaccepted=False,
        backend="orbslam3",backend_config=None,timeout_s=None,start_s=0.0,imu_noise_scale=1.0,imu_warm=None):
    import yaml
    processing,output=Path(processing).resolve(),Path(output).resolve()
    if backend not in BACKENDS: raise ValueError(f"unknown backend {backend}")
    if backend=="orbslam3" and vocabulary is None: raise ValueError("ORB-SLAM3 needs its vocabulary")
    if backend=="openvins" and (mode!="stereo_imu" or backend_config is None):
        raise ValueError("OpenVINS runs stereo_imu only, from a make_config.py directory")
    if backend=="droid" and (mode!="stereo" or backend_config is None):
        raise ValueError("DROID-SLAM runs stereo only (visual), from a make_config.py directory")
    if imu_warm and (backend!="orbslam3" or mode!="stereo_imu"):
        raise ValueError("the IMU warm start is an ORB-SLAM3 stereo_imu option (warm-start build)")
    runtime=(verify_python_runtime(runner) if backend=="droid" else verify_artifact_runtime(runner) if backend=="basalt"
        else verify_runtime(runner,vocabulary))
    metadata=json.loads((processing/"processing.json").read_text())
    frames,pairs,imu=validate_inputs(processing,require_imu=mode=="stereo_imu")
    pairs_total=len(pairs)
    if start_s:
        # Start-up stress tests: begin the replay start_s after the first pair (same tables, recorded in run.json).
        if start_s<0: raise ValueError("start offset must be nonnegative")
        first=pairs[0]["timestamp_ns"]+int(round(start_s*1e9))
        pairs=[q for q in pairs if q["timestamp_ns"]>=first]
        if len(pairs)<10: raise ValueError("start offset leaves fewer than 10 pairs")
        imu=[s for s in imu if s["timestamp_ns"]>=first-500_000_000]
    if not metadata.get("calibration_path"):
        raise ValueError("validated camera/IMU calibration is unavailable")
    calibration=(processing/metadata["calibration_path"]).resolve()
    model=yaml.safe_load((calibration/"calibration.yaml").read_text())
    accepted=("provider_supplied","validated")+(("kalibr_unaccepted",) if allow_unaccepted else ())
    if model["calibration_status"] not in accepted:
        raise ValueError("calibration is not validated")
    if backend!="orbslam3": backend_config=backend_config_dir(backend_config,metadata["calibration_id"])
    if backend=="basalt" and json.loads((backend_config/"source.json").read_text())["use_imu"]!=(mode=="stereo_imu"):
        raise ValueError("Basalt configuration does not match the mode: VIO profiles need stereo_imu, the vo profile stereo")
    output.mkdir(parents=True,exist_ok=False)
    incomplete=output/"INCOMPLETE"; incomplete.write_text("SLAM run unfinished\n")
    if backend=="openvins":
        # The run keeps its own copy: OpenVINS resolves chain files and masks relative to it.
        shutil.copytree(backend_config,output/"backend_config"); settings=output/"backend_config/estimator_config.yaml"
        command=[str(Path(runner).resolve()),str(settings),str(output/"pairs.tsv"),str(output/"imu.tsv"),str(output)]
        kinds=("causal",)
    elif backend=="droid":
        shutil.copytree(backend_config,output/"backend_config"); settings=output/"backend_config/droid.json"
        command=[runtime["python"],str(Path(runner).resolve()),str(settings),str(output/"pairs.tsv"),str(output),
            runtime["weights"],runtime["droid_source"]]
        kinds=("refined",)
    elif backend=="basalt":
        shutil.copytree(backend_config,output/"backend_config"); settings=output/"backend_config/vio_config.json"
        command=[sys.executable,str(Path(runner).resolve()),str(output/"backend_config"),str(output/"pairs.tsv"),str(output/"imu.tsv"),
            str(output),runtime["binary"],"8"]
        kinds=("causal",)
    else:
        settings=calibration/"orb.yaml"
        if imu_noise_scale!=1.0 or imu_warm:
            # Noise sweeps and warm starts: a modified copy of orb.yaml lives in the run; the import and calibration
            # id are unchanged.
            if imu_noise_scale<=0: raise ValueError("IMU noise scale must be positive")
            lines=[]
            for line in settings.read_text().splitlines():
                key=line.split(":")[0].strip()
                if key in ("IMU.NoiseGyro","IMU.NoiseAcc","IMU.GyroWalk","IMU.AccWalk"):
                    line=f"{key}: {float(line.split(':',1)[1])*imu_noise_scale!r}"
                if key.startswith("IMU.Warm"): raise ValueError("calibration orb.yaml already has warm-start keys")
                lines.append(line)
            if imu_warm: lines+=warm_start_settings(imu_warm)
            settings=output/"orb.yaml"; settings.write_text("\n".join(lines)+"\n")
        command=[str(Path(runner).resolve()),str(Path(vocabulary).resolve()),str(settings),
            mode,str(output/"pairs.tsv"),str(output/"imu.tsv"),str(calibration/"rect_rotation.txt"),str(output),"1" if realtime else "0"]
        kinds=("causal","refined")
    run_id=uuid.uuid4().hex; episode_id=metadata["episode_id"]; clock=metadata["clock_domain"]
    frame_index={f["frame_id"]:f for f in frames}
    with (output/"pairs.tsv").open("w") as f:
        writer=csv.writer(f,delimiter="\t",lineterminator="\n"); writer.writerow(["pair_id","timestamp_ns","left","right"])
        for p in pairs:
            paths=[str(processing/frame_index[p[k]]["image_path"]) for k in ("left_frame_id","right_frame_id")]
            if any(any(c in v for c in ("\t","\n","\r")) for v in paths): raise ValueError("unsupported path delimiter")
            writer.writerow([p["pair_id"],p["timestamp_ns"],*paths])
    with (output/"imu.tsv").open("w") as f:
        writer=csv.writer(f,delimiter="\t",lineterminator="\n"); writer.writerow(["timestamp_ns","gx","gy","gz","ax","ay","az"])
        for s in imu: writer.writerow([s[k] for k in ["timestamp_ns","gx_rad_s","gy_rad_s","gz_rad_s","ax_m_s2","ay_m_s2","az_m_s2"]])
    manifest=dict(schema_version=1,status="running",run_id=run_id,episode_id=episode_id,backend=backend,
        sensor_mode=mode,comparison_id=comparison_id,processing=str(processing),
        start_offset_s=start_s,pairs_skipped_at_start=pairs_total-len(pairs),
        input_hashes={p.name:digest(p) for p in processing.glob("*.parquet")},
        binary_sha256=digest(runner),vocabulary_sha256=digest(vocabulary) if vocabulary is not None else None,runtime_check=runtime,
        calibration_id=metadata["calibration_id"],calibration_status=model["calibration_status"],
        settings_sha256=digest(settings),
        backend_config_hashes={str(p.relative_to(output)):digest(p) for p in sorted((output/"backend_config").rglob("*")) if p.is_file()}
            if backend!="orbslam3" else None,
        imu_configuration=({k:(v*imu_noise_scale if k in ("NoiseGyro","NoiseAcc","GyroWalk","AccWalk") else v) for k,v in model["imu_noise"].items()}
            if model.get("imu_noise") else None) if mode=="stereo_imu" else None,
        imu_noise_scale=imu_noise_scale,imu_warm_start=imu_warm,
        replay_policy=("serial, IMU-gated, unpaced" if backend=="openvins" else "offline, strided tracking then full fill"
            if backend=="droid" else "offline EuRoC replay at the configuration's image size, unpaced" if backend=="basalt"
            else "source-rate" if realtime else "unpaced"),
        accepted_for_dataset=False,
        final_origin=("filter estimate at each frame; no smoothing, loop closure or scale correction" if backend=="openvins"
            else "final global BA, then filled; translations scaled by rectified baseline / DROID's assumed 0.1 m"
            if backend=="droid" else "fixed-lag smoother estimate at each frame; no loop closure or scale correction"
            if backend=="basalt" else "native final map; no implicit concatenation or scale correction"))
    json_write(output/"run.json",manifest)
    started=time.monotonic()
    try:
        with (output/"backend.log").open("w") as log:
            result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=timeout_s or default_timeout(backend,pairs))
        if result.returncode: raise RuntimeError(f"{backend} exited {result.returncode}; inspect {output/'backend.log'}")
    except BaseException as exc:
        manifest.update(status="failed",error=str(exc),elapsed_s=time.monotonic()-started)
        json_write(output/"run.json",manifest)
        raise
    manifest["elapsed_s"]=time.monotonic()-started
    state_names={-1:"not_initialized",0:"not_initialized",1:"not_initialized",2:"tracking",3:"recently_lost",4:"lost"}
    pose_tables={}; events=[]
    for kind in kinds:
        with (output/(kind+".tsv")).open() as f: records=list(csv.DictReader(f,delimiter="\t"))
        if [r["pair_id"] for r in records]!=[p["pair_id"] for p in pairs]: raise ValueError("backend pair correspondence mismatch")
        converted=[]; previous=None
        for p,r in zip(pairs,records):
            if int(r["timestamp_ns"])!=p["timestamp_ns"]: raise ValueError("backend timestamp precision lost")
            valid=r["pose_valid"]=="1"; state=int(r["backend_state"])
            numeric={k:float(r[k]) if valid else None for k in ("tx_m","ty_m","tz_m","qx","qy","qz","qw")}
            if valid:
                q=np.array([numeric[k] for k in ("qx","qy","qz","qw")])
                if not np.isfinite(list(numeric.values())).all() or abs(np.linalg.norm(q)-1)>1e-3:
                    raise ValueError("invalid backend pose")
            revision=r["revision"] if kind=="causal" else "final"
            map_id=r["map_id"]
            converted.append(dict(run_id=run_id,pair_id=p["pair_id"],timestamp_ns=p["timestamp_ns"],map_id=map_id,
                revision_id=revision,parent_frame=f"map:{map_id}:{revision}",child_frame="camera_left_raw_optical",
                **numeric,tracking_state=state_names.get(state,"backend_error"),backend_state=state,pose_valid=valid,
                invalid_reason=None if valid else ("backend_pose_unavailable" if state==2 else state_names.get(state,"unsupported_backend_state")),
                tracked_map_points=None,processing_ms=float(r["processing_ms"]),
                imu_status="disabled" if mode=="stereo" else ("initialized" if r["imu_initialized"]=="1" else "initializing"),
                pose_source=backend))
            current=(map_id,revision)
            if current!=previous:
                events.append(dict(kind="map_snapshot",trajectory=kind,pair_id=p["pair_id"],timestamp_ns=str(p["timestamp_ns"]),
                    map_id=map_id,revision_id=revision,previous=list(previous) if previous else None))
            previous=current
        write_table(output/("poses_"+kind+".parquet"),"poses",converted,episode_id,clock)
        pose_tables[kind]=converted
    imu_times=[s["timestamp_ns"] for s in imu]; diagnostics=[]
    for i,p in enumerate(pairs):
        start=pairs[max(0,i-1)]["timestamp_ns"]
        ts=imu_times[max(0,bisect_right(imu_times,start)-1):bisect_left(imu_times,p["timestamp_ns"])+1] if mode=="stereo_imu" else []
        diagnostics.append(dict(run_id=run_id,pair_id=p["pair_id"],timestamp_ns=p["timestamp_ns"],sample_count=len(ts),
            first_sample_ns=ts[0] if ts else None,last_sample_ns=ts[-1] if ts else None,
            max_gap_ns=max((b-a for a,b in zip(ts,ts[1:])),default=None)))
    write_table(output/"imu_diagnostics.parquet","imu_diagnostics",diagnostics,episode_id,clock)
    quality=dict(attempted_pairs=len(pairs),sensor_mode=mode,elapsed_s=manifest["elapsed_s"])
    for kind,poses in pose_tables.items():
        valid=sum(p["pose_valid"] for p in poses)
        initialized=sum(p["pose_valid"] and p["imu_status"]=="initialized" for p in poses)
        quality[kind]=dict(valid_poses=valid,visual_coverage=valid/len(pairs),initialized_inertial_coverage=initialized/len(pairs),
            map_ids=sorted({p["map_id"] for p in poses}),processing_ms_p95=float(np.percentile([p["processing_ms"] for p in poses],95)),
            motion=motion_statistics(poses))
        gt=processing.parent.parent/"raw/groundtruth.csv"
        if gt.exists(): quality[kind]["groundtruth"]=position_error(poses,gt,model["T_imu_left"])
    (output/"events.jsonl").write_text("".join(json.dumps(e)+"\n" for e in events))
    json_write(output/"quality.json",quality)
    manifest["status"]="complete"; json_write(output/"run.json",manifest); incomplete.unlink()
    return quality


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("processing",type=Path); p.add_argument("output",type=Path)
    p.add_argument("--backend",choices=BACKENDS,default="orbslam3")
    p.add_argument("--runner",type=Path,required=True); p.add_argument("--vocabulary",type=Path,help="ORB-SLAM3 only")
    p.add_argument("--backend-config",type=Path,help="OpenVINS/DROID/Basalt: directory written by slam/<backend>/make_config.py")
    p.add_argument("--mode",choices=["stereo_imu","stereo"],default="stereo_imu")
    p.add_argument("--comparison-id"); p.add_argument("--unpaced",action="store_true")
    p.add_argument("--timeout-s",type=float,help="backend time limit (default depends on backend)")
    p.add_argument("--allow-unaccepted-calibration",action="store_true",help="also run on a kalibr_unaccepted calibration (diagnostic)")
    p.add_argument("--start-s",type=float,default=0.0,help="begin the replay this many seconds after the first pair (start-up stress tests)")
    p.add_argument("--imu-noise-scale",type=float,default=1.0,help="ORB-SLAM3 only: multiply the four IMU noise densities (noise sweeps)")
    p.add_argument("--imu-warm-start",type=Path,metavar="BIAS_JSON",
                   help="ORB-SLAM3 warm-start build, stereo_imu: start every map from this calibrated IMU bias (slam/orbslam3/imu_bias.py)")
    p.add_argument("--warm-sigma-gyro",type=float,help="override the bias file's gyro prior sigma, rad/s")
    p.add_argument("--warm-sigma-acc",type=float,help="override the bias file's accelerometer prior sigma, m/s^2")
    p.add_argument("--warm-refine",action="store_true",help="keep VIBA 1 and 2, with the warm prior (default: skipped)")
    a=p.parse_args()
    warm=None
    if a.imu_warm_start:
        warm=json.loads(a.imu_warm_start.read_text())
        warm=dict(gyro_bias_rad_s=warm["gyro_bias_rad_s"],acc_bias_m_s2=warm["acc_bias_m_s2"],
                  sigma_gyro_rad_s=a.warm_sigma_gyro or warm["sigma_gyro_rad_s"],sigma_acc_m_s2=a.warm_sigma_acc or warm["sigma_acc_m_s2"],
                  refine=a.warm_refine,bias_file=str(a.imu_warm_start.resolve()),bias_file_sha256=digest(a.imu_warm_start))
    elif a.warm_sigma_gyro or a.warm_sigma_acc or a.warm_refine: p.error("--warm-* options need --imu-warm-start")
    print(json.dumps(run(a.processing,a.output,a.runner,a.vocabulary,a.mode,a.comparison_id,not a.unpaced,
        a.allow_unaccepted_calibration,a.backend,a.backend_config,a.timeout_s,a.start_s,a.imu_noise_scale,warm),indent=2))
