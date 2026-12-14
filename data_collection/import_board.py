#!/usr/bin/env python3
"""Convert a finalized native MCAP episode into the same tables as EuRoC.

Raw IMU is always preserved. With --calibration (a kalibr_to_slam.py directory) the
calibration is copied into the episode, IMU samples are scaled to SI and moved onto the
camera clock (t_cam = t_imu - offset) as imu.parquet, and pairs outside IMU coverage are
dropped. If the calibration records an accelerometer delay, the same accel/gyro alignment is
applied (only for the firmware and board config it was measured on). Without it, normalized IMU and SLAM admission stay unavailable.
"""
import argparse
import csv
import json
from pathlib import Path
import shutil
import yaml
from slam_data import digest, json_write, write_table
from visio_to_stereo import export_recording


def install_calibration(episode,source):
    """Copy a calibration directory into episode/calibration/<id>; return (id, model)."""
    source=Path(source).resolve(); calibration_id=digest(source/"orb.yaml")
    model=yaml.safe_load((source/"calibration.yaml").read_text())
    if model.get("calibration_id")!=calibration_id: raise ValueError("calibration.yaml does not match its orb.yaml")
    target=episode/"calibration"/calibration_id
    if target.exists():
        if digest(target/"calibration.yaml")!=digest(source/"calibration.yaml"): raise ValueError("different calibration under the same ID")
    else: shutil.copytree(source,target)
    return calibration_id,model


def import_episode(episode,processing_id,calibration=None,firmware=None,config=None):
    episode=Path(episode).resolve()
    manifest=json.loads((episode/"episode.json").read_text())
    if manifest["status"]!="complete" or (episode/"INCOMPLETE").exists():
        raise ValueError("episode incomplete; use the diagnostic exporter directly")
    for info in manifest["files"]:
        path=(episode/info["path"]).resolve()
        if not path.is_relative_to(episode) or path.stat().st_size!=info["bytes"] or digest(path)!=info["sha256"]:
            raise ValueError("raw file differs from finalized manifest")
    if not processing_id or Path(processing_id).name!=processing_id: raise ValueError("invalid processing ID")
    output=episode/"derived"/processing_id
    calibration_id,model=install_calibration(episode,calibration) if calibration else (None,None)
    report=export_recording(episode/"raw",output)
    marker=output/"INCOMPLETE"; marker.write_text("canonical tables unfinished\n")
    episode_id=manifest["episode_id"]; frames=[]; by_sequence={}
    with (output/"frames.csv").open() as f:
        for raw in csv.DictReader(f):
            topic=raw["stream_id"]; side="left" if topic=="/ego/camera/1" else "right"
            ordinal=int(raw["recorder_sequence"]); frame_id=f"{side}:{ordinal}"
            frame=dict(frame_id=frame_id,stream_id=topic,recorder_sequence=ordinal,source_sequence=int(raw["source_sequence"]),
                timestamp_ns=int(raw["timestamp_ns"]),envelope_ns=int(raw["envelope_ns"]),
                host_receive_ns=int(raw["host_receive_ns"]) if raw["host_receive_ns"] else None,
                aligned_timestamp_ns=None,image_path=raw["image_path"] or None,
                width=int(raw["width"]) if raw["width"] else None,height=int(raw["height"]) if raw["height"] else None,
                decode_status=raw["decode_status"],raw_file="raw/"+raw["raw_file"])
            frames.append(frame)
            if frame["decode_status"]=="decoded": by_sequence[(side,frame["source_sequence"])]=frame_id
    pairs=[]
    with (output/"pairs.csv").open() as f:
        for raw in csv.DictReader(f):
            sequence=int(raw["sequence"])
            pairs.append(dict(pair_id=f"pair:{len(pairs)}",left_frame_id=by_sequence[("left",sequence)],
                right_frame_id=by_sequence[("right",sequence)],timestamp_ns=int(raw["timestamp_ns"]),
                right_timestamp_ns=int(raw["right_timestamp_ns"]),skew_ns=int(raw["skew_ns"]),
                calibration_id=None,preprocess_id="native-gray"))
    imu=[]
    with (output/"imu_raw.csv").open() as f:
        for raw in csv.DictReader(f):
            imu.append(dict(sample_id=f"imu:{len(imu)}",timestamp_ns=int(raw["timestamp_ns"]),
                batch_sequence=int(raw["batch_sequence"]),envelope_ns=int(raw["envelope_ns"]),
                **{k:float(raw[k]) for k in ("gx","gy","gz","ax","ay","az")}))
    tables=[("frames",frames),("stereo_pairs",pairs),("imu_raw",imu)]; extra={}
    if model:
        offset=int(model["imu_time_offset_ns"]); scale=model["imu_scale_to_si"]
        delay=int(model.get("accel_delay_ns") or 0); source=imu
        if delay:  # the calibration was fitted on an accel stream aligned with the gyro; apply the same alignment
            from imu_timing import align_accel,episode_identity
            if episode_identity(episode,firmware,config)!=(model.get("firmware_sha256"),model.get("config_sha256")):
                raise ValueError("episode firmware/config differ from the calibration's; its accelerometer delay does not apply")
            axes=("gx","gy","gz","ax","ay","az")
            stamps,values=align_accel([s["timestamp_ns"] for s in imu],[[s[k] for k in axes] for s in imu],delay)
            source=[dict(s,**dict(zip(axes,map(float,v)))) for s,v in zip(imu,values)]
            if [s["timestamp_ns"] for s in source]!=stamps.tolist(): raise ValueError("accel alignment changed sample identity")
        normalized=[dict(sample_id=s["sample_id"],batch_sequence=s["batch_sequence"],timestamp_ns=s["timestamp_ns"]-offset,
            original_timestamp_ns=s["timestamp_ns"],aligned_timestamp_ns=None,
            **{k:s[r]*f for k,r,f in zip(("gx_rad_s","gy_rad_s","gz_rad_s","ax_m_s2","ay_m_s2","az_m_s2"),("gx","gy","gz","ax","ay","az"),scale)},
            frame_id="imu",calibration_id=calibration_id,valid=True) for s in source]
        first,last=normalized[0]["timestamp_ns"],normalized[-1]["timestamp_ns"]
        inside=lambda p: first<=p["timestamp_ns"] and max(p["timestamp_ns"],p["right_timestamp_ns"])<=last
        covered=[p for p in pairs if inside(p)]; dropped=[p for p in pairs if not inside(p)]
        pairs=[dict(p,pair_id=f"pair:{i}",calibration_id=calibration_id) for i,p in enumerate(covered)]
        tables=[("frames",frames),("stereo_pairs",pairs),("imu_raw",imu),("imu",normalized)]
        extra=dict(imu_time_offset_ns=str(offset),accel_delay_ns=str(delay),pairs_dropped_outside_imu_coverage=len(dropped))
    for name,values in tables:
        write_table(output/(name+".parquet"),name,values,episode_id,"board_source_unvalidated")
    json_write(output/"processing.json",dict(schema_version=1,episode_id=episode_id,source_format="native_mcap",
        source_hashes=report["sources"],clock_domain="board_source_unvalidated",clock_segment_id="0",
        calibration_status=model["calibration_status"] if model else "unvalidated",calibration_id=calibration_id,
        calibration_path=f"../../calibration/{calibration_id}" if model else None,
        normalized_imu_available=bool(model),camera_pairs=len(pairs),imu_samples=len(imu),
        imu_source=report.get("imu_source","vendor"),imu_source_report=report.get("imu_source_report"),
        image_transform=report["image_transform"],decode_report="manifest.json",**extra))
    marker.unlink()
    return output


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("episode",type=Path); p.add_argument("--processing-id",required=True)
    p.add_argument("--calibration",type=Path,help="kalibr_to_slam.py output directory")
    p.add_argument("--firmware-sha256",help="episode firmware when its .launch record is not alongside it")
    p.add_argument("--config-sha256",help="episode board config when its .launch record is not alongside it")
    a=p.parse_args(); print(import_episode(a.episode,a.processing_id,a.calibration,a.firmware_sha256,a.config_sha256))
