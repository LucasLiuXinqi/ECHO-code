"""Shared, versioned offline tables used by reference and board importers."""
from __future__ import annotations

from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
from artifact_io import digest, json_write

VERSION = 1
COMMON = [("schema_version", pa.int32()), ("episode_id", pa.string()),
          ("clock_domain", pa.string()), ("clock_segment_id", pa.string())]
S, I, F, B = pa.string(), pa.int64(), pa.float64(), pa.bool_()
SCHEMAS = {
    "frames": COMMON + [("frame_id", S), ("stream_id", S), ("recorder_sequence", I),
        ("source_sequence", I), ("timestamp_ns", I), ("envelope_ns", I),
        ("host_receive_ns", I), ("aligned_timestamp_ns", I), ("image_path", S),
        ("width", I), ("height", I), ("decode_status", S), ("raw_file", S)],
    "stereo_pairs": COMMON + [("pair_id", S), ("left_frame_id", S),
        ("right_frame_id", S), ("timestamp_ns", I), ("right_timestamp_ns", I),
        ("skew_ns", I), ("calibration_id", S), ("preprocess_id", S)],
    "imu_raw": COMMON + [("sample_id", S), ("batch_sequence", I), ("timestamp_ns", I),
        ("envelope_ns", I), ("gx", F), ("gy", F), ("gz", F), ("ax", F), ("ay", F), ("az", F)],
    "imu": COMMON + [("sample_id", S), ("batch_sequence", I), ("timestamp_ns", I),
        ("original_timestamp_ns", I), ("aligned_timestamp_ns", I),
        ("gx_rad_s", F), ("gy_rad_s", F), ("gz_rad_s", F),
        ("ax_m_s2", F), ("ay_m_s2", F), ("az_m_s2", F), ("frame_id", S),
        ("calibration_id", S), ("valid", B)],
    "poses": COMMON + [("run_id", S), ("pair_id", S), ("timestamp_ns", I),
        ("map_id", S), ("revision_id", S), ("parent_frame", S), ("child_frame", S),
        ("tx_m", F), ("ty_m", F), ("tz_m", F), ("qx", F), ("qy", F), ("qz", F), ("qw", F),
        ("tracking_state", S), ("backend_state", I), ("pose_valid", B),
        ("invalid_reason", S), ("tracked_map_points", I), ("processing_ms", F),
        ("imu_status", S), ("pose_source", S)],
    "imu_diagnostics": COMMON + [("run_id", S), ("pair_id", S), ("timestamp_ns", I),
        ("sample_count", I), ("first_sample_ns", I), ("last_sample_ns", I), ("max_gap_ns", I)],
}


def write_table(path, name, rows, episode_id, clock_domain):
    schema = pa.schema(SCHEMAS[name], metadata={b"echo.schema_version": b"1"})
    columns = set(schema.names)
    enriched = []
    for row in rows:
        unknown = set(row) - columns
        if unknown: raise ValueError(f"unknown {name} columns: {unknown}")
        enriched.append(dict(schema_version=VERSION, episode_id=episode_id,
                             clock_domain=clock_domain, clock_segment_id="0", **row))
    pq.write_table(pa.Table.from_pylist(enriched, schema=schema), path, compression="zstd")


def rows(path):
    return pq.read_table(path).to_pylist()


def validate_inputs(processing, require_imu=True, max_imu_gap_ns=20_000_000):
    """Validate replay inputs before spawning an estimator."""
    import math
    processing = Path(processing)
    frames = rows(processing / "frames.parquet")
    pairs = rows(processing / "stereo_pairs.parquet")
    frame_index = {f["frame_id"]: f for f in frames}
    if len(frame_index) != len(frames): raise ValueError("duplicate frame identity")
    if not pairs: raise ValueError("no stereo pairs")
    previous = None
    ids = set()
    for pair in pairs:
        ns = pair["timestamp_ns"]
        if pair["pair_id"] in ids or (previous is not None and ns <= previous):
            raise ValueError("duplicate/regressing pair identity or time")
        ids.add(pair["pair_id"]); previous = ns
        left, right = frame_index[pair["left_frame_id"]], frame_index[pair["right_frame_id"]]
        if left["stream_id"] == right["stream_id"]: raise ValueError("pair uses one camera twice")
        for frame in (left, right):
            if frame["decode_status"] != "decoded" or not frame["image_path"]:
                raise ValueError("pair references undecoded frame")
            path = (processing / frame["image_path"]).resolve()
            if not path.is_relative_to(processing.resolve()) or not path.is_file():
                raise ValueError("missing image or image outside processing directory")
        if left["timestamp_ns"] != ns or right["timestamp_ns"] != pair["right_timestamp_ns"]:
            raise ValueError("pair/source timestamp mismatch")
        if pair["skew_ns"] != right["timestamp_ns"] - ns: raise ValueError("incorrect pair skew")
        if abs(pair["skew_ns"]) > 1_000_000: raise ValueError("stereo skew exceeds 1 ms")
        if (left["width"], left["height"]) != (right["width"], right["height"]):
            raise ValueError("stereo image dimensions differ")
    imu = rows(processing / "imu.parquet") if (processing / "imu.parquet").exists() else []
    if require_imu:
        if not imu: raise ValueError("normalized IMU unavailable; units/calibration must be validated")
        previous = None
        for sample in imu:
            if not sample["valid"]: raise ValueError("invalid IMU sample")
            ns = sample["timestamp_ns"]
            if previous is not None and not 0 < ns - previous <= max_imu_gap_ns:
                raise ValueError("IMU duplicate, regression or excessive gap")
            if not all(math.isfinite(sample[k]) for k in ["gx_rad_s", "gy_rad_s", "gz_rad_s", "ax_m_s2", "ay_m_s2", "az_m_s2"]):
                raise ValueError("nonfinite IMU sample")
            previous = ns
        if imu[0]["timestamp_ns"] > pairs[0]["timestamp_ns"] or imu[-1]["timestamp_ns"] < pairs[-1]["timestamp_ns"]:
            raise ValueError("IMU does not cover camera boundaries")
    return frames, pairs, imu
