#!/usr/bin/env python3
"""Export native board MCAP to timestamped, unrectified stereo images.

Requires the vendor visio_schema SDK, mcap, PyAV, and OpenCV. No hardware access.
Camera 1 is physical left; camera 0 is physical right. Never rotate implicitly.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from fractions import Fraction
from pathlib import Path


def pair_frames(left, right, tolerance_ns):
    """Pair by source sequence, then verify acquisition times independently."""
    pairs = []
    rejected = []
    for seq in sorted(left.keys() & right.keys(), key=lambda s: left[s]["timestamp_ns"]):
        l, r = left[seq], right[seq]
        skew = r["timestamp_ns"] - l["timestamp_ns"]
        if abs(skew) > tolerance_ns:
            rejected.append(seq)
        else:
            pairs.append({"sequence": seq, "timestamp_ns": l["timestamp_ns"],
                          "right_timestamp_ns": r["timestamp_ns"], "skew_ns": skew,
                          "left": l["path"], "right": r["path"]})
    return pairs, rejected


def check_order(previous, sequence, timestamp_ns):
    """Fail closed on duplicates/restarts; callers must split such recordings."""
    if previous is None:
        return 0
    prev_seq, prev_ns = previous
    delta = (sequence - prev_seq) % (1 << 32)
    if timestamp_ns <= prev_ns or delta == 0 or delta >= (1 << 31):
        raise ValueError("duplicate or regressing camera sequence/timestamp; split recording at restart")
    return delta - 1


def write_csv(path, columns, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def export_recording(source, output, tolerance_ns=1_000_000):
    import av
    import cv2
    from mcap.reader import make_reader
    from mcap_protobuf import payload_type
    from google.protobuf.json_format import MessageToDict

    if tolerance_ns < 0:
        raise ValueError("pair tolerance must be nonnegative")
    source = Path(source).resolve()
    # Vendor parts first, then ECHO's IMU daemon parts (a second recorder source).
    sources = (sorted(source.glob("board_*.mcap")) + sorted(source.glob("imu_daemon_*.mcap"))) if source.is_dir() else [source]
    if not sources or not all(p.is_file() for p in sources):
        raise ValueError(f"recording does not exist: {source}")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    # A failed export deliberately retains its inputs/partial images for diagnosis.
    marker = output / "INCOMPLETE"
    marker.write_text("Do not use until export completes and manifest.json exists.\n")
    states = {}
    frame_rows = []
    for side, topic in (("left", "/ego/camera/1"), ("right", "/ego/camera/0")):
        (output / side).mkdir()
        states[topic] = dict(side=side, decoder=av.CodecContext.create("hevc", "r"),
                             metadata={}, decoded={}, previous=None, dimensions=None,
                             packets=0, missing_sequences=0, decode_errors=0,
                             envelope_mismatches=0)

    def receive(st, frames):
        for frame in frames:
            if frame.pts is None or frame.time_base is None:
                raise ValueError("decoder returned a frame without source PTS")
            ns_fraction = frame.pts * frame.time_base * 1_000_000_000
            if ns_fraction.denominator != 1:
                raise ValueError("decoder lost nanosecond PTS precision")
            ns = int(ns_fraction)
            metadata = st["metadata"].pop(ns, None)
            if metadata is None:
                raise ValueError("decoded frame has no unique source packet")
            seq = metadata["source_sequence"]
            dims = [frame.width, frame.height]
            if st["dimensions"] not in (None, dims):
                raise ValueError("camera resolution changed; split recording")
            st["dimensions"] = dims
            path = f"{st['side']}/{ns}.png"
            if not cv2.imwrite(str(output / path), frame.to_ndarray(format="gray")):
                raise OSError(f"failed to write {path}")
            st["decoded"][seq] = dict(timestamp_ns=ns, path=path)
            metadata.update(image_path=path, decode_status="decoded", width=frame.width, height=frame.height)

    def messages():
        for part in sources:
            with part.open("rb") as f:
                for schema, channel, msg in make_reader(f, validate_crcs=True).iter_messages(log_time_order=False):
                    yield part, schema, channel, msg

    calibration = []
    imu_count = 0
    imu_previous = None
    imu_columns = ["timestamp_ns", "batch_sequence", "envelope_ns",
                   "gx", "gy", "gz", "ax", "ay", "az",
                   "chip_ticks", "read_us", "flags", "temp_raw"]
    vendor_rows = []      # /ego/imu/0/raw, SI as streamed by the vendor firmware
    daemon = None         # imu_readers.DaemonAccumulator for ECHO's imu_daemon stream
    if True:
        # Physical record order is essential: sorting by log time can conceal a
        # device clock reset. The SDK read_mcap defaults to sorting by log time.
        for part, schema, channel, msg in messages():
            topic = channel.topic
            if topic in ("/echo/imu/0/raw", "/echo/imu/0/info"):
                if daemon is None:
                    from imu_readers import DaemonAccumulator
                    daemon = DaemonAccumulator()
                if schema is None or schema.name != "echo.capture.CapturedSample":
                    raise ValueError(f"unexpected schema on {topic}")
                wrapped = payload_type(schema.name, schema.data).FromString(msg.data)
                daemon.feed(wrapped.payload, msg.log_time, topic == "/echo/imu/0/raw")
                continue
            if topic == "/echo/capture/receipt":
                from capture_core import capture_type
                Sample, _ = capture_type()
                receipt = Sample.FromString(msg.data)
                if receipt.stream_id in states:
                    st = states[receipt.stream_id]
                    if st.get("last_row") and st["last_row"]["source_sequence"] == receipt.source_sequence:
                        st["last_row"].update(host_receive_ns=receipt.host_receive_ns,
                            recorder_sequence=receipt.recorder_sequence,clock_segment_id=receipt.clock_segment_id)
                continue
            if topic not in states and topic != "/ego/imu/0/raw" and not topic.endswith(("/intrinsics", "/extrinsics")):
                continue
            if schema is None or channel.message_encoding != "protobuf":
                raise ValueError(f"missing protobuf schema on {topic}")
            payload = payload_type(schema.name,schema.data).FromString(msg.data)
            if topic in states:
                if schema.name != "foxglove.CompressedVideo" or payload.format not in ("h265", "hevc"):
                    raise ValueError(f"unsupported video schema/codec on {topic}")
                st = states[topic]
                ns = payload.timestamp.ToNanoseconds()
                st["missing_sequences"] += check_order(st["previous"], msg.sequence, ns)
                st["previous"] = (msg.sequence, ns)
                st["packets"] += 1
                st["envelope_mismatches"] += int(msg.log_time != ns)
                if msg.sequence in st["decoded"]:
                    raise ValueError("sequence reused; split recording before sequence wrap")
                row = dict(stream_id=topic,recorder_sequence=st["packets"]-1,
                           source_sequence=msg.sequence,timestamp_ns=ns,envelope_ns=msg.log_time,
                           host_receive_ns=None,clock_segment_id="0",image_path=None,
                           decode_status="undecoded",width=None,height=None,raw_file=part.name)
                frame_rows.append(row); st["last_row"] = row
                st["metadata"][ns] = row
                packet = av.Packet(payload.data)
                packet.pts = ns
                packet.time_base = Fraction(1, 1_000_000_000)
                try:
                    frames = st["decoder"].decode(packet)
                except av.error.InvalidDataError:
                    st["decode_errors"] += 1
                    continue
                receive(st, frames)
            elif topic == "/ego/imu/0/raw":
                base = payload.first_sample_time.ToNanoseconds()
                for sample in payload.samples:
                    ns = base + sample.t_offset_ns
                    if imu_previous is not None and ns <= imu_previous:
                        raise ValueError("IMU timestamp duplicate/reset; split recording")
                    imu_previous = ns
                    g, a = sample.angular_velocity, sample.linear_acceleration
                    vendor_rows.append([ns, msg.sequence, msg.log_time, g.x, g.y, g.z, a.x, a.y, a.z, "", "", "", ""])
            else:
                calibration.append(dict(topic=topic, sequence=msg.sequence,
                                        envelope_ns=msg.log_time,
                                        payload=MessageToDict(payload, preserving_proto_field_name=True)))
    imu_source_report = dict(imu_source="vendor", vendor_imu_samples=len(vendor_rows))
    if daemon is not None:
        # ECHO's daemon is the IMU; any vendor IMU topic (a different chip) is recorded but ignored.
        from imu_readers import EVIDENCE_FILE
        d = daemon.finish()
        rows = [[int(t), int(q), int(e), *map(float, v), int(k), int(r), int(f), int(c)] for t, q, e, v, k, r, f, c in
                zip(d["t_ns"], d["sequence"], d["envelope_ns"], d["values"], d["chip_ticks"], d["read_us"], d["flags"], d["temp_raw"])]
        imu_source_report = dict(imu_source="echo_imu_daemon", vendor_imu_samples_ignored=len(vendor_rows),
                                 registers=d["info"], clock_fit=d["fit"], samples=d["samples"], flagged_samples=int((d["flags"] != 0).sum()),
                                 units=dict(gyro="rad/s", acceleration="m/s^2", scale_from="LSM6DSV register readback (CTRL6 FS_G, CTRL8 FS_XL), ST lsm6dsv_reg.c sensitivities"),
                                 timestamp="board CLOCK_MONOTONIC ns from the chip tick fit (imu_clock.py); chip_ticks and read_us columns are the raw inputs",
                                 batch_sequence="daemon sample sequence", counters=d["counters"], units_evidence_file=EVIDENCE_FILE)
        (output / "imu_source.json").write_text(json.dumps(imu_source_report, indent=2) + "\n")
        (output / EVIDENCE_FILE).write_text(json.dumps(d["units_evidence"], indent=2) + "\n")
    else:
        rows = vendor_rows
    write_csv_rows = rows
    with (output / "imu_raw.csv").open("w", newline="") as imuf:
        writer = csv.writer(imuf)
        writer.writerow(imu_columns)
        writer.writerows(write_csv_rows)
    imu_count = len(rows)
    for st in states.values():
        receive(st, st["decoder"].decode(None))
    left, right = states["/ego/camera/1"], states["/ego/camera/0"]
    pairs, rejected = pair_frames(left["decoded"], right["decoded"], tolerance_ns)
    if not pairs:
        raise ValueError("no decoded stereo pairs within timestamp tolerance")
    if left["dimensions"] != right["dimensions"]:
        raise ValueError("left/right resolution mismatch")
    write_csv(output / "pairs.csv", list(pairs[0]), pairs)
    write_csv(output / "frames.csv", list(frame_rows[0]), frame_rows)
    (output / "calibration_messages.json").write_text(json.dumps(calibration, indent=2) + "\n")
    digest = hashlib.sha256()
    source_reports = []
    for part in sources:
        part_digest = hashlib.sha256()
        with part.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk); part_digest.update(chunk)
        source_reports.append(dict(path=str(part),sha256=part_digest.hexdigest()))
    report = dict(format_version=1, source=str(source), source_sha256=digest.hexdigest(),
                  image_transform="gray only; no rotation, resize or rectification",
                  mapping={"left": "/ego/camera/1", "right": "/ego/camera/0"},
                  timestamp_semantics="camera payload nanoseconds; pair time is left camera time",
                  pair_tolerance_ns=tolerance_ns, pairs=len(pairs),
                  first_timestamp_ns=pairs[0]["timestamp_ns"],
                  last_timestamp_ns=pairs[-1]["timestamp_ns"],
                  max_abs_skew_ns=max(abs(p["skew_ns"]) for p in pairs),
                  rejected_skew_sequences=rejected, imu_samples=imu_count,
                  imu_status="raw values only; units, axes, timing and extrinsics not validated",
                  imu_source=imu_source_report["imu_source"], imu_source_report=imu_source_report,
                  calibration_messages=len(calibration), calibration_validated=False,
                  versions=dict(pyav=av.__version__, opencv=cv2.__version__), sources=source_reports, streams={})
    for topic, st in states.items():
        report["streams"][topic] = {k: st[k] for k in
            ("packets", "dimensions", "missing_sequences", "decode_errors", "envelope_mismatches")}
        report["streams"][topic].update(decoded=len(st["decoded"]),
                                      undecoded_packets=len(st["metadata"]),
                                      unpaired_decoded=len(st["decoded"]) - len(pairs))
    (output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    marker.unlink()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("output", type=Path, help="new directory (never overwritten)")
    parser.add_argument("--pair-tolerance-ns", type=int, default=1_000_000)
    args = parser.parse_args()
    print(json.dumps(export_recording(args.recording, args.output, args.pair_tolerance_ns), indent=2))


if __name__ == "__main__":
    main()
