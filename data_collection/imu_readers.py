"""Read ECHO's IMU daemon stream out of a finalized episode as SI samples on board time.

One decoding path for every consumer: the export (visio_to_stereo.py), the Kalibr
bag exporter, analyze_imu.py and check_imu_timing.py. An episode recorded with the
daemon says `imu_source == "echo_imu_daemon"` in `episode.json`; any vendor IMU
topic in such an episode is not this chip and must not be read as the IMU.

Units come from the chip's own register readback (info frames), timestamps from an
offline fit of chip ticks to board CLOCK_MONOTONIC (imu_clock.py). The evidence
dict this module builds is what `kalibr_to_slam.py --units-evidence` and
`export_kalibr*.py` consume; values are already SI, so `scale_to_si` is 1.
"""
from __future__ import annotations
from array import array
import json
from pathlib import Path
import numpy as np

DAEMON_TOPICS = ("/echo/imu/0/raw", "/echo/imu/0/info")
DAEMON_RAW_PREFIX = "imu_daemon_"
EVIDENCE_FILE = "imu_units_evidence.json"


def is_daemon_episode(manifest) -> bool:
    return manifest.get("imu_source") == "echo_imu_daemon"


def units_evidence(info, fit) -> dict:
    """Unit, axis and timing evidence for a daemon stream (ChipInfo, ClockFit)."""
    return dict(
        schema_version=1, source="echo_imu_daemon", verified=True,
        # Both clocks are the board's CLOCK_MONOTONIC (camera PTS and the daemon's read
        # times). The camera-IMU offset itself is estimated by Kalibr, and its stability
        # is gate 3 (check_imu_timing.py plus gyro-vs-camera); until then this stays false.
        clock_compatibility_verified=False,
        scale_to_si=[1.0] * 6,
        axis_definition="LSM6DSV native axes as read from the chip FIFO by firmware/imu_daemon "
                        "(same chip and axes as the earlier vendor stream)",
        imu_frame_id="imu",
        registers=info.as_dict(), clock_fit=fit.as_dict(),
        evidence=[
            f"register readback in every info frame: WHO_AM_I=0x{info.who_am_i:02x}, CTRL1/2=0x{info.ctrl1:02x}/0x{info.ctrl2:02x} "
            f"(ODR {info.odr_nominal_hz:g} Hz x {info.freq_scale:.5f}), CTRL6=0x{info.ctrl6:02x} (FS_G code {info.gyro_fs_code}), "
            f"CTRL8=0x{info.ctrl8:02x} (FS_XL code {info.accel_fs_code})",
            f"sensitivities from ST lsm6dsv_reg.c: {info.gyro_rad_s_per_lsb:.9g} rad/s per LSB, {info.accel_m_s2_per_lsb:.9g} m/s^2 per LSB",
            f"timestamps: chip-tick fit to board CLOCK_MONOTONIC, {fit.tick_ns:.3f} ns/tick, read latency p50 {fit.latency_p50_us:.0f} us",
            "values already converted to SI by imu_readers; scale_to_si is therefore 1",
        ])


class DaemonAccumulator:
    """Feed wrapped daemon payloads in recorded order; `finish()` returns compact arrays.

    Keeps typed arrays only (about 60 bytes per sample), not decoded sample objects,
    so multi-hour static runs fit in memory.
    """

    def __init__(self):
        from imu_stream import ImuDecoder
        self.decoder = ImuDecoder()
        self.cols = {k: array("q") for k in ("ticks", "read_us", "envelope_ns", "sequence")}
        self.small = {k: array("i") for k in ("gx", "gy", "gz", "ax", "ay", "az", "temp_raw", "flags")}
        self._held_envelope = 0  # recorder envelope of the sample the decoder is holding back

    def _add(self, samples, envelope_ns):
        c, s = self.cols, self.small
        for x in samples:
            c["ticks"].append(x.chip_ticks); c["read_us"].append(x.read_us)
            c["envelope_ns"].append(envelope_ns); c["sequence"].append(x.sequence)
            s["gx"].append(x.gyro_raw[0]); s["gy"].append(x.gyro_raw[1]); s["gz"].append(x.gyro_raw[2])
            s["ax"].append(x.accel_raw[0]); s["ay"].append(x.accel_raw[1]); s["az"].append(x.accel_raw[2])
            s["temp_raw"].append(x.temp_raw); s["flags"].append(x.flags)

    def feed(self, payload: bytes, envelope_ns: int = 0, is_sample: bool = True):
        """`payload` is one recorded message (a sample, or an info/counter frame).
        The decoder emits a sample only when the next one arrives (it waits for a
        possible flags frame), so emitted samples carry the previous sample's envelope."""
        emitted = self.decoder.feed(payload)
        self._add(emitted, self._held_envelope)
        if is_sample: self._held_envelope = envelope_ns
        self.decoder.events.clear()

    def finish(self) -> dict:
        from imu_clock import fit_board_time, unwrap_ticks
        self._add(self.decoder.flush(), self._held_envelope)
        n = len(self.cols["ticks"])
        if n < 10: raise ValueError("too few IMU daemon samples")
        info = self.decoder.info
        if info is None: raise ValueError("no register readback in the daemon stream; units unknown")
        ticks = unwrap_ticks(np.frombuffer(self.cols["ticks"], dtype=np.int64))
        if np.any(np.diff(ticks) <= 0): raise ValueError("IMU daemon chip ticks regress; split recording")
        period_us = 1e6 / (info.odr_nominal_hz * info.freq_scale)
        board_us, fit = fit_board_time(ticks, np.frombuffer(self.cols["read_us"], dtype=np.int64), period_us)
        raw = np.stack([np.frombuffer(self.small[k], dtype=np.int32) for k in ("gx", "gy", "gz", "ax", "ay", "az")], 1)
        scale = np.array([info.gyro_rad_s_per_lsb] * 3 + [info.accel_m_s2_per_lsb] * 3)
        temp_raw = np.frombuffer(self.small["temp_raw"], dtype=np.int32)
        flags = np.frombuffer(self.small["flags"], dtype=np.int32).astype(np.int64)
        return dict(
            t_ns=np.rint(board_us * 1000).astype(np.int64), values=raw * scale, raw=raw,
            chip_ticks=np.frombuffer(self.cols["ticks"], dtype=np.int64).copy(),
            read_us=np.frombuffer(self.cols["read_us"], dtype=np.int64).copy(),
            envelope_ns=np.frombuffer(self.cols["envelope_ns"], dtype=np.int64).copy(),
            sequence=np.frombuffer(self.cols["sequence"], dtype=np.int64).copy(),
            temp_raw=temp_raw.copy(), temperature_c=temp_raw / 256.0 + 25.0, flags=flags,
            info=info.as_dict(), fit=fit.as_dict(), units_evidence=units_evidence(info, fit), samples=n,
            counters=self.decoder.counters.__dict__ if self.decoder.counters else None,
            resyncs=self.decoder.resync_count)


def daemon_samples(episode, *, verify_hashes=True):
    """Decode a daemon episode. Returns the `DaemonAccumulator.finish()` dict:
    t_ns (board ns), values (n, 6: rad/s, m/s^2), raw LSBs, chip_ticks, read_us,
    temperature_c, flags, info, fit, units_evidence, samples, counters."""
    from mcap.reader import make_reader
    from mcap_protobuf import payload_type
    from artifact_io import digest
    episode = Path(episode).resolve()
    manifest = json.loads((episode / "episode.json").read_text())
    if not is_daemon_episode(manifest):
        raise ValueError("episode was not recorded with the ECHO IMU daemon")
    acc = DaemonAccumulator()
    for info in manifest["files"]:
        if not Path(info["path"]).name.startswith(DAEMON_RAW_PREFIX): continue
        path = (episode / info["path"]).resolve()
        if not path.is_relative_to(episode): raise ValueError("raw path outside the episode")
        if verify_hashes and digest(path) != info["sha256"]: raise ValueError("raw hash mismatch")
        with path.open("rb") as f:
            for schema, channel, message in make_reader(f, validate_crcs=True).iter_messages(log_time_order=False):
                if channel.topic not in DAEMON_TOPICS: continue
                wrapped = payload_type(schema.name, schema.data).FromString(message.data)
                acc.feed(wrapped.payload, message.log_time, channel.topic == DAEMON_TOPICS[0])
    return acc.finish()
