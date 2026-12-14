"""Per-board-build IMU timing correction shared by the Kalibr export and the SLAM import.

The board firmware delivers a fresh accelerometer value only every few gyro samples and
repeats it in between, so each accel sample describes the motion some time before its
timestamp while the gyro is on time. Kalibr and ORB-SLAM3 assume one time base for both,
so the accel stream is resampled `delay` later: corrected_accel(t) = recorded_accel(t + delay).
The delay depends on the firmware build AND the board config (its [imus] accel/gyro rates
change it), so it is keyed by both hashes and measured with check_imu_timing.py on
tilt-in-place recordings; an unmeasured combination is refused.
"""
import json
from pathlib import Path
import numpy as np

FIRMWARE_2026_10 = "acc181ef6f0fe7fe24348289bc080b62582090635a36dd83bfb796d0a30df7fc"
ACCEL_DELAY_NS = {
    # Config b430c44c: default IMU rates (accel 120 Hz, gyro 240 Hz); fresh accel every 6/14 samples.
    (FIRMWARE_2026_10, "b430c44cf68d25f7d13f71177658f8078b86f313c93cdad7e4db1f5a96297525"): dict(
        delay_ns=40_400_000,
        evidence="2026-10-14 tilt-in-place, three power cycles (boot_delay_01..03): 40.4/40.4/40.3 ms "
                 "(check_imu_timing.py); stereo-SLAM cross-check on boot_delay_02 39.6 ms; handheld "
                 "SLAM-based 31-37 ms"),
    # Config f5ea8452: gyro_hz=240, accel_hz=240; fresh accel every 7/6 samples (~36 Hz).
    (FIRMWARE_2026_10, "f5ea8452be5e73e2bedd287b6e4f6454d4a1c5b629f2bda419d665b60ba9d043"): dict(
        delay_ns=15_000_000,
        evidence="2026-10-14 tilt-in-place, three power cycles (imu_rate_fix_check_01..03): 14.9/19.1/14.9 ms "
                 "(check_imu_timing.py; flatter minimum than the old config, about +-2 ms); hold model "
                 "(mean held-value age ~12 ms plus fresh-reading age 2-6.5 ms) gives 14-18 ms"),
}


def episode_identity(episode, firmware=None, config=None):
    """(firmware_sha256, config_sha256) of an episode: its session metadata, else its sibling
    .launch record, else the explicit values. Explicit values must agree with recorded ones."""
    episode = Path(episode)
    meta = json.loads((episode / "episode.json").read_text()).get("session_metadata", {})
    found = [meta.get("board_firmware_sha256"), meta.get("board_config_sha256")]
    record = episode.parent / (episode.name + ".launch") / "board_identity.json"
    if record.is_file():
        identity = json.loads(record.read_text())
        found = [found[0] or identity["firmware"]["sha256"], found[1] or identity["config"]["sha256"]]
    result = []
    for name, have, given in (("firmware", found[0], firmware), ("config", found[1], config)):
        if given and have and given != have: raise ValueError(f"episode {name} {have} differs from the given {given}")
        if not (have or given): raise ValueError(f"episode {name} unknown; pass the hash from its .launch/board_identity.json")
        result.append(have or given)
    return tuple(result)


def episode_firmware(episode, explicit=None):
    """Firmware SHA-256 of an episode (see episode_identity)."""
    episode = Path(episode)
    meta = json.loads((episode / "episode.json").read_text()).get("session_metadata", {})
    found = meta.get("board_firmware_sha256")
    record = episode.parent / (episode.name + ".launch") / "board_identity.json"
    if not found and record.is_file(): found = json.loads(record.read_text())["firmware"]["sha256"]
    if explicit and found and explicit != found: raise ValueError(f"episode firmware {found} differs from the given {explicit}")
    if not (found or explicit): raise ValueError("episode firmware unknown; pass the hash from its .launch/board_identity.json")
    return found or explicit


def accel_delay_ns(firmware_sha256, config_sha256):
    key = (firmware_sha256, config_sha256)
    if key not in ACCEL_DELAY_NS:
        raise ValueError(f"no measured accelerometer delay for firmware {firmware_sha256[:12]} with config "
                         f"{config_sha256[:12]}; measure it with check_imu_timing.py on tilt-in-place recordings")
    return ACCEL_DELAY_NS[key]["delay_ns"]


def align_accel(stamps_ns, values, delay_ns):
    """Resample accel columns (3:6) `delay_ns` later; drop trailing samples without accel coverage.
    Returns (stamps, values) with gyro untouched."""
    stamps_ns = np.asarray(stamps_ns, dtype=np.int64); values = np.array(values, dtype=float)
    keep = stamps_ns + delay_ns <= stamps_ns[-1]
    for k in range(3, 6): values[:, k] = np.interp(stamps_ns + delay_ns, stamps_ns, values[:, k])
    return stamps_ns[keep], values[keep]
