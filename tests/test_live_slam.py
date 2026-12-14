"""Live SLAM front end pieces: causal IMU conversion (slam/live/imu_live.py) and the runner protocol."""
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "data_collection"), str(ROOT / "slam" / "live")]
from imu_stream import ImuDecoder, encode_info, encode_sample  # noqa: E402
import imu_live  # noqa: E402


def synthetic_stream(seconds=20.0, odr_code=0x7, freq_fine=-14, poll_hz=50, seed=0):
    """Daemon bytes for a chip whose ticks run at 46080 Hz x freq_scale against the board clock, read in bursts every
    1 / poll_hz s; returns (bytes, true board us per sample, gyro raw, accel raw, info)."""
    rng = np.random.default_rng(seed)
    info = ImuDecoder()
    info.feed(encode_info(0, 0, odr_code=odr_code, freq_fine=freq_fine))
    chip = info.info
    period_us = 1e6 / (chip.odr_nominal_hz * chip.freq_scale)
    tick_us = chip.tick_ns / 1000.0
    n = int(seconds * 1e6 / period_us)
    board = 1_000_000.0 + np.arange(n) * period_us                     # true sample times on the board clock
    ticks = ((board - 1_000_000.0) / tick_us + 4_294_500_000) % (1 << 32)   # wraps after about 10 s at 46 kHz
    reads = np.ceil((board + period_us) / (1e6 / poll_hz)) * (1e6 / poll_hz) + rng.uniform(50, 400, n)  # next poll + bus time
    gyro = rng.integers(-2000, 2000, (n, 3)); accel = rng.integers(-4000, 4000, (n, 3))
    out = bytearray(encode_info(0, 0, odr_code=odr_code, freq_fine=freq_fine))
    for i in range(n):
        out += encode_sample(i + 1, int(reads[i]), int(ticks[i]), int(reads[i]), 0, 1, tuple(map(int, gyro[i])), tuple(map(int, accel[i])))
    return bytes(out), board, gyro, accel, chip


def test_live_clock_recovers_board_time_through_a_tick_wrap():
    data, board, gyro, accel, chip = synthetic_stream()
    dec, live = ImuDecoder(), imu_live.LiveImu(imu_time_offset_ns=2_000_000)
    out = []
    for k in range(0, len(data), 4096):                                # arrive in TCP-sized chunks
        out += live.feed(dec.feed(data[k:k + 4096]))
    out += live.feed(dec.flush())
    t = np.array([s[0] for s in out], dtype=float)
    assert len(out) == len(board) and live.clock.wraps == 1 and live.dropped_nonincreasing == 0
    from imu_clock import fit_board_time, unwrap_ticks
    ticks = unwrap_ticks([int(x) for x in ((board - 1_000_000.0) / (chip.tick_ns / 1000.0) + 4_294_500_000) % (1 << 32)])
    reads = np.array([s.read_us for s in ImuDecoder().feed(data)] + [s.read_us for s in dec.flush()])
    offline_us, _ = fit_board_time(ticks[:len(reads)], reads, 1e6 / (chip.odr_nominal_hz * chip.freq_scale))
    secs = (board - board[0]) / 1e6
    live_vs_offline_ms = (t[:len(offline_us)] + 2_000_000 - offline_us * 1000.0) / 1e6   # undo the camera-IMU offset
    assert np.abs(live_vs_offline_ms[secs[:len(offline_us)] > 3]).max() < 0.3        # agrees with the offline fit
    err_ms = (t + 2_000_000 - board * 1000.0) / 1e6                                   # and with the truth, within the
    assert np.abs(err_ms[secs > 3]).max() < 1.0 and np.abs(err_ms).max() < 2.5          # percentile's read-latency bias
    assert np.all(np.diff(t) > 0)
    values = np.array([s[1:] for s in out])
    assert np.allclose(values[:, :3], gyro * chip.gyro_rad_s_per_lsb) and np.allclose(values[:, 3:], accel * chip.accel_m_s2_per_lsb)


def test_accel_delay_interpolates_ahead_and_holds_samples_back():
    data, board, gyro, accel, chip = synthetic_stream(seconds=4.0)
    period_ns = 1e9 / (chip.odr_nominal_hz * chip.freq_scale)
    dec, live = ImuDecoder(), imu_live.LiveImu(imu_time_offset_ns=0, accel_delay_ns=int(period_ns / 2))
    out = live.feed(dec.feed(data)) + live.feed(dec.flush())
    assert len(out) == len(board) - 1                                  # the last sample has no stream half a period ahead
    a = np.array([s[4:] for s in out]) / chip.accel_m_s2_per_lsb
    mid = (accel[:-1] + accel[1:]) / 2.0                               # half a period later: halfway to the next sample
    assert np.allclose(a[50:], mid[50:len(a)], atol=2.0)               # raw counts; steps are thousands
    assert np.allclose(np.array([s[1:4] for s in out]) / chip.gyro_rad_s_per_lsb, gyro[:len(out)])


def test_no_output_before_the_register_readback():
    data, *_ = synthetic_stream(seconds=1.0)
    samples_only = data[len(encode_info(0, 0, odr_code=0x7, freq_fine=-14)):]   # drop the leading info frame
    dec, live = ImuDecoder(), imu_live.LiveImu(imu_time_offset_ns=0)
    assert live.feed(dec.feed(samples_only)) == [] and live.clock is None       # samples without units are skipped
    with pytest.raises(RuntimeError):
        imu_live.LiveClock(22.0, 4000.0).board_us(5)


def test_luma_plane_is_the_gray_image_without_row_padding():
    """live_slam.luma reads the decoded luma plane directly: same image as the export's swscale gray up to its dither."""
    av = pytest.importorskip("av")
    if "libx265" not in av.codecs_available:
        pytest.skip("no H.265 encoder")
    import live_slam
    width, height = 200, 120                                       # rows padded: line_size > width
    enc = av.CodecContext.create("libx265", "w")
    enc.width, enc.height, enc.pix_fmt, enc.time_base = width, height, "yuvj420p", Fraction(1, 30)
    enc.options = {"x265-params": "log-level=none"}
    yy, xx = np.mgrid[:height, :width]
    packets = []
    for i in range(3):
        y = ((xx * 2 + yy + 20 * i) % 256).astype(np.uint8)
        yuv = np.concatenate([y, np.full((height // 2, width), 128, np.uint8)])     # I420: Y, then U and V at quarter size
        frame = av.VideoFrame.from_ndarray(yuv, format="yuvj420p")
        frame.pts = i
        packets += enc.encode(frame)
    packets += enc.encode(None)
    dec = av.CodecContext.create("hevc", "r")
    frames = [f for p in packets for f in dec.decode(p)] + list(dec.decode(None))
    assert len(frames) == 3 and frames[0].planes[0].line_size > width
    for f in frames:
        y = live_slam.luma(f)
        assert y.shape == (height, width)
        assert np.abs(y.astype(int) - f.to_ndarray(format="gray").astype(int)).max() <= 6


def test_glove_imu_orientation_from_the_camera_pose_and_the_extrinsic(tmp_path):
    """qi = R_WC R_IC^T with R_IC read from IMU.T_b_c1 (the real calibration's 45 degree tilt)."""
    pytest.importorskip("cv2")
    import live_slam
    T_IC = [-0.9999769855990739, -0.00452834044847025, 0.005051970405079283, 0.0085, -0.0003684083038268474,
            -0.7073011081968237, -0.7069123047584251, -0.0339, 0.006774403849249033, -0.706897896783071,
            0.7072831618073199, 0.0041, 0.0, 0.0, 0.0, 1.0]
    (tmp_path / "orb.yaml").write_text('%YAML:1.0\nFile.version: "1.0"\nIMU.T_b_c1: !!opencv-matrix\n  rows: 4\n  cols: 4\n'
                                       f"  dt: f\n  data: [{', '.join(map(str, T_IC))}]\n")
    R_IC = live_slam.imu_extrinsic(tmp_path / "orb.yaml")
    assert np.allclose(R_IC, np.reshape(T_IC, (4, 4))[:3, :3], atol=1e-6)
    rng = np.random.default_rng(3)
    for _ in range(5):
        q = rng.normal(size=4); q /= np.linalg.norm(q)
        R = live_slam.quat_to_matrix(q)
        assert np.allclose(live_slam.quat_to_matrix(live_slam.matrix_to_quat(R)), R, atol=1e-9)
    R_WC = live_slam.quat_to_matrix([0.1, -0.3, 0.2, 0.9])
    R_WI = live_slam.quat_to_matrix(live_slam.matrix_to_quat(R_WC @ R_IC.T))
    assert np.allclose(R_WI @ R_IC, R_WC, atol=1e-6)                     # the camera seen through the IMU frame


def _poses(speeds, dt_ms=33, imu=True, rev=3, t0=0, p0=0.0):
    """Valid poses along x at the given speeds (m/s), dt_ms apart (camera time)."""
    out, t, x = [], t0, p0
    for v in speeds:
        t += int(dt_ms * 1e6); x += v * dt_ms / 1000
        out.append(dict(t_ns=t, valid=True, imu=imu, map=0, rev=rev, p=[x, 0.0, 0.0]))
    return out


def test_jump_reset_on_divergence_not_on_a_fast_hand():
    """Synthetic poses (a code check): a settled map, a 1.2 m/s hand with a dropped frame, then a 10 m/s runaway."""
    pytest.importorskip("cv2")
    import live_slam
    r = live_slam.JumpReset(speed_m_s=3.0, settle_s=2.0)
    for pose in _poses([0.5] * 70):                                        # 2.3 s of normal tracking
        assert r.observe(pose) == (None, None)
    assert r.settled()
    slow = _poses([1.2], dt_ms=67, t0=pose["t_ns"], p0=pose["p"][0])        # 8 cm over a dropped frame: real motion
    assert r.observe(slow[0]) == (None, None)
    jump, back = r.observe(_poses([10.0], t0=slow[0]["t_ns"], p0=slow[0]["p"][0])[0])
    assert jump.startswith("jump: 33.0 cm in 33 ms (10.0 m/s)") and back is None
    assert r.request(jump) and not r.request("again")                      # one pending reset
    assert r.take() == jump and r.resets == 1 and r.take() is None
    assert not r.request("teleop: jump")                                    # SLAM is out: no automatic reset
    late = dict(_poses([0.5], t0=slow[0]["t_ns"] + 66_000_000)[0], resets=0)   # the old map's last pose, after the reset
    assert r.observe(late) == (None, None) and r.out_since is not None       # not taken as "back"
    lost = dict(t_ns=10**10, valid=False, imu=False, map=0, rev=0)
    assert r.observe(lost) == (None, None)
    new = _poses([0.2] * 3, t0=10**10, rev=0, imu=False) + _poses([0.2] * 70, t0=10**10 + 10**8, rev=3)
    backs = [r.observe(p)[1] for p in new]
    assert [b is not None for b in backs].count(True) == 1 and backs[3] is not None   # first IMU-initialised pose
    assert r.settled() and r.request("teleop: jump") and r.take() == "teleop: jump"   # settled again: taken
    assert r.request("manual", manual=True) and r.take() == "manual" and r.resets == 3


def test_jump_reset_ignores_map_corrections_and_needs_a_settled_map():
    pytest.importorskip("cv2")
    import live_slam
    r = live_slam.JumpReset(speed_m_s=3.0, settle_s=2.0)
    first = _poses([0.5] * 10)
    for pose in first:
        r.observe(pose)
    assert not r.settled() and not r.request("teleop: jump")               # 0.3 s of tracking: too early
    assert r.request("manual", manual=True)                                 # by hand: always
    r.take()
    r2 = live_slam.JumpReset()
    for pose in _poses([0.5] * 70):
        r2.observe(pose)
    corrected = dict(_poses([20.0], t0=pose["t_ns"], p0=pose["p"][0])[0], rev=4)   # a loop closure moves the pose
    assert r2.observe(corrected) == (None, None)
    off = live_slam.JumpReset(auto=False)
    for pose in _poses([0.5] * 70) + _poses([20.0], t0=pose["t_ns"], p0=pose["p"][0]):
        assert off.observe(pose)[0] is None
