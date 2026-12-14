"""Where recordings live: `data_collection/recordings/<kind>/<name>`, with `<name>.launch` beside it.

`claim(output)` holds the lock `<kind>/.<name>.inuse` until the recorder exits. A site can pass a `mover` script, started
once the lock is released, to copy finished sessions elsewhere; by default nothing is moved. An output outside the store is
left alone: no lock, no move.
"""
from __future__ import annotations

import atexit
import fcntl
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
STORE = HERE / "recordings"
MOVER = None                                            # no move by default
KINDS = ("slam", "imu_static", "calibration", "glove_view", "robot_view", "teleop_view", "glove_demo")   # move_recordings.sh's list


def default_output(kind: str, name: str) -> Path:
    if kind not in KINDS:
        raise ValueError(f"unknown recording kind {kind!r}")
    return STORE / kind / name


def claim(output: Path, *, move: bool = True, store: Path | None = None, mover: Path | None = None) -> bool:
    """Lock a store output for this process's lifetime; at exit unlock it and start the move. False if not in the store.

    move=False (a preflight-only run) starts no move at exit, so its preview images stay on the recording host to be looked at; the
    move after the next recording takes them along."""
    output = Path(output).resolve()
    store, mover = (store or STORE).resolve(), mover or MOVER
    if not (output.parent.parent == store and output.parent.name in KINDS):
        return False
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.parent / f".{output.name.split('.')[0]}.inuse"
    fd = os.open(lock, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        raise RuntimeError(f"another process is recording to {output}") from None

    def release() -> None:
        try:
            lock.unlink()
        except FileNotFoundError:
            pass
        os.close(fd)
        if not move or mover is None or os.environ.get("ECHO_MOVE_RECORDINGS", "1") == "0":
            return
        with (store / "move.log").open("a") as log:
            subprocess.Popen(["bash", str(mover)], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                             start_new_session=True)
        print(f"moving finished recordings in the background (log {store / 'move.log'}; "
              f"what is still here: {mover} --dry-run)")

    atexit.register(release)
    return True
