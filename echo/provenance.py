"""Which code ran: the git commit of the ECHO checkout, for manifests and run records.

Copies made with `git archive` have no .git and carry the commit in a COMMIT or ECHO_CODE_COMMIT file instead.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=30,
                          check=True).stdout.strip()


def code_commit(root: Path = ROOT) -> str | None:
    """Short commit of the checkout at `root`, with "+dirty" when tracked files differ from it. Without a checkout of
    its own (a `git archive` copy), the COMMIT or ECHO_CODE_COMMIT marker beside the code, else the
    ECHO_CODE_COMMIT environment variable."""
    root = Path(root).resolve()
    try:
        if Path(_git(root, "rev-parse", "--show-toplevel")).resolve() == root:
            sha = _git(root, "rev-parse", "--short", "HEAD")
            return sha + ("+dirty" if _git(root, "status", "--porcelain", "--untracked-files=no") else "")
    except (OSError, subprocess.SubprocessError):
        pass
    for name in ("COMMIT", "ECHO_CODE_COMMIT"):
        marker = root / name
        if marker.is_file():
            return marker.read_text().strip()
    return os.environ.get("ECHO_CODE_COMMIT")
