"""echo.provenance.code_commit on throwaway git repos and copies (no network)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from echo.provenance import code_commit  # noqa: E402


def git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                          capture_output=True, text=True, check=True).stdout.strip()


def repo(path: Path) -> Path:
    path.mkdir()
    git(path, "init", "-q")
    (path / "a.py").write_text("x = 1\n")
    git(path, "add", "a.py")
    git(path, "commit", "-q", "-m", "one")
    return path


def test_a_checkout_reports_its_commit_and_tracked_edits(tmp_path):
    r = repo(tmp_path / "echo")
    sha = git(r, "rev-parse", "--short", "HEAD")
    assert code_commit(r) == sha
    (r / "notes.txt").write_text("untracked files do not count\n")
    assert code_commit(r) == sha
    (r / "a.py").write_text("x = 2\n")
    assert code_commit(r) == sha + "+dirty"


def test_a_link_to_the_checkout_reports_the_same_commit(tmp_path):
    r = repo(tmp_path / "ECHO")
    (tmp_path / "echo_code").symlink_to(r)
    assert code_commit(tmp_path / "echo_code") == git(r, "rev-parse", "--short", "HEAD")


def test_an_archive_copy_uses_its_marker_not_an_enclosing_repo(tmp_path, monkeypatch):
    outer = repo(tmp_path / "outer")
    copy = outer / "echo_code"                    # a git-archive copy that happens to sit inside another repo
    copy.mkdir()
    monkeypatch.delenv("ECHO_CODE_COMMIT", raising=False)
    assert code_commit(copy) is None
    (copy / "ECHO_CODE_COMMIT").write_text("abc1234\n")
    assert code_commit(copy) == "abc1234"
    (copy / "COMMIT").write_text("def5678\n")
    assert code_commit(copy) == "def5678"
    plain = tmp_path / "plain"
    plain.mkdir()
    monkeypatch.setenv("ECHO_CODE_COMMIT", "fromenv")
    assert code_commit(plain) == "fromenv"
