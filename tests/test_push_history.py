"""scripts/push_history.sh: a conflict with the branch must never leave the checkout mid-rebase."""
import os
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "push_history.sh"


def git(d, *a):
    c = ("-c", "user.name=t", "-c", "user.email=t@localhost")
    return subprocess.run(["git", *c, *a], cwd=d, capture_output=True, text=True, check=True).stdout.strip()


def commit(d, files, msg):
    for f, b in files.items():
        (d / f).write_bytes(b)
    git(d, "add", "-A")
    git(d, "commit", "-qm", msg)


def clones(tmp_path):
    git(tmp_path, "init", "-q", "--bare", "-b", "main", "up.git")
    git(tmp_path, "clone", "-q", "up.git", "a")
    a = tmp_path / "a"
    git(a, "checkout", "-qB", "main")
    commit(a, {"s.json": b'{"n": 0}\n', "x.parquet": b"\x00base"}, "base")
    git(a, "push", "-qu", "origin", "main")
    git(tmp_path, "clone", "-q", "up.git", "b")
    for d in (a, tmp_path / "b"):
        git(d, "config", "user.name", "t")
        git(d, "config", "user.email", "t@localhost")
    return a, tmp_path / "b"


def push(d):
    env = {**os.environ, "RETRY_SLEEP": "0"}
    return subprocess.run(["bash", str(SCRIPT)], cwd=d, env=env, capture_output=True).returncode


def test_both_changed_the_same_round(tmp_path):
    a, b = clones(tmp_path)
    commit(a, {"s.json": b'{"n": 1}\n', "x.parquet": b"\x00aaa", "new.json": b"1\n", "a.txt": b"a"}, "a")
    assert push(a) == 0
    commit(b, {"s.json": b'{"n": 2}\n', "x.parquet": b"\x00bbb", "new.json": b"2\n"}, "b")
    assert push(b) == 0
    assert (b / "s.json").read_bytes() == b'{"n": 2}\n' and (b / "x.parquet").read_bytes() == b"\x00bbb"
    assert (b / "new.json").read_bytes() == b"2\n" and (b / "a.txt").exists()
    assert git(b, "rev-parse", "HEAD") == git(b, "rev-parse", "origin/main")


def test_a_rebase_that_fails_is_undone(tmp_path):
    a, b = clones(tmp_path)
    git(a, "rm", "-q", "s.json")
    commit(a, {}, "delete")
    assert push(a) == 0
    commit(b, {"s.json": b'{"n": 2}\n'}, "b")  # changed here, deleted there: -X cannot settle it
    assert push(b) == 1
    assert git(b, "branch", "--show-current") == "main" and git(b, "status", "--porcelain") == ""
    assert (b / "s.json").read_bytes() == b'{"n": 2}\n'
