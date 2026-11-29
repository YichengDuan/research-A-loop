"""Git worktree management, baseline freezing and protected-path checks.

Git worktrees provide *version* isolation, not a security sandbox.
"""

from __future__ import annotations

import fnmatch
import hashlib
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any


class GitError(RuntimeError):
    pass


def git(cwd: str | Path, *args: str, check: bool = True) -> str:
    p = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True)
    if check and p.returncode != 0:
        raise GitError(f"git {' '.join(args)} failed in {cwd}: {p.stderr.strip()}")
    return p.stdout.strip()


def rev_parse(repo: str | Path, ref: str) -> str:
    return git(repo, "rev-parse", "--verify", f"{ref}^{{commit}}")


def is_ancestor(repo: str | Path, a: str, b: str) -> bool:
    return subprocess.run(["git", "merge-base", "--is-ancestor", a, b], cwd=str(repo)).returncode == 0


def commit_exists(repo: str | Path, sha: str) -> bool:
    return subprocess.run(["git", "cat-file", "-e", f"{sha}^{{commit}}"], cwd=str(repo),
                          capture_output=True).returncode == 0


def changed_files(repo: str | Path, a: str, b: str) -> list[str]:
    out = git(repo, "diff", "--name-only", "--no-renames", a, b)
    return [ln for ln in out.splitlines() if ln]


def protected_violations(files: list[str], patterns: list[str]) -> list[str]:
    bad = []
    for f in files:
        for pat in patterns:
            if fnmatch.fnmatch(f, pat) or f == pat.rstrip("/") or f.startswith(pat.rstrip("/") + "/"):
                bad.append(f)
                break
    return bad


def is_clean(worktree: str | Path) -> bool:
    return git(worktree, "status", "--porcelain") == ""


def ensure_worktree(repo: Path, path: Path, branch: str, start: str, protected: list[str]) -> Path:
    """Create (or reuse, idempotently) a worktree on ``branch`` starting at ``start``."""
    if branch in protected:
        raise GitError(f"refusing to use protected branch {branch!r} for a candidate worktree")
    path = Path(path)
    if (path / ".git").exists():
        # full ref name: `--abbrev-ref` prints "heads/<branch>" when a tag has the same name
        current = git(path, "symbolic-ref", "-q", "HEAD", check=False).removeprefix("refs/heads/")
        if current != branch:
            raise GitError(f"worktree {path} is on {current!r}, expected {branch!r}")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    git(repo, "worktree", "prune")
    exists = git(repo, "branch", "--list", branch) != ""
    if exists:
        git(repo, "worktree", "add", str(path), branch)
    else:
        git(repo, "worktree", "add", "-b", branch, str(path), start)
    return path


def tag(repo: Path, name: str, sha: str) -> None:
    existing = git(repo, "tag", "--list", name)
    if existing:
        if rev_parse(repo, name) != sha:
            raise GitError(f"tag {name} already points elsewhere")
        return
    git(repo, "tag", name, sha)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def environment_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "hostname": platform.node(),
    }
    try:
        from researchloop.scheduler.resources import discover_gpus

        info["gpus"] = [g.model_dump() for g in discover_gpus()]
    except Exception as e:  # pragma: no cover - depends on host
        info["gpus_error"] = str(e)
    return info
