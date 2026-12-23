"""Read and validate the Git HEAD commit SHA, returning unknown when it cannot be resolved."""
from __future__ import annotations

"""Small helpers for reading the current git commit of the repo.

Used to stamp run metadata with the exact code version that produced a
result, falling back gracefully when git is unavailable.
"""

import re
import subprocess
from pathlib import Path


_GIT_SHA = re.compile(r"^[0-9a-fA-F]{7,40}$")


def get_git_commit(repo_root: Path) -> str:
    """Return the current HEAD commit SHA, or "unknown" if git is unavailable."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
    except Exception:
        return "unknown"
    if proc.returncode != 0:
        return "unknown"
    output = proc.stdout.strip()
    return output if _GIT_SHA.fullmatch(output) else "unknown"
