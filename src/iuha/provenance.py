"""Which code produced a result: the commit, and whether the files that make results differed from it."""

import subprocess

from .config import ROOT


def code_version(paths):
    """The commit at HEAD, and whether any of paths (relative to the repository) had uncommitted or untracked
    changes. Both are None outside a git checkout."""

    def git(*args):
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout

    try:
        head = git("rev-parse", "HEAD").strip()
        changed = git("status", "--porcelain", "--", *paths).strip()
    except (OSError, subprocess.CalledProcessError):
        return {"git_head": None, "uncommitted_changes": None}
    return {"git_head": head, "uncommitted_changes": bool(changed)}
