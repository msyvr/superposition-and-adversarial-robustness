"""X3's Hugging Face helpers: file hashes, the never-overwrite check, and publishing in one commit.

Lives at src/iuha/x3_hub.py. The Hub client is passed in (an huggingface_hub.HfApi, and CommitOperationAdd as
`add`), so the package needs no Hub dependency and the tests use a fake. Remote files are looked up by path with
get_paths_info, never by listing the repository, and a file already on the Hub is kept only if it is byte-identical:
large (LFS) files by SHA-256, small ones by git's blob SHA-1. publish() uploads every missing file in one commit on
top of the head it checked, so a conflict or a crash leaves either all of them or none.
"""
from __future__ import annotations

import hashlib
from pathlib import Path


class Conflict(RuntimeError):
    """A different file already sits at a path we would upload to."""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def same_file(remote_item, local: Path) -> bool:
    """Whether a Hub file is byte-identical to `local`."""
    lfs = remote_item.lfs
    if lfs:
        expected = lfs["sha256"] if isinstance(lfs, dict) else lfs.sha256
        return expected == sha256(local)
    data = Path(local).read_bytes()
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == remote_item.blob_id


def remote_items(api, repo: str, prefix: str, names) -> dict:
    """{name: remote item} for the names that exist under prefix."""
    paths = [f"{prefix}/{name}" for name in names]
    found = api.get_paths_info(repo, paths, expand=True, repo_type="model")
    return {item.path[len(prefix) + 1:]: item for item in found}


def publish(api, add, repo: str, prefix: str, folder: Path, names, message: str) -> dict:
    """Upload folder/name to prefix/name for each missing name, in one commit; identical files are kept."""
    head = api.repo_info(repo, repo_type="model").sha
    remote = remote_items(api, repo, prefix, names)
    different = [n for n in names if n in remote and not same_file(remote[n], Path(folder) / n)]
    if different:
        raise Conflict(f"refusing to overwrite different files under {prefix}: {different}")
    missing = [n for n in names if n not in remote]
    commit = None
    if missing:
        ops = [add(path_in_repo=f"{prefix}/{n}", path_or_fileobj=str(Path(folder) / n)) for n in missing]
        commit = api.create_commit(repo, operations=ops, commit_message=message, repo_type="model",
                                   parent_commit=head).oid
    return {"uploaded": missing, "identical": [n for n in names if n in remote], "commit": commit}
