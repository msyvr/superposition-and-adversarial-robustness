"""Tests for src/iuha/x3_hub.py: hashing, the never-overwrite check, and one-commit publishing, with a fake Hub."""

import hashlib
from types import SimpleNamespace

import pytest

from iuha import x3_hub as H


def _git_blob(data: bytes) -> str:
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


class FakeHub:
    """get_paths_info, repo_info and create_commit over an in-memory repository."""

    def __init__(self, files=None):
        self.files = dict(files or {})            # path -> bytes
        self.commits = []
        self.head = "c0"

    def get_paths_info(self, repo_id, paths, expand=False, repo_type="model", revision=None):
        out = []
        for p in paths:
            if p in self.files:
                data = self.files[p]
                big = p.endswith(".pt")
                out.append(SimpleNamespace(path=p, lfs={"sha256": hashlib.sha256(data).hexdigest()} if big else None,
                                           blob_id=None if big else _git_blob(data)))
        return out

    def repo_info(self, repo_id, repo_type="model"):
        return SimpleNamespace(sha=self.head)

    def create_commit(self, repo_id, operations, commit_message, repo_type="model", parent_commit=None):
        assert parent_commit == self.head
        for op in operations:
            self.files[op.path_in_repo] = op.data
        self.head = f"c{len(self.commits) + 1}"
        self.commits.append((commit_message, [op.path_in_repo for op in operations]))
        return SimpleNamespace(oid=self.head)


def _add(path_in_repo, path_or_fileobj):
    with open(path_or_fileobj, "rb") as f:
        return SimpleNamespace(path_in_repo=path_in_repo, data=f.read())


def test_sha256_of_a_file(tmp_path):
    p = tmp_path / "a.bin"
    p.write_bytes(b"x" * 3_000_000)
    assert H.sha256(p) == hashlib.sha256(b"x" * 3_000_000).hexdigest()


def test_same_file_by_lfs_sha256_and_by_git_blob(tmp_path):
    local = tmp_path / "f.json"
    local.write_bytes(b'{"a": 1}\n')
    data = local.read_bytes()
    lfs = SimpleNamespace(lfs={"sha256": hashlib.sha256(data).hexdigest()}, blob_id=None)
    attr = SimpleNamespace(lfs=SimpleNamespace(sha256=hashlib.sha256(data).hexdigest()), blob_id=None)
    blob = SimpleNamespace(lfs=None, blob_id=_git_blob(data))
    assert H.same_file(lfs, local) and H.same_file(attr, local) and H.same_file(blob, local)
    local.write_bytes(b'{"a": 2}\n')
    assert not H.same_file(lfs, local) and not H.same_file(blob, local)


def test_publish_uploads_the_missing_files_in_one_commit(tmp_path):
    for name in ("a.pt", "b.json"):
        (tmp_path / name).write_bytes(name.encode())
    hub = FakeHub()
    result = H.publish(hub, _add, "org/repo", "x3/p", tmp_path, ["a.pt", "b.json"], "msg")
    assert hub.commits == [("msg", ["x3/p/a.pt", "x3/p/b.json"])]
    assert result == {"uploaded": ["a.pt", "b.json"], "identical": [], "commit": "c1"}


def test_publish_skips_identical_files(tmp_path):
    (tmp_path / "a.pt").write_bytes(b"same")
    (tmp_path / "b.json").write_bytes(b"new")
    hub = FakeHub({"x3/p/a.pt": b"same"})
    result = H.publish(hub, _add, "org/repo", "x3/p", tmp_path, ["a.pt", "b.json"], "msg")
    assert result["uploaded"] == ["b.json"] and result["identical"] == ["a.pt"]
    assert hub.commits == [("msg", ["x3/p/b.json"])]


def test_publish_makes_no_commit_when_everything_is_there(tmp_path):
    (tmp_path / "a.pt").write_bytes(b"same")
    hub = FakeHub({"x3/p/a.pt": b"same"})
    assert H.publish(hub, _add, "org/repo", "x3/p", tmp_path, ["a.pt"], "msg")["commit"] is None
    assert hub.commits == []


def test_publish_refuses_to_overwrite_a_different_file(tmp_path):
    (tmp_path / "a.pt").write_bytes(b"mine")
    (tmp_path / "b.json").write_bytes(b"new")
    hub = FakeHub({"x3/p/a.pt": b"theirs"})
    with pytest.raises(H.Conflict, match="a.pt"):
        H.publish(hub, _add, "org/repo", "x3/p", tmp_path, ["a.pt", "b.json"], "msg")
    assert hub.commits == []                                           # nothing is uploaded on a conflict


def test_remote_hashes(tmp_path):
    hub = FakeHub({"x3/p/a.pt": b"A", "x3/p/c.json": b"{}"})
    got = H.remote_items(hub, "org/repo", "x3/p", ["a.pt", "b.pt", "c.json"])
    assert set(got) == {"a.pt", "c.json"}


# --- two chains publishing at once: a commit made on a stale head is retried ---------------------------------------

class _Stale(Exception):
    """What the Hub raises when parent_commit is no longer the head (HTTP 412)."""

    def __init__(self, status=412):
        super().__init__(f"{status} {'Precondition Failed' if status == 412 else 'Forbidden'}")
        self.response = SimpleNamespace(status_code=status)


class RacingHub(FakeHub):
    """Another publisher adds a file between our look at the head and our commit, `races` times."""

    def __init__(self, files=None, races=1, error=_Stale):
        super().__init__(files)
        self.races, self.error, self.attempts = races, error, 0

    def create_commit(self, repo_id, operations, commit_message, repo_type="model", parent_commit=None):
        self.attempts += 1
        if self.races > 0:
            self.races -= 1
            self.files[f"x3/p/other{self.races}.json"] = b"theirs"       # the other chain's result lands first
            self.head = f"other{self.races}"
            raise self.error()
        return super().create_commit(repo_id, operations, commit_message, repo_type, parent_commit)


def test_publish_retries_when_another_commit_lands_first(tmp_path):
    (tmp_path / "a.json").write_bytes(b"mine")
    hub, waits = RacingHub(races=2), []
    result = H.publish(hub, _add, "org/repo", "x3/p", tmp_path, ["a.json"], "msg", sleep=waits.append)
    assert result["uploaded"] == ["a.json"] and hub.files["x3/p/a.json"] == b"mine"
    assert hub.attempts == 3 and len(waits) == 2                       # two stale heads, then the commit
    assert hub.commits == [("msg", ["x3/p/a.json"])]                   # committed once, on the head it re-read
    assert set(hub.files) == {"x3/p/a.json", "x3/p/other1.json", "x3/p/other0.json"}   # theirs are untouched


def test_publish_gives_up_after_its_attempts(tmp_path):
    (tmp_path / "a.json").write_bytes(b"mine")
    hub = RacingHub(races=99)
    with pytest.raises(_Stale):
        H.publish(hub, _add, "org/repo", "x3/p", tmp_path, ["a.json"], "msg", sleep=lambda s: None)
    assert hub.attempts == H.PUBLISH_ATTEMPTS and "x3/p/a.json" not in hub.files


def test_publish_does_not_retry_other_errors(tmp_path):
    (tmp_path / "a.json").write_bytes(b"mine")
    for error in (lambda: _Stale(status=403), lambda: RuntimeError("network down")):
        hub = RacingHub(races=1, error=error)
        with pytest.raises(Exception, match="403|network down"):
            H.publish(hub, _add, "org/repo", "x3/p", tmp_path, ["a.json"], "msg", sleep=lambda s: None)
        assert hub.attempts == 1


def test_publish_retries_a_precondition_failure_reported_without_a_status(tmp_path):
    (tmp_path / "a.json").write_bytes(b"mine")
    hub = RacingHub(races=1, error=lambda: RuntimeError("412 Client Error: Precondition Failed for url"))
    assert H.publish(hub, _add, "org/repo", "x3/p", tmp_path, ["a.json"], "msg", sleep=lambda s: None)["commit"]
    assert hub.attempts == 2


def test_publish_still_refuses_a_different_file_that_appeared_during_a_retry(tmp_path):
    (tmp_path / "a.json").write_bytes(b"mine")

    class Clobber(RacingHub):
        def create_commit(self, *args, **kwargs):
            if self.races > 0:
                self.files["x3/p/a.json"] = b"theirs"                  # the other publisher wrote OUR path
            return super().create_commit(*args, **kwargs)

    hub = Clobber(races=1)
    with pytest.raises(H.Conflict, match="a.json"):
        H.publish(hub, _add, "org/repo", "x3/p", tmp_path, ["a.json"], "msg", sleep=lambda s: None)
    assert hub.files["x3/p/a.json"] == b"theirs"
