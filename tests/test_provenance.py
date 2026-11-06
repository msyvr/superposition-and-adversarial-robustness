"""code_version records which commit a result came from."""

import re
import subprocess

from iuha import provenance
from iuha.provenance import code_version


def test_code_version_names_the_commit_and_whether_the_paths_changed():
    version = code_version(("src", "config.toml"))
    assert re.fullmatch(r"[0-9a-f]{40}", version["git_head"])
    assert isinstance(version["uncommitted_changes"], bool)


def test_code_version_is_unknown_outside_git(monkeypatch):
    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(provenance.subprocess, "run", no_git)
    assert code_version(("src",)) == {"git_head": None, "uncommitted_changes": None}


def test_code_version_is_unknown_when_git_fails(monkeypatch):
    def failing(*args, **kwargs):
        raise subprocess.CalledProcessError(128, "git")

    monkeypatch.setattr(provenance.subprocess, "run", failing)
    assert code_version(("src",))["git_head"] is None
