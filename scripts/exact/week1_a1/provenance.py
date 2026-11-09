"""Portable fingerprints for the A1 settings and source files."""

import hashlib
import json
from pathlib import Path

from iuha.config import ROOT

HERE = Path(__file__).resolve().parent


def source_hashes(settings):
    config = json.dumps(settings, sort_keys=True, separators=(",", ":"), allow_nan=False)
    hashes = {"config.toml:[track_a.a1]": hashlib.sha256(config.encode("utf-8")).hexdigest()}
    for name in ("compute.py", "PROTOCOL.md", "provenance.py"):
        path = HERE / name
        normalized = path.read_bytes().replace(b"\r\n", b"\n")
        hashes[path.relative_to(ROOT).as_posix()] = hashlib.sha256(normalized).hexdigest()
    return hashes
