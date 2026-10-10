"""Every script reads its values from config.toml at the repository root, through load()."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load() -> dict:
    with open(ROOT / "config.toml", "rb") as f:
        return tomllib.load(f)
