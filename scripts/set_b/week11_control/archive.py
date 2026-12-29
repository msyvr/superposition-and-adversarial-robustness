"""Copy only completed control runs to a separate, mounted archive. Never upload."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from arm import Run
from runtime import digest, require


def archive(folder, destination):
    folder = folder.resolve()
    manifest = folder / "complete.json"
    record = json.loads(manifest.read_bytes())
    identity = record["identity"]
    run = Run(identity["kind"], identity["level"], identity["seed"])
    require(
        run.identity() == identity and folder.as_posix().endswith("/" + run.prefix()),
        "wrong run",
    )
    binding = json.loads((folder / "binding.json").read_bytes())
    require(
        record
        == {
            **binding,
            "model_sha256": record["model_sha256"],
            "history_sha256": record["history_sha256"],
        }
        and binding["identity"] == identity,
        "wrong binding",
    )
    info = json.loads((folder / "arm_info.json").read_bytes())
    require(info["arm"] == identity, "arm mismatch")
    root = destination.resolve()
    target = (root / run.prefix()).resolve()
    require(
        target.is_relative_to(root)
        and target != folder
        and not target.is_relative_to(folder),
        "use a separate archive",
    )
    pins = {
        "model.pt": record["model_sha256"],
        "history.json": record["history_sha256"],
        "arm_info.json": digest(folder / "arm_info.json"),
        "binding.json": digest(folder / "binding.json"),
        "complete.json": digest(manifest),
    }

    def verify(directory):
        for name, expected in pins.items():
            require(digest(directory / name) == expected, f"archive digest: {name}")

    verify(folder)
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
            staging = Path(scratch) / "checked"
            staging.mkdir()
            for name in pins:
                shutil.copyfile(folder / name, staging / name)
            verify(staging)
            staging.rename(target)
    verify(target)
    return target


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--archive", type=Path, required=True)
    args = cli.parse_args()
    print(archive(args.run, args.archive))
