"""Copy only six existing reference files, from a hash-addressed cache. No fitting."""

import argparse
import json
import shutil
from pathlib import Path

from runtime import HERE, digest, require


def references():
    return json.loads((HERE / "references.json").read_bytes())


def pins():
    return {name: [r["sha256"] for r in items] for name, items in references().items()}


def stage(root, cache):
    for ref, items in references().items():
        for seed, entry in enumerate(items, 42):
            sha = entry["sha256"]
            target = root / "baseline" / ref / str(seed) / "model.pt"
            if not target.exists():
                source = cache / sha
                require(digest(source) == sha, entry["path"])
                target.parent.mkdir(parents=True, exist_ok=True)
                with source.open("rb") as src, target.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
            require(digest(target) == sha, "baseline digest")
            print(ref, seed, sha)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    args = parser.parse_args()
    stage(args.work, args.cache)
