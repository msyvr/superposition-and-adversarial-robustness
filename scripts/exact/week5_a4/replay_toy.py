"""Replay the Week 5 A4 toy check from the committed Track B inputs."""

import argparse
import io
import json
import math
import os
import subprocess
import sys
import tarfile
from pathlib import Path

from PIL import Image, ImageChops

COMMIT = "b8ad1a8ad036ce31269def6b1fce6e4cffe3b87f"
TOY = "scripts/toy"
B9 = f"{TOY}/week3_b9"


def compare(expected, actual):
    if isinstance(expected, dict):
        assert expected.keys() == actual.keys()
        return max((compare(expected[k], actual[k]) for k in expected), default=0.0)
    if isinstance(expected, list):
        return max((compare(a, b) for a, b in zip(expected, actual, strict=True)), default=0.0)
    if isinstance(expected, float):
        assert math.isclose(expected, actual, abs_tol=1e-12, rel_tol=1e-12), (expected, actual)
        return abs(expected - actual)
    assert expected == actual, (expected, actual)
    return 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    repo, work = args.repo.resolve(), args.work.resolve()

    def git(*command):
        return subprocess.check_output(["git", "-C", str(repo), *command])

    source = work / "source"
    source.mkdir(parents=True, exist_ok=True)
    archive = git("archive", COMMIT, "src", TOY, "config.toml")
    with tarfile.open(fileobj=io.BytesIO(archive)) as saved:
        saved.extractall(source, filter="data")
    inputs = [f"{TOY}/week3_b7/inclusion.json", f"{TOY}/week2_b2/p4.json"]
    inputs.extend(f"{TOY}/week3_b8/readouts_{arm}.json" for arm in ("standard", "adversarial", "penalty"))
    replay = work / "replay"
    replay.mkdir(parents=True, exist_ok=True)
    for path in inputs:
        (work / Path(path).name).write_bytes(git("show", f"{COMMIT}:{path}"))
    env = dict(os.environ, PYTHONPATH=str(source / "src"), PYTHONUTF8="1", MPLBACKEND="Agg",
               MPLCONFIGDIR=str(work / "matplotlib"), TMP=str(work), TEMP=str(work))
    subprocess.run([sys.executable, str(source / B9 / "outcomes.py"), "--readouts", str(work),
                    "--inclusion", str(work / "inclusion.json"), "--p4", str(work / "p4.json"),
                    "--out-dir", str(replay)], env=env, check=True)

    outcomes = {}
    for name in ("fpd", "interference", "count"):
        filename = f"outcome_{name}.json"
        expected = json.loads(git("show", f"{COMMIT}:{B9}/{filename}"))
        actual = json.loads((replay / filename).read_bytes())
        expected.pop("code")
        actual.pop("code")
        outcomes[filename] = compare(expected, actual)
    figures = {}
    paths = git("ls-tree", "-r", "--name-only", COMMIT, f"{B9}/figures").decode().splitlines()
    for path in paths:
        name = Path(path).name
        with Image.open(io.BytesIO(git("show", f"{COMMIT}:{path}"))) as a, Image.open(replay / "figures" / name) as b:
            figures[name] = a.size == b.size and ImageChops.difference(a.convert("RGBA"), b.convert("RGBA")).getbbox(
                alpha_only=False) is None
    report = {"commit": COMMIT, "outcome_max_abs_differences": outcomes, "figure_pixels_match": figures}
    (work / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not figures or not all(figures.values()):
        raise SystemExit("Figure pixels differ. Inspect the render and plotting environment.")


if __name__ == "__main__":
    main()
