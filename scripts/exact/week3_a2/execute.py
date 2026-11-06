"""Run the approved A2 calculation with timing/progress logging only."""

import argparse
import datetime as dt
import hashlib
import json
import time
from pathlib import Path

import run as measurement

from iuha.config import ROOT, load

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("standard", "adversarial", "penalty"), required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, default=HERE / "inputs")
    parser.add_argument("--progress-dir", type=Path, required=True)
    parser.add_argument("--freeze-commit", default="a0564d79b3cd0c1a3fb540cd9337b4fb0e02c79d")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.progress_dir.mkdir(parents=True, exist_ok=True)
    progress_path = args.progress_dir / f"{args.arm}_progress.json"
    original = measurement.readout.simulate
    completed, started = 0, time.monotonic()

    def timed(*positional, **keywords):
        nonlocal completed
        one_started = time.monotonic()
        result = original(*positional, **keywords)
        completed += 1
        progress = {"arm": args.arm, "completed_models": completed, "total_models": 300,
                    "elapsed_seconds": time.monotonic() - started,
                    "last_model_seconds": time.monotonic() - one_started,
                    "checked_utc": dt.datetime.now(dt.UTC).isoformat()}
        progress_path.write_text(json.dumps(progress, indent=2) + "\n")
        if completed == 1 or completed % 25 == 0:
            print(json.dumps(progress), flush=True)
        return result

    # The numerical function, its arguments and its random streams are unchanged.
    # The wrapper adds no sampling or model selection and returns the same result.
    measurement.readout.simulate = timed
    result = measurement.run_arm(
        args.inputs / f"{args.arm}_manifest.json", args.inputs / "standard_manifest.json",
        args.checkpoint_root / args.arm, args.inputs / "inclusion.json", args.freeze_commit,
        args.out, load()["exact"]["week3_a2"],
    )
    provenance = {"arm": args.arm, "finished_utc": dt.datetime.now(dt.UTC).isoformat(),
                  "elapsed_seconds": time.monotonic() - started,
                  "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in (HERE / "run.py", HERE / "readout.py", ROOT / "config.toml")},
                  "numerical_source_modified": False, "result": result}
    (args.progress_dir / f"{args.arm}_execution.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance), flush=True)


if __name__ == "__main__":
    main()
