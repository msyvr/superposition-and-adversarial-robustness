"""Week 3, task B8: every readout on every model of the three arms.

Per model (iuha.toy.full_readouts): week 2's readouts (B1); clean and attacked error and vulnerability, normalized by
the same arm's S = 0 model at the same restart; and the count from count.py's 200-atom autoencoder in the three
conditions at both seeds, the global rescale to the standard arm's mean code norm at the model's sparsity (B1's
code_mean_norm_mean, as P3 used). The standard arm's counts are P3's (scripts/toy/week2_b3/p3.json: the same code,
codes and seeds; count.py v2 reproduces them exactly), attached after checking each model's file is the one B1
recorded. A's detection error is A2's, on the same checkpoints; the worst-case cosine is week 2's readout.

The penalty arm is read only once B7's inclusion.json is committed, so its kept and excluded sparsities are posted
before any readout but FPD is computed on a penalty model. Each model's record is saved under states/toy/b8/ (never
committed) as it finishes, so an interrupted run resumes. Writes, beside this script, one file per arm:
  readouts_{arm}.json  every model's readouts and count fits, and the means over restarts at each sparsity.

    uv run python scripts/toy/week3_b8/readouts.py [--arms standard adversarial penalty]

--steps, --restarts, --grid-points and --max-epochs are for quick checks of the script: they fit the standard
arm's count too, take the penalty coefficients from --tuning, and need --checkpoints, --states, --inclusion and
--out-dir apart from the real ones.
"""

import argparse
import dataclasses
import json
import math
import os
import platform
import statistics
import subprocess
import sys
from functools import partial
from pathlib import Path

import torch

from iuha.config import ROOT, load
from iuha.measures.count import AEConfig
from iuha.provenance import code_version
from iuha.toy.full_readouts import measure_job, with_vulnerability
from iuha.toy.grid import by_sparsity, describe_job, file_sha256, json_safe, run_in_pool
from iuha.toy.p3 import CONTRACT, P3Settings
from iuha.toy.penalty import penalty_jobs, tuned_coefficients
from iuha.toy.readouts import code_statistics
from iuha.toy.settings import ToySettings
from iuha.toy.sweep import grid_jobs, load_model, single_thread, weights_path

ARMS = ("standard", "adversarial", "penalty")
CHECKPOINTS = ROOT / "checkpoints" / "toy"
STATES = ROOT / "states" / "toy" / "b8"
TUNING = ROOT / "scripts" / "toy" / "week3_b6" / "tuning.json"
INCLUSION = ROOT / "scripts" / "toy" / "week3_b7" / "inclusion.json"
STANDARD_GRID = ROOT / "scripts" / "toy" / "week2_b1" / "standard_grid.json"
P3_RESULTS = ROOT / "scripts" / "toy" / "week2_b3" / "p3.json"
OUT_DIR = Path(__file__).parent
SUMMARIZED = ("stored_count", "fpd", "interference", "fixed_energy_interference", "worst_case_cosine_stored_mean",
              "code_mean_norm", "clean_error", "attacked_error", "attacked_over_clean", "vulnerability",
              "count_raw", "count_rescale", "count_standardize")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Every readout on every model (week 3, task B8).")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 1) - 2), help="processes")
    parser.add_argument("--steps", type=int, help="override the config's steps, for a quick check only")
    parser.add_argument("--restarts", type=int, help="override the config's restarts, for a quick check only")
    parser.add_argument("--grid-points", type=int, help="override the config's grid, for a quick check only")
    parser.add_argument("--max-epochs", type=int, help="override the autoencoder's epochs, for a quick check only")
    parser.add_argument("--checkpoints", type=Path, help=f"every arm's W and b (default {CHECKPOINTS})")
    parser.add_argument("--states", type=Path, help=f"each model's record (default {STATES})")
    parser.add_argument("--tuning", type=Path, default=TUNING, help="B6's results")
    parser.add_argument("--inclusion", type=Path, help=f"B7's results (default {INCLUSION})")
    parser.add_argument("--out-dir", type=Path, help=f"where readouts_{{arm}}.json go (default {OUT_DIR})")
    args = parser.parse_args(argv)
    args.quick = any(v is not None for v in (args.steps, args.restarts, args.grid_points, args.max_epochs))
    if args.quick and None in (args.checkpoints, args.states, args.inclusion, args.out_dir):
        parser.error("a quick check needs --checkpoints, --states, --inclusion and --out-dir apart from the real ones")
    return argparse.Namespace(**{**vars(args), "checkpoints": args.checkpoints or CHECKPOINTS,
                                 "states": args.states or STATES, "inclusion": args.inclusion or INCLUSION,
                                 "out_dir": args.out_dir or OUT_DIR})


def committed(path):
    """Whether path is tracked by git and unchanged since the last commit."""
    def git(*a):
        return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, check=False).returncode == 0
    relative = str(Path(path).resolve().relative_to(ROOT))
    return git("ls-files", "--error-unmatch", relative) and git("diff", "--quiet", "HEAD", "--", relative)


def penalty_gate(args):
    """B7's inclusion must be posted before any penalty readout but FPD: its file must exist, and in the real run
    be committed."""
    if not args.inclusion.exists():
        raise SystemExit(f"{args.inclusion} does not exist: run B7 and post its sparsities first")
    if not args.quick and not committed(args.inclusion):
        raise SystemExit(f"{args.inclusion} is not committed: commit it, and post its sparsities, first")


def standard_record(settings):
    """B1's results, after checking they were made with this config's [toy]: each model's digest, and the standard
    arm's mean code norm at each sparsity, the global rescale's reference."""
    b1 = json.loads(STANDARD_GRID.read_text())
    if b1["settings"] != dataclasses.asdict(settings):
        raise SystemExit(f"{STANDARD_GRID} was made with other settings than config.toml's [toy]")
    digests = {(m["sparsity_index"], m["restart"]): m["weights_sha256"] for m in b1["models"]}
    return digests, {c["sparsity_index"]: c["code_mean_norm_mean"] for c in b1["by_sparsity"]}


def quick_reference_norms(settings, checkpoints):
    """In a quick check, the reference norms from the quick standard models, as B1 computes them."""
    norms = {}
    for job in grid_jobs("standard", settings):
        model, _ = load_model(weights_path(checkpoints, job), settings, job)
        norms.setdefault(job.sparsity_index, []).append(
            code_statistics(model, job.sparsity, job.restart, settings, torch.device("cpu"))["code_mean_norm"])
    return {k: statistics.fmean(v) for k, v in norms.items()}


def attach_p3_counts(rows, settings, checkpoints, p3, digests, reference_norms):
    """The standard arm's counts from P3's results, on the models B1 recorded, at P3's seeds and settings, with the
    count.py version P3 ran (v1; scripts/toy/week2_b3/README.md has v2 reproducing its counts exactly) and the
    rescale reference it used, B1's mean code norm at the model's sparsity."""
    results = json.loads(P3_RESULTS.read_text())
    if results["settings"] != dataclasses.asdict(settings) or results["p3_settings"] != json.loads(
            json.dumps(dataclasses.asdict(p3))):
        raise SystemExit(f"{P3_RESULTS} was made with other settings than this run's")
    fits = {(m["sparsity_index"], m["restart"]): m for m in results["models"]}
    out = []
    for row in rows:
        key = (row["sparsity_index"], row["restart"])
        if row["weights_sha256"] != digests[key]:
            raise SystemExit(f"standard model {key} is not the file B1 recorded, which P3 read")
        p3_row = fits[key]
        out.append({**row, "count_fits": p3_row["fits"], "count_version": results["count_py"]["version"],
                    "reference_norm": reference_norms[row["sparsity_index"]],
                    **{f"count_{c}": p3_row[f"count_{c}"] for c in ("raw", "rescale", "standardize")}})
    return out


def flatten(record):
    """A model's record as one row: its job's fields first, then the rest, with a summarized readout saved as null
    (a NaN: the cosine of a model that stores nothing) read as NaN again."""
    rest = {k: v for k, v in record.items() if k not in ("job", "settings", "p3_settings", "ae_config")}
    rest = {k: math.nan if k in SUMMARIZED and v is None else v for k, v in rest.items()}
    return {**record["job"], **rest}


def main(argv=None):
    args = parse_args(argv)
    settings = ToySettings.from_config(load()["toy"])
    overrides = {k: v for k, v in (("steps", args.steps), ("restarts", args.restarts),
                                   ("grid_points", args.grid_points)) if v is not None}
    settings = dataclasses.replace(settings, **overrides)
    p3 = P3Settings.from_config(load()["toy_p3"])
    ae = CONTRACT if args.max_epochs is None else AEConfig(max_epochs=args.max_epochs)
    if args.quick:
        digests, reference_norms = None, quick_reference_norms(settings, args.checkpoints)
    else:
        digests, reference_norms = standard_record(settings)
    tuning = json.loads(args.tuning.read_text()) if "penalty" in args.arms else None
    single_thread()
    # Read before any arm's results file is written: that file is untracked, so it would read as uncommitted code.
    code = code_version(("src", "config.toml", "scripts/toy"))

    for arm in args.arms:
        coefficients = None
        if arm == "penalty":
            penalty_gate(args)
            coefficients = (dict(enumerate(tuning["coefficients"])) if args.quick else
                            tuned_coefficients(load()["toy_penalty_tuned"], settings.grid_points,
                                               tuning["coefficients"]))
        jobs = penalty_jobs(settings) if arm == "penalty" else grid_jobs(arm, settings)
        fits_count = arm != "standard" or args.quick  # the real standard arm's counts are P3's
        print(f"{arm}: {len(jobs)} models{', with the count' if fits_count else ''}, on {args.workers} processes",
              flush=True)
        measure = partial(measure_job, settings=settings, checkpoints=args.checkpoints, states=args.states,
                          coefficients=coefficients, p3=p3 if fits_count else None,
                          reference_norms=reference_norms, ae=ae)
        rows = [flatten(r) for r in run_in_pool(list(jobs), measure, args.workers, describe_job)]
        if not fits_count:
            rows = attach_p3_counts(rows, settings, args.checkpoints, p3, digests, reference_norms)
        rows = with_vulnerability(rows)
        output = {
            "task": f"Week 3 B8: every readout on every model of the {arm} arm",
            "readouts": "week 2's (scripts/toy/week2_b1/standard_grid.json, field readouts); clean_error and "
            "attacked_error, Section 3.1.3's attack at 0.1 of the batch's mean input norm; attacked_over_clean; "
            "vulnerability, attacked_over_clean over the same arm's at S = 0 at the same restart; count_{condition}, "
            "the mean over count_seeds of count.py's 200-atom count, each fit in count_fits",
            "count_source": "fitted here" if fits_count else "P3, scripts/toy/week2_b3/p3.json",
            "rescale_reference": "the standard arm's mean code norm at the model's sparsity (B1)",
            "code": code,
            "environment": {"python": platform.python_version(), "torch": torch.__version__,
                            "platform": platform.platform(), "torch_threads_per_process": 1},
            "settings": dataclasses.asdict(settings),
            "p3_settings": dataclasses.asdict(p3),
            "ae_config": dataclasses.asdict(ae),
            "inclusion_sha256": file_sha256(args.inclusion) if arm == "penalty" else None,
            "by_sparsity": by_sparsity(rows, SUMMARIZED),
            "models": rows,
        }
        out = args.out_dir / f"readouts_{arm}.json"
        out.write_text(json.dumps(json_safe(output), indent=1) + "\n")
        print(f"written to {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
