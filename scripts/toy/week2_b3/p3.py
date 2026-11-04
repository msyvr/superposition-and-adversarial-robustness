"""Week 2, task B3: the toy autoencoder, and P3.

For every standard-arm model of B1's grid (scripts/toy/week2_b1/standard_grid.json; weights in
checkpoints/toy/standard/), count.py's count (task C3) with a 200-atom dictionary on the model's 10,000 hidden codes, in
count.py's three conditions (raw; global rescale to the standard arm's mean code norm at the same sparsity; per-channel
standardized), at seeds s1 and s2. Each model's fits are saved as they finish under states/toy/p3/ (never committed),
so an interrupted run resumes. Then P3: the Spearman correlation of the raw count, the mean over seeds, with the stored
count, across all sparsities and restarts; it passes at 0.9 or above. Writes p3.json beside this script.

Only the standard arm is read, so nothing here compares arms, and it runs before the preregistration.

    uv run python scripts/toy/week2_b3/p3.py

--max-epochs and --restarts are for quick checks of the script, and need --states and --out apart from the real ones;
the committed results use the contract's autoencoder and every restart.
"""

import argparse
import dataclasses
import hashlib
import json
import math
import os
import platform
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path

import torch

import iuha.measures.count as count_module
from iuha.config import ROOT, load
from iuha.measures.count import CONDITIONS, VERSION, AEConfig
from iuha.provenance import code_version
from iuha.toy.p3 import (
    P3Settings,
    condition_means,
    count_fits,
    hidden_codes,
    p3_outcome,
    spearman,
)
from iuha.toy.settings import ToySettings
from iuha.toy.sweep import grid_jobs, load_model, single_thread, weights_path

ARM = "standard"
STANDARD_GRID = ROOT / "scripts" / "toy" / "week2_b1" / "standard_grid.json"
CHECKPOINTS = ROOT / "checkpoints" / "toy"
STATES = ROOT / "states" / "toy" / "p3"
RESULTS = Path(__file__).with_name("p3.json")


def parse_args(argv=None):
    """A quick check (--max-epochs or --restarts) must name its own --states and --out, so it can neither fill the real
    run's files with short fits nor overwrite the committed results."""
    parser = argparse.ArgumentParser(description="The toy autoencoder and P3 (week 2, task B3).")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 1) - 2), help="fitting processes")
    parser.add_argument("--max-epochs", type=int, help="override the autoencoder's 800 epochs, for a quick check only")
    parser.add_argument("--restarts", type=int, help="read restarts 1 to this only, for a quick check only")
    parser.add_argument("--checkpoints", type=Path, default=CHECKPOINTS, help="B1's saved W and b")
    parser.add_argument("--states", type=Path, help=f"each model's saved fits (default {STATES})")
    parser.add_argument("--out", type=Path, help=f"the JSON results (default {RESULTS})")
    args = parser.parse_args(argv)
    quick = args.max_epochs is not None or args.restarts is not None
    if quick and (args.states is None or args.out is None):
        parser.error("--max-epochs and --restarts need --states and --out, apart from the real run's")
    return argparse.Namespace(**{**vars(args), "states": args.states or STATES, "out": args.out or RESULTS})


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_b1(settings, path=STANDARD_GRID):
    """B1's record of every model, by (sparsity index, restart), and the standard arm's mean code norm at each
    sparsity, after checking the record was made with this config's [toy] settings on its grid."""
    results = json.loads(Path(path).read_text())
    if results["settings"] != dataclasses.asdict(settings):
        raise SystemExit(f"{path} was made with other settings than config.toml's [toy]")
    grid = settings.sparsity_grid()
    cells = results["by_sparsity"]
    if len(cells) != len(grid) or not all(math.isclose(c["sparsity"], s) for c, s in zip(cells, grid, strict=True)):
        raise SystemExit(f"{path} is not on the config's sparsity grid")
    models = {(m["sparsity_index"], m["restart"]): m for m in results["models"]}
    reference_norms = [c["code_mean_norm_mean"] for c in cells]
    return results, models, reference_norms


def state_path(states, job):
    return Path(states) / job.arm / f"s{job.sparsity_index:02d}_r{job.restart:02d}.json"


def provenance(job, b1_model, reference_norm, p3, cfg):
    """What a model's saved fits were made from. A saved file is reused only if every entry matches."""
    return {
        "job": dataclasses.asdict(job),
        "weights_sha256": b1_model["weights_sha256"],
        "reference_norm": reference_norm,
        "p3_settings": dataclasses.asdict(p3),
        "ae_config": dataclasses.asdict(cfg),
        "count_version": VERSION,
        "count_py_sha256": file_sha256(count_module.__file__),
    }


def read_state(path, expected):
    """The saved fits, after checking they were made from what this run would use."""
    saved = json.loads(Path(path).read_text())
    for key, value in expected.items():
        if json.loads(json.dumps(saved.get(key))) != json.loads(json.dumps(value)):
            raise ValueError(f"{path} was made with another {key}: {saved.get(key)!r}, not {value!r}")
    return saved


def measure_and_save(job, settings, p3, cfg, checkpoints, states, b1_model, reference_norm):
    """Fits one model unless its file exists. The weights must be the file B1 recorded (its sha256), so the count is
    read on the model whose stored count P3 compares it with. Written whole under a temporary name, then renamed."""
    path = state_path(states, job)
    expected = provenance(job, b1_model, reference_norm, p3, cfg)
    if path.exists():
        return read_state(path, expected)
    weights = weights_path(checkpoints, job)
    if file_sha256(weights) != b1_model["weights_sha256"]:
        raise ValueError(f"{weights} is not the file B1 recorded for this model")
    model, _ = load_model(weights, settings, job)
    codes = hidden_codes(model, job.sparsity, job.restart, settings, p3.count_codes)
    record = {**expected, "fits": count_fits(codes, reference_norm, p3, cfg)}
    path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = path.with_name(f"{path.name}.tmp{os.getpid()}")
    partial_path.write_text(json.dumps(record, indent=1) + "\n")
    partial_path.replace(path)
    return record


def measure_all(jobs, measure, workers):
    """Runs measure on every job, workers at a time, printing each as it finishes; returns the records in job order."""
    records, start = {}, time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=single_thread) as pool:
        futures = {pool.submit(measure, job): job for job in jobs}
        try:
            for done, future in enumerate(as_completed(futures), start=1):
                job = futures[future]
                records[job] = future.result()
                elapsed = time.perf_counter() - start
                remaining = elapsed / done * (len(jobs) - done)
                print(f"[{done:3d}/{len(jobs)}] S={job.sparsity:.4f} restart {job.restart:2d}  elapsed "
                      f"{elapsed / 60:5.1f} min, about {remaining / 60:5.1f} min left", flush=True)
        except BaseException:
            pool.shutdown(cancel_futures=True)  # saved fits stay saved; rerunning resumes
            raise
    return [records[job] for job in jobs]


def model_rows(jobs, records, b1_models):
    """One row per model: its job, its stored count from B1, and each condition's count (the mean over seeds)."""
    rows = []
    for job, record in zip(jobs, records, strict=True):
        means = condition_means(record["fits"])
        rows.append({
            **dataclasses.asdict(job),
            "stored_count": b1_models[(job.sparsity_index, job.restart)]["stored_count"],
            **{f"count_{c}": means[c] for c in CONDITIONS},
            "fits": record["fits"],
        })
    return rows


def recorded_spearman(counts, stored):
    """A correlation that is recorded, not decided on: why it is undefined instead of stopping the run."""
    try:
        return spearman(counts, stored)
    except ValueError as error:
        return f"undefined: {error}"


def correlations(rows, seeds):
    """Spearman's correlation with the stored count of each condition's count, and of the raw count at each seed alone.
    Only the raw condition's mean over seeds decides P3; the rest are recorded."""
    stored = [r["stored_count"] for r in rows]
    by_condition = {c: recorded_spearman([r[f"count_{c}"] for r in rows], stored) for c in CONDITIONS}
    by_seed = {}
    for seed in seeds:
        raw = [next(f["count"] for f in r["fits"] if f["condition"] == "raw" and f["seed"] == seed) for r in rows]
        by_seed[str(seed)] = recorded_spearman(raw, stored)
    return {"by_condition": by_condition, "raw_by_seed": by_seed}


def by_sparsity(rows):
    """The mean and sample standard deviation over restarts of the stored count and each condition's count."""
    names = ["stored_count", *(f"count_{c}" for c in CONDITIONS)]
    summary = []
    for k in sorted({r["sparsity_index"] for r in rows}):
        cell = [r for r in rows if r["sparsity_index"] == k]
        entry = {"sparsity_index": k, "sparsity": cell[0]["sparsity"], "restarts": len(cell)}
        for name in names:
            values = [r[name] for r in cell]
            entry[f"{name}_mean"] = statistics.fmean(values)
            entry[f"{name}_sd"] = statistics.stdev(values) if len(values) > 1 else None
        summary.append(entry)
    return summary


def fit_summary(rows):
    """How the fits ended: how many stopped early, the epochs they ran, and the time they took."""
    fits = [f for r in rows for f in r["fits"]]
    return {
        "fits": len(fits),
        "stopped_early": sum(f["stopped_early"] for f in fits),
        "epochs_run_min": min(f["epochs_run"] for f in fits),
        "epochs_run_max": max(f["epochs_run"] for f in fits),
        "fit_seconds_total": sum(f["seconds"] for f in fits),
    }


def report(args, settings, p3, cfg, b1_results, rows):
    """The committed record: P3's outcome, the correlations, every model's counts, and what they were made from."""
    rho, outcome = p3_outcome([r["count_raw"] for r in rows], [r["stored_count"] for r in rows], p3.p3_spearman)
    return {
        "task": "Week 2 B3: count.py's count on the toy's standard arm in three conditions, and P3",
        "code": code_version(("src", "config.toml", "scripts/toy")),
        "count_py": {"version": VERSION, "sha256": file_sha256(count_module.__file__)},
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "platform": platform.platform(), "torch_threads_per_process": 1},
        "b1": {"source": str(STANDARD_GRID.relative_to(ROOT)), "code": b1_results["code"]},
        "settings": dataclasses.asdict(settings),
        "p3_settings": dataclasses.asdict(p3),
        "ae_config": dataclasses.asdict(cfg),
        "codes": "per model, h = W x on the first count_codes inputs B1's code statistics read (seed "
        "measure_seed_offset + restart); count.py fits on count_codes rows drawn from them by the autoencoder's seed "
        "and counts over all of them",
        "rescale_reference": "the standard arm's mean code norm at the model's sparsity, B1's code_mean_norm_mean",
        "models_read": len(rows),
        "p3": {"spearman": rho, "threshold": p3.p3_spearman, "outcome": outcome,
               "rule": "the raw count, the mean over seeds, against the stored count, across all sparsities and "
               "restarts; Spearman with average ranks for ties"},
        "correlations_recorded": correlations(rows, p3.count_seeds),
        "fit_summary": fit_summary(rows),
        "by_sparsity": by_sparsity(rows),
        "models": rows,
    }


def main():
    args = parse_args()
    settings = ToySettings.from_config(load()["toy"])
    if args.restarts is not None:
        settings = dataclasses.replace(settings, restarts=args.restarts)
    p3 = P3Settings.from_config(load()["toy_p3"])
    cfg = AEConfig() if args.max_epochs is None else AEConfig(max_epochs=args.max_epochs)
    b1_results, b1_models, reference_norms = read_b1(ToySettings.from_config(load()["toy"]))
    jobs = grid_jobs(ARM, settings)

    print(f"{len(jobs)} models, {len(CONDITIONS) * len(p3.count_seeds)} fits each, on {args.workers} processes",
          flush=True)
    measure = partial(_measure_job, settings=settings, p3=p3, cfg=cfg, args=args, b1_models=b1_models,
                      reference_norms=reference_norms)
    records = measure_all(jobs, measure, args.workers)
    rows = model_rows(jobs, records, b1_models)
    results = report(args, settings, p3, cfg, b1_results, rows)
    args.out.write_text(json.dumps(results, indent=1) + "\n")

    print(f"\n{'S':>7} {'stored':>7} {'raw':>7} {'rescale':>8} {'std':>7}")
    for s in results["by_sparsity"]:
        print(f"{s['sparsity']:7.4f} {s['stored_count_mean']:7.1f} {s['count_raw_mean']:7.2f} "
              f"{s['count_rescale_mean']:8.2f} {s['count_standardize_mean']:7.2f}")
    p3_result = results["p3"]
    print(f"\nP3: Spearman {p3_result['spearman']:.4f} against {p3.p3_spearman}: {p3_result['outcome']}")
    if p3_result["outcome"] != "pass":
        print("Record it and post it: the count is reported as not validated at this size (research doc, week 2).")
    print(f"written to {args.out}")
    return 0


def _measure_job(job, settings, p3, cfg, args, b1_models, reference_norms):
    """measure_and_save for one job, with that job's B1 record and reference norm (a top-level function, so the
    process pool can pickle it)."""
    return measure_and_save(job, settings, p3, cfg, args.checkpoints, args.states,
                            b1_models[(job.sparsity_index, job.restart)], reference_norms[job.sparsity_index])


if __name__ == "__main__":
    sys.exit(main())
