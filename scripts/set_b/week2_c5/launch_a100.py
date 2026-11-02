"""Start set (b)'s adversarial runs on the A100 from the config, three at a time (week 2, C5).

Once, before any run: clones the authors' code at the pinned commit and copies CIFAR-10 from the Hugging Face
repository (no download from the CIFAR server). Then starts train_one.py for each pending run, keeping
`concurrent` runs going on the one GPU until every run in the grid is done. A run whose model.pt is already on
Hugging Face is skipped; an interrupted run resumes from its newest checkpoint.

Usage, from the repository root on the A100 machine (HF_TOKEN set in the environment):
  python scripts/set_b/week2_c5/launch_a100.py --dry-run         # show the plan, start nothing
  python scripts/set_b/week2_c5/launch_a100.py                   # the whole grid, three at a time
  python scripts/set_b/week2_c5/launch_a100.py --jobs 0.01:0 0.02:0 0.03:0
  python scripts/set_b/week2_c5/launch_a100.py --smoke           # 2-epoch test of the whole kit
Each run's log: <work_dir>/logs/eps_<epsilon>_run_<index>.log (follow it with tail -f).
"""

import argparse
import os
import subprocess
import sys
import time
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent


def prepare(conf: dict, work: Path, token: str) -> None:
    """The authors' code at the pinned commit, and CIFAR-10 from Hugging Face; both once."""
    from huggingface_hub import snapshot_download

    authors = work / "superposition-measurement"
    if not (authors / ".git").exists():
        subprocess.run(["git", "clone", conf["authors"]["repo"], str(authors)], check=True)
    subprocess.run(["git", "-C", str(authors), "checkout", "-q", conf["authors"]["commit"]], check=True)

    data = work / "data" / "cifar-10-batches-py"
    if not (data / "test_batch").exists():
        print("copying CIFAR-10 from Hugging Face ...", flush=True)
        hf_path = conf["storage"]["cifar10_hf_path"]
        snapshot_download(conf["storage"]["hf_repo"], repo_type="model", token=token,
                          allow_patterns=f"{hf_path}/*", local_dir=work / "hf_data")
        data.parent.mkdir(parents=True, exist_ok=True)
        (work / "hf_data" / hf_path).rename(data)
    print("authors' code and CIFAR-10 ready in", work, flush=True)


def pending_jobs(conf: dict, token: str, base: str, requested: list[str] | None) -> list[tuple[float, int]]:
    from huggingface_hub import HfApi

    if requested:
        jobs = [(float(e), int(r)) for e, r in (j.split(":") for j in requested)]
    else:   # run index first, so the first three cover every epsilon once
        jobs = [(e, r) for r in conf["runs"]["run_indices"] for e in conf["runs"]["epsilons"]]
    files = set(HfApi(token=token).list_repo_files(conf["storage"]["hf_repo"]))
    todo = []
    for e, r in jobs:
        if f"{base}/eps_{e}/run_{r}/model.pt" in files:
            print(f"eps {e}, run {r}: already complete, skipped", flush=True)
        else:
            todo.append((e, r))
    return todo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=HERE / "a100.toml")
    ap.add_argument("--jobs", nargs="+", metavar="EPS:RUN", help="only these runs (default: the config's grid)")
    ap.add_argument("--concurrent", type=int, help="override the config's number of runs at a time")
    ap.add_argument("--smoke", action="store_true", help="2-epoch test of the kit (classes 0 and 1)")
    ap.add_argument("--dry-run", action="store_true", help="show the plan and stop")
    a = ap.parse_args()

    conf = tomllib.loads(a.config.read_text(encoding="utf-8"))
    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("set HF_TOKEN in the environment first (export HF_TOKEN=...)")
    work = Path(conf["storage"]["work_dir"]).expanduser()
    logs = work / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    concurrent = a.concurrent or conf["runs"]["concurrent"]
    smoke_prefix = f"smoke_test/a100/{int(time.time())}" if a.smoke else None
    base = smoke_prefix or conf["storage"]["prefix"]

    jobs = pending_jobs(conf, token, base, a.jobs)
    print(f"{len(jobs)} run(s) to train, {concurrent} at a time: "
          + ", ".join(f"eps {e} run {r}" for e, r in jobs), flush=True)
    if a.dry_run or not jobs:
        return
    prepare(conf, work, token)

    running: dict[subprocess.Popen, tuple[float, int, Path]] = {}
    failed = []
    try:
        while jobs or running:
            while jobs and len(running) < concurrent:
                e, r = jobs.pop(0)
                log = logs / f"eps_{e}_run_{r}.log"
                cmd = [sys.executable, str(HERE / "train_one.py"), "--config", str(a.config),
                       "--eps", str(e), "--run", str(r), "--log", str(log)]
                if smoke_prefix:
                    cmd += ["--smoke", smoke_prefix]
                f = open(log, "a", encoding="utf-8")   # noqa: SIM115 (closed when the process ends)
                running[subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)] = (e, r, log)
                print(f"{time.strftime('%H:%M:%S')} started eps {e} run {r} -> {log}", flush=True)
            time.sleep(30)
            for p in [p for p in running if p.poll() is not None]:
                e, r, log = running.pop(p)
                status = "finished" if p.returncode == 0 else f"FAILED (exit {p.returncode}); see {log}"
                if p.returncode != 0:
                    failed.append((e, r))
                print(f"{time.strftime('%H:%M:%S')} eps {e} run {r} {status}", flush=True)
    except KeyboardInterrupt:
        print("stopping the runs; each resumes from its newest checkpoint on the next launch", flush=True)
        for p in running:
            p.terminate()
        raise
    print("all done" if not failed else f"failed: {failed}; rerun the launcher to resume them", flush=True)


if __name__ == "__main__":
    main()
