"""Single-run entry point. Inspect by default. Requires committed registration and plan."""

import argparse
import hashlib
import json
import os
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from arm import GAUSS, WD, Pilot, Run, decide, planned_runs
from runtime import EXPECTED, ROOT, TRAINING, digest, install, require

MARKER = "prereg-set-b-nonadversarial-v1"
BASE = Path("scripts/set_b/week11_control")
FIRST = (
    {Run("gaussian", v, 42) for v in GAUSS}
    | {Run("weight_decay", v, 42) for v in WD}
    | {Run("bounded", 0.03, s) for s in (42, 43, 44)}
)


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def committed(rev, name):
    require(bool(re.fullmatch("[0-9a-f]{40}", rev)), "full commit required")
    git("merge-base", "--is-ancestor", rev, "origin/main")
    return git("show", f"{rev}:{name}")


def document(rev, name):
    return json.loads(committed(rev, BASE / name))


def select(rows):
    required = {"kind", "level", "seed", "clean_pct", "norm_ratio", "model_sha256"}
    seen = {}
    for row in rows:
        require(
            set(row) == required and re.fullmatch("[a-f0-9]{64}", row["model_sha256"]),
            "pilot schema",
        )
        run = Run(row["kind"], row["level"], row["seed"])
        require(
            run.kind in ("gaussian", "weight_decay")
            and run.seed == 42
            and run not in seen,
            "duplicate or wrong pilot",
        )
        seen[run] = Pilot(row["clean_pct"], row["norm_ratio"])
    require(
        len({r["model_sha256"] for r in rows}) == len(rows), "duplicate pilot weights"
    )
    return decide(
        *(
            {r.level: p for r, p in seen.items() if r.kind == kind}
            for kind in ("gaussian", "weight_decay")
        )
    )


def authorize(plan_rev, selection_rev=None):
    plan = document(plan_rev, "execution.json")
    require(
        plan["status"] == "REVIEWED_FOR_EXECUTION"
        and plan["runtime"] == EXPECTED
        and plan.get("training_runtime") == TRAINING,
        "unreviewed plan or runtime",
    )
    reg = plan["registration"]
    section = committed(reg, "docs/prereg.md")
    require(
        section.count(MARKER.encode()) == 1
        and hashlib.sha256(section).hexdigest() == plan["prereg_sha256"],
        "registration",
    )
    git("merge-base", "--is-ancestor", reg, plan_rev)
    head = git("rev-parse", "HEAD").decode().strip()
    require(
        head == plan["source"] and not git("status", "--porcelain"),
        "require clean frozen source",
    )
    git("merge-base", "--is-ancestor", head, plan_rev)
    require(
        MARKER.encode() in git("show", "origin/main:docs/prereg.md"), "withdrawn marker"
    )
    from stage import pins as expected_pins

    refs = plan["baseline_sha256"]
    require(refs == expected_pins(), "six historical baseline hashes")
    require(
        set(refs) == {"ncsa", "t4"} and all(len(v) == 3 for v in refs.values()),
        "baseline series",
    )
    pins = [p for v in refs.values() for p in v]
    require(
        len(set(pins)) == 6 and all(re.fullmatch("[a-f0-9]{64}", p) for p in pins),
        "baseline pins",
    )
    if selection_rev is None:
        return plan, FIRST, None
    git("merge-base", "--is-ancestor", plan_rev, selection_rev)
    sel = document(selection_rev, "selection.json")
    require(sel["plan_commit"] == plan_rev, "selection from another plan")
    calc = select(sel["pilots"])
    require(
        json.loads(json.dumps(calc)) == sel["choice"], "selection disagrees with pilots"
    )
    _, final = planned_runs(calc)
    return plan, final - FIRST, sel


EXTRA = {Run("double_clean", 2.0, seed) for seed in (42, 43, 44)}


# End of January 13, 2027 in Illinois (CST). Changing it requires a dated decision.
START_BEFORE = datetime(2027, 1, 14, 6, tzinfo=UTC)


def check_start(target, binding, checkpoint, now):
    path = target / "started.json"
    if path.exists():
        record = json.loads(path.read_bytes())
        started = datetime.fromisoformat(record["started_utc"])
        require(
            record["binding"] == binding and started <= now and started < START_BEFORE,
            "invalid follow-up start",
        )
        require(
            checkpoint is not None or now < START_BEFORE, "no checkpoint before cutoff"
        )
    else:
        require(now < START_BEFORE and checkpoint is None, "follow-up start cutoff")
        save(path, {"binding": binding, "started_utc": now.isoformat()})


def followup_record(root, plan_rev, selection_rev, selection):
    from report import size_evidence

    folder = root / "reports" / plan_rev / selection_rev
    files, interval = size_evidence(folder)
    return {
        "plan_commit": plan_rev,
        "selection_commit": selection_rev,
        "size_first_sha256": files,
        "start_before_utc": START_BEFORE.isoformat(),
        "ncsa_stored_rescaled_difference": interval,
        "train_double_clean": interval["low"] > 0,
    }


def wave(root, plan_rev, selection_rev, followup_rev):
    plan, runs, selection = authorize(plan_rev, selection_rev)
    if followup_rev is None:
        return plan, runs, selection
    require(selection is not None, "follow-up requires selection")
    git("merge-base", "--is-ancestor", selection_rev, followup_rev)
    recorded = document(followup_rev, "followup.json")
    expected = followup_record(root, plan_rev, selection_rev, selection)
    require(
        recorded == expected and expected["train_double_clean"] is True,
        "follow-up not triggered or stale",
    )
    return plan, EXTRA, selection


def setup(data, *, training=False):
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    root = data.resolve()
    for suffix in ["batches.meta", "test_batch"] + [
        f"data_batch_{i}" for i in range(1, 6)
    ]:
        require(
            (root / "cifar-10-batches-py" / suffix).is_file(),
            "stage CIFAR-10 locally first",
        )
    kit, cfg, runtime = install(os.environ["CONTROL_AUTHOR_DIR"], training=training)
    cfg["data_dir"] = str(root)
    from torchvision.datasets import CIFAR10

    for train in (False, True):
        CIFAR10(root=str(root), train=train, download=False)
    trainset, test = kit.create_dataloaders_from_config(cfg)
    require(
        len(trainset.dataset) == 50000 and len(test.dataset) == 10000,
        "all classes required",
    )
    ds = test.dataset
    order = torch.randperm(len(ds.data), generator=torch.Generator().manual_seed(42))
    require(
        hashlib.sha256(order.numpy().tobytes()).hexdigest()[:16] == "a903dedb0eb5cfd3",
        "test order",
    )
    monitor = DataLoader(
        TensorDataset(ds.data[order[:1000]], ds.targets[order[:1000]]), batch_size=500
    )
    return kit, cfg, runtime, monitor, trainset.dataset, ds, order


def save(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(record, indent=2, allow_nan=False, sort_keys=False)
    with path.open("x", encoding="utf8") as f:
        f.write(raw + "\n")


def train(run, root, data, plan_rev, selection_rev, followup_rev=None):
    from kit_adapter import monitor_control

    plan, allowed, _ = wave(root, plan_rev, selection_rev, followup_rev)
    require(run in allowed, "outside committed training wave")
    kit, cfg, runtime, loader, *_ = setup(data, training=True)
    cfg_attack = kit.create_attack_config(cfg)
    target = root.resolve() / run.prefix()
    target.mkdir(parents=True, exist_ok=True)
    binding = {
        "identity": run.identity(),
        "plan": plan_rev,
        "selection": selection_rev,
        "followup": followup_rev,
        "source": plan["source"],
        "runtime": runtime,
    }
    path = target / "binding.json"
    if path.exists():
        require(json.loads(path.read_bytes()) == binding, "foreign run")
    else:
        require(not any(target.iterdir()), "unbound output")
        save(path, binding)

    def monitor(model):
        return monitor_control(
            model,
            run,
            loader,
            cfg_attack,
            kit.evaluate_model,
            kit.evaluate_model_performance,
        )

    import fcntl

    with (target / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        checkpoint, _ = kit.find_resume_checkpoint(target)
        if run in EXTRA:
            check_start(target, binding, checkpoint, datetime.now(UTC))
        kit.train_with_checkpoints(
            cfg,
            0.0,
            run.seed - 42,
            target,
            every=10,
            resume_from=checkpoint,
            eval_robustness=False,
            monitor=monitor,
            per_epoch_adv_eval=False,
            control=run,
        )
        history = json.loads((target / "history.json").read_bytes())
        require(
            len(history["perturbation_rms"]) == len(history["val_acc"]) == 200,
            "incomplete",
        )
        save(
            target / "complete.json",
            {
                **binding,
                "model_sha256": digest(target / "model.pt"),
                "history_sha256": digest(target / "history.json"),
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--selection")
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument(
        "--execute", type=int, help="zero-based index in the inspected wave"
    )
    parser.add_argument("--followup")
    parser.add_argument("--decision-out", type=Path)
    args = parser.parse_args()
    _, runs, selection = wave(args.work, args.plan, args.selection, args.followup)
    if args.decision_out:
        require(
            selection is not None and args.execute is None and not args.followup,
            "decision only after selection",
        )
        save(
            args.decision_out,
            followup_record(args.work, args.plan, args.selection, selection),
        )
        raise SystemExit(0)
    ordered = sorted(runs, key=lambda r: r.prefix())
    if args.execute is None:
        for i, r in enumerate(ordered):
            print(i, r.prefix())
    else:
        require(0 <= args.execute < len(ordered), "run index")
        train(
            ordered[args.execute],
            args.work,
            args.data,
            args.plan,
            args.selection,
            args.followup,
        )
