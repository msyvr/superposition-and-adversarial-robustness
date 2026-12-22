"""Layer3.1 endpoint refits for #110. Dry by default. Use from the reviewed repo root."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = Path.cwd()
PLAN = HERE / "layer3_plan.json"
PINS = HERE / "refit_pins.json"
FILES = (
    "scripts/set_b/week4_b2/b2_topk_refit.py",
    "scripts/set_b/week4_c1/c1_measure.py",
    "src/iuha/measures/count.py",
    "src/iuha/measures/topk.py",
    "scripts/set_b/week4_c1/c1_rescale_t4_ref.json",
)


def sha(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def need(test, msg):
    if not test:
        raise ValueError(msg)


def pins():
    return {name: sha(ROOT / name) for name in FILES} | {
        "plan": sha(PLAN),
        "runner": sha(Path(__file__)),
    }


def checks(data):
    need(pins() == json.loads(PINS.read_text()), "source or plan changed")
    need(
        data["stage"] == "layer3.1"
        and data["rows"] == 640000
        and data["epochs"] == 150
        and data["k"] == 16,
        "stage",
    )
    jobs = sorted({key.rsplit("/", 2)[0] for key in data["fits"]})
    need(len(jobs) == 6 and len(data["fits"]) == 24, "grid")
    return jobs


def validate(fit, spec):
    need(
        fit["k"] == 16
        and fit["seed"] == spec["seed"]
        and fit["condition"] == spec["condition"]
        and fit["rows"] == 640000,
        "identity",
    )
    need(
        fit["config"]["max_epochs"] == 150 and not fit["config"]["stop_early"], "epochs"
    )
    for name in ("epoch_errors", "epoch_losses", "epoch_dead_latents"):
        seq = fit[name]
        need(len(seq) == 150 and all(math.isfinite(x) and x >= 0 for x in seq), name)
    need(min(fit["epoch_losses"]) > 0, "nonpositive loss")
    for epoch in (50, 150):
        need(fit["error_at"][str(epoch)] == fit["epoch_errors"][epoch - 1], "score")


def registration():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)

    need(not git("status", "--porcelain"), "dirty source")
    source = git("rev-parse", "HEAD").decode().strip()
    need(source == git("rev-parse", "origin/main").decode().strip(), "use updated main")
    # Deliberately fail closed if the proposed rule is amended before merge.
    proposed = git("show", "7f2768651c9ad4311ee328459433e5a5aac64230:docs/prereg.md")
    marker = b"### December 17, 2026: TopK convergence at set (b)"
    need(
        marker in proposed
        and proposed[proposed.index(marker) :].strip()
        in git("show", "HEAD:docs/prereg.md"),
        "review #110 registration",
    )
    return source


def run(data, job, work):
    source = registration()
    need(bool(os.getenv("SLURM_JOB_ID")), "Slurm allocation required")
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/set_b/week4_b2")]
    import b2_topk_refit as b2
    import torch

    from iuha.measures import count

    device = b2.pick_device()
    need(
        device.type == "cuda"
        and torch.cuda.get_device_name(0) == data["gpu"]
        and str(torch.__version__) == data["torch"],
        "platform",
    )
    need(
        not torch.backends.cuda.matmul.allow_tf32
        and not torch.backends.cudnn.allow_tf32,
        "precision",
    )
    need(b2.K == 16 and b2.EPOCHS == 150 and b2.COMPARE_AT == (50, 150), "B2 settings")
    work.mkdir(parents=True, exist_ok=True)
    items = {k: v for k, v in data["fits"].items() if k.startswith(job + "/")}
    need(len(items) == 4, "job size")
    specs = list(items.values())
    model_path = specs[0]["model"]
    need(all(s["model"] == model_path for s in specs), "mixed models")
    hub = SimpleNamespace(token=None)  # cached CIFAR and checkpoint bytes only
    setb = b2.c1_measure.SetB(hub, work)
    need(setb.fingerprint == data["images_fingerprint"], "image order")
    from training import load_model

    expected = json.loads((HERE / "checkpoint110.json").read_bytes())[model_path]
    ckpt = Path(os.environ["C5_BLOBS"]) / expected
    with ckpt.open("rb") as stream:
        model_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    need(model_sha == expected, "checkpoint differs from committed A5")
    model, _ = load_model(str(ckpt), device=device)
    acts = count.extract_activations(
        count.load_for_measurement(model), setb.images, data["stage"]
    )
    need(
        tuple(acts.shape) == (10000, 256, 64) and torch.isfinite(acts).all().item(),
        "activations",
    )
    del model
    for key, spec in items.items():
        path = work / (key.replace("/", "_") + ".json")
        identity = {
            "source": source,
            "pins": pins(),
            "model_sha256": model_sha,
            "key": key,
            "spec": spec,
            "platform": b2.platform_record(device),
            "stage": data["stage"],
            "image_order": setb.fingerprint,
        }
        if path.exists():
            record = json.loads(path.read_text())
            need(record["identity"] == identity, "stale result")
            validate(record["fit"], spec)
            continue
        fit = b2.one_fit(
            acts, spec["condition"], spec["reference_norm"], spec["seed"], 150, device
        )
        validate(fit, spec)
        tmp = path.with_suffix("." + os.environ["SLURM_JOB_ID"] + ".tmp")
        with tmp.open("x") as f:
            json.dump(
                {"identity": identity, "fit": fit, "slurm": os.environ["SLURM_JOB_ID"]},
                f,
                allow_nan=False,
            )
        os.link(tmp, path)
        tmp.unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--index", type=int)
    parser.add_argument("--work", type=Path)
    args = parser.parse_args()
    data = json.loads(PLAN.read_text())
    jobs = checks(data)
    if not args.execute:
        print(json.dumps(dict(enumerate(jobs)), indent=2))
        return
    need(
        args.index in range(6) and args.work is not None,
        "select one model and its work directory",
    )
    run(data, jobs[args.index], args.work / str(args.index))


if __name__ == "__main__":
    main()
