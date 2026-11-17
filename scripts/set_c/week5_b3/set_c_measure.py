"""Week 5 B3: week 4 C1's measures on set (c)'s six models, at layer4.1.

Written by team iuha (Track B). The six models are week 4 B4's (#62): ResNet-18s trained with standard training on
Ilyas et al.'s robust_CIFAR and non_robust_CIFAR, three seeds each. This script measures them with C1's own code
(scripts/set_b/week4_c1/c1_measure.py, imported, not copied): the same 10,000 test images in the same order, the same
activation extraction, and c1_measure.measure for the activation statistics, the count and the comparison statistic
(raw, global rescale, standardize) and the TopK error (standardize and global rescale; k = 8, 16, 32).

What set (c) changes, each as docs/prereg.md's section of November 10 records:
  * the global rescale's reference is the mean clean norm of all six models (the week plan's B3);
  * the models had no training attack, so, as for set (b)'s epsilon = 0 models, the clean tensor fills the count's and
    the comparison statistic's adversarial slot, with autoencoder seeds s3 and s4. c1_measure does this for any model
    whose epsilon is 0, which is how set (c)'s models are entered;
  * all six are measured on one platform, a Kaggle T4, and every file records the GPU and the torch version.

Each model.pt is checked against the SHA-256 that week 4 B4 recorded (scripts/set_c/week4_b4/runs_summary.json) before
anything is measured on it. Results go to Hugging Face under set_c/week5_b3/ as they finish; a rerun skips finished
files.

On a GPU, HF_TOKEN set (on Kaggle, build_kernel.py's kernel runs these in order):
  python scripts/set_c/week5_b3/set_c_measure.py --norms                # the six norms and the reference
  python scripts/set_c/week5_b3/set_c_measure.py --groups robust        # one process per GPU
  python scripts/set_c/week5_b3/set_c_measure.py --groups non_robust
  python scripts/set_c/week5_b3/set_c_measure.py --report               # no GPU: set_c_values.csv/.md, set_c_rescale.json
"""

import argparse
import csv
import hashlib
import json
import statistics
import sys
import time
import tomllib
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "set_b" / "week4_c1"))
import c1_measure as c1  # C1's own code, so set (c) is measured as set (b) was

REFERENCE = "set_c"                     # the global rescale's reference: all six set (c) models
STAGE = "layer4.1"                      # C1's stage
RUNS = (0, 1, 2)                        # training seeds 42, 43, 44
SETS = {"robust": "robust_CIFAR", "non_robust": "non_robust_CIFAR"}   # decision.py's group names -> training sets
GROUPS = {group: [(0.0, run, f"set_c/cifar10_resnet18/batch128/{name}/run_{run}/model.pt") for run in RUNS]
          for group, name in SETS.items()}
HF_PREFIX = "set_c/week5_b3"
REFERENCE_PATH = f"{HF_PREFIX}/reference.json"
RUNS_SUMMARY = ROOT / "scripts" / "set_c" / "week4_b4" / "runs_summary.json"
UPLOAD_TRIES = 5                        # two GPUs commit to one repository; a rejected commit is retried
KINDS = (("stats", ("all",)), ("count", c1.CONDITIONS), ("comparison", c1.CONDITIONS), ("topk", c1.TOPK_CONDITIONS))


def result_dir(reference: str, group: str, eps: float, run: int, stage: str) -> str:
    """Where one model's result files go; c1_measure.measure calls this in place of its own."""
    return f"{HF_PREFIX}/measures/{group}/run_{run}/{stage}"


def norms_path(group: str, run: int) -> str:
    return f"{HF_PREFIX}/norms/{group}/run_{run}.json"


def expected_sha256() -> dict:
    """{model path: SHA-256} as week 4 B4 recorded them after training."""
    runs = json.loads(RUNS_SUMMARY.read_text(encoding="utf-8"))["runs"]
    by_run = {(r["set"], r["run"]): r["model_sha256"] for r in runs}
    return {path: by_run[(SETS[group], run)] for group, models in GROUPS.items() for _, run, path in models}


def register() -> None:
    """Enter set (c)'s groups and result folder into C1's module, so c1_measure.measure runs on them unchanged."""
    c1.GROUPS = {**c1.GROUPS, **GROUPS}
    c1.result_dir = result_dir


def norm_record(clean_norm: float) -> dict:
    """One model's norms in C1's shape. The adversarial slot holds the clean tensor, so its norm is the clean one."""
    return {STAGE: {"clean": clean_norm, "adversarial": clean_norm}}


def reference(records: list[dict]) -> dict:
    """The global rescale's reference: the mean norm over all six models (c1_measure.reference_norms)."""
    if len(records) != sum(len(models) for models in GROUPS.values()):
        raise ValueError(f"the reference is the mean over all six models, got {len(records)}")
    return c1.reference_norms(records)


def measure_arguments(groups: list[str]) -> SimpleNamespace:
    """c1_measure.measure's arguments for C1's registered measurement at layer4.1."""
    return SimpleNamespace(groups=list(groups), epsilons=None, runs=list(RUNS), stages=[STAGE],
                           conditions=list(c1.CONDITIONS), topk=True, topk_conditions=list(c1.TOPK_CONDITIONS),
                           reference=REFERENCE)


class Hub(c1.Hub):
    """C1's Hub, retrying an upload that Hugging Face rejects while the other GPU's process commits."""

    def write_json(self, obj, path: str) -> None:
        for attempt in range(1, UPLOAD_TRIES + 1):
            try:
                super().write_json(obj, path)
                return
            except Exception as error:  # any upload failure is retried, then raised
                if attempt == UPLOAD_TRIES:
                    raise RuntimeError(f"could not upload {path} after {UPLOAD_TRIES} tries") from error
                print(f"upload of {path} failed ({error}); retry {attempt}", flush=True)
                time.sleep(10 * attempt)


def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def norms_pass(hub: Hub, setb) -> list[dict]:
    """Each model's mean clean activation norm at layer4.1, after its model.pt's SHA-256 is checked."""
    from huggingface_hub import hf_hub_download

    from iuha.measures import count
    expected, records = expected_sha256(), []
    for group, models in GROUPS.items():
        for _, run, path in models:
            p = norms_path(group, run)
            if p in hub.files:
                records.append(hub.read_json(p)["norms"])
                continue
            sha = file_sha256(hf_hub_download(c1.HF_REPO, path, repo_type="model", token=hub.token))
            if sha != expected[path]:
                sys.exit(f"{path}: SHA-256 {sha} is not week 4 B4's {expected[path]}")
            print(f"norms: {group} run {run}", flush=True)
            model = setb.load(path)
            clean = count.extract_activations(model, setb.images, STAGE)
            record = norm_record(count.mean_activation_norm(clean))
            hub.write_json({"group": group, "set": SETS[group], "run": run, "training_seed": 42 + run,
                            "model": path, "model_sha256": sha, "norms": record,
                            "accuracy_clean": setb.accuracy(model, setb.images),
                            "images_fingerprint": setb.fingerprint, **c1.platform()}, p)
            records.append(record)
            del model, clean
    return records


def collect(hub) -> tuple[list[dict], list[dict]]:
    """The value rows (one per model and condition) and the six models' records, from Hugging Face's files."""
    rows, models = [], []
    for group, entries in GROUPS.items():
        for _, run, path in entries:
            d = result_dir(REFERENCE, group, 0.0, run, STAGE)
            missing = [f"{what}_{cond}" for what, conds in KINDS for cond in conds
                       if f"{d}/{what}_{cond}.json" not in hub.files]
            if norms_path(group, run) not in hub.files:
                missing.append("norms")
            if missing:
                raise ValueError(f"{group} run {run} is not finished: {', '.join(missing)} missing")
            norms, stats = hub.read_json(norms_path(group, run)), hub.read_json(f"{d}/stats_all.json")
            models.append({"group": group, "set": SETS[group], "run": run, "training_seed": 42 + run, "model": path,
                           "model_sha256": norms["model_sha256"], "mean_norm_clean": norms["norms"][STAGE]["clean"],
                           "accuracy_clean": stats["accuracy"]["clean"], "gpu": norms["gpu"],
                           "torch": norms["torch"]})
            scale = c1.rescale_inputs(hub.read_json(f"{d}/count_rescale.json"))
            for cond in c1.CONDITIONS:
                c, k = hub.read_json(f"{d}/count_{cond}.json"), hub.read_json(f"{d}/comparison_{cond}.json")
                t = hub.read_json(f"{d}/topk_{cond}.json")["error"] if cond in c1.TOPK_CONDITIONS else {}
                rows.append({
                    "reference": REFERENCE, "group": group, "set": SETS[group], "run": run,
                    "training_seed": 42 + run, "stage": STAGE, "condition": cond,
                    "count": c["count"], "count_clean": c["clean_mean"], "count_adversarial": c["adversarial_mean"],
                    "fit_counts": " / ".join(f"{x:.4f}" for x in c["fit_counts"]),
                    "comparison": k["statistic"], "comparison_clean": (k.get("clean") or {}).get("statistic"),
                    "topk_k8": t.get("8"), "topk_k16": t.get("16"), "topk_k32": t.get("32"), **scale})
    platforms = {(m["gpu"], m["torch"]) for m in models}
    if len(platforms) != 1:
        raise ValueError(f"set (c) is measured on one platform, found {sorted(platforms)}")
    return rows, models


def write_report(hub, out: Path) -> None:
    rows, models = collect(hub)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "set_c_values.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "set_c_rescale.json").write_text(json.dumps({
        "reference_group": REFERENCE, "stage": STAGE,
        "reference_norms": hub.read_json(REFERENCE_PATH)["reference_norms"],
        "reference_definition": "the mean over all six set (c) models of their mean clean activation norm "
                                "(count.mean_activation_norm); the clean tensor fills the adversarial slot, so the "
                                "adversarial reference equals the clean one",
        "platform": {"gpu": models[0]["gpu"], "torch": models[0]["torch"], "allow_tf32": False},
        "models": models,
        "sources": {"reference": REFERENCE_PATH, "norms": f"{HF_PREFIX}/norms/<group>/run_<r>.json",
                    "per_model": f"{HF_PREFIX}/measures/<group>/run_<r>/{STAGE}/"},
    }, indent=1) + "\n", encoding="utf-8")

    def fmt(v, digits=2):
        return "" if v is None else f"{v:.{digits}f}"
    lines = ["# Week 5 B3: set (c)'s count, comparison statistic and TopK error (layer4.1)", "",
             (f"Global rescale to the mean clean norm of all six models. {models[0]['gpu']}, torch "
              f"{models[0]['torch']}, TF32 off."), "",
             "| group | run | condition | count | comparison | TopK error, k = 16 |", "| --- " * 6 + "|"]
    lines += [f"| {r['group']} | {r['run']} | {r['condition']} | {fmt(r['count'])} | {fmt(r['comparison'])} | "
              f"{fmt(r['topk_k16'], 4)} |" for r in rows]
    lines += ["", "| group | run | clean accuracy | mean clean norm |", "| --- " * 4 + "|"]
    lines += [f"| {m['group']} | {m['run']} | {fmt(m['accuracy_clean'])} | {fmt(m['mean_norm_clean'], 4)} |"
              for m in models]
    (out / "set_c_values.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", nargs="+", choices=list(GROUPS), default=list(GROUPS))
    ap.add_argument("--norms", action="store_true", help="only the six norms and the reference")
    ap.add_argument("--report", action="store_true", help="collect the finished results into --out (no GPU)")
    ap.add_argument("--work", type=Path, default=Path.home() / "set_c_work")
    ap.add_argument("--out", type=Path, default=HERE)
    a = ap.parse_args()

    seeds = tuple(tomllib.loads((ROOT / "config.toml").read_text(encoding="utf-8"))["seeds"]["autoencoder"])
    if len(seeds) != 4:
        sys.exit(f"config.toml [seeds] autoencoder must hold s1-s4, got {seeds}")
    a.work.mkdir(parents=True, exist_ok=True)
    hub = Hub(c1.hf_token(), a.work)
    if a.report:
        write_report(hub, a.out)
        return

    import torch
    if not torch.cuda.is_available():
        sys.exit("no GPU: the fits need one (on Kaggle: Accelerator GPU T4 x2)")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    missing = sorted(p for models in GROUPS.values() for _, _, p in models if p not in hub.files)
    if missing:
        sys.exit("missing models: " + ", ".join(missing))
    print(f"GPU: {torch.cuda.get_device_name(0)}; torch {torch.__version__}; TF32 off; seeds {seeds}; "
          f"groups {a.groups}", flush=True)
    register()
    setb = c1.SetB(hub, a.work)
    refs = reference(norms_pass(hub, setb))
    if REFERENCE_PATH not in hub.files:
        hub.write_json({"reference_group": REFERENCE, "reference_norms": refs, **c1.platform(),
                        "models": [p for models in GROUPS.values() for _, _, p in models]}, REFERENCE_PATH)
    stored = hub.read_json(REFERENCE_PATH)["reference_norms"]
    if stored != refs:
        sys.exit(f"the reference on Hugging Face ({stored}) is not the six norms' mean ({refs})")
    print("reference norms:", json.dumps(refs), flush=True)
    if a.norms:
        return
    c1.measure(measure_arguments(a.groups), hub, setb, refs, seeds)
    print(f"\ndone: {a.groups}; mean clean norm over the six "
          f"{statistics.mean([refs[STAGE]['clean']]):.4f}", flush=True)


if __name__ == "__main__":
    main()
