"""Week 4 C1 and C5: activation statistics, the count and the comparison statistic on set (b)'s models, at layer4.1
(C1) and at relu, layer1.1, layer2.1 and layer3.1 (C5, secondary). TopK is added once topk.py (#22) is merged.

Per model and stage:
  * activation statistics (as week 2 C2: mean, per-channel mean and std, mean row norm; plus the fraction of zeros
    and the dead channels), on clean inputs and, for epsilon > 0, on adversarial inputs;
  * the count (count.py) in the three conditions, raw, global rescale and standardize, on clean inputs at seeds s1,
    s2 and on adversarial inputs from the model's own training attack at its own epsilon at s1, s2 (at epsilon = 0,
    where adversarial inputs equal clean ones, s3, s4 on the clean activations); the model's count is the mean of
    its clean and adversarial means;
  * the comparison statistic (comparison.py) in the same three conditions, from the same activations.
The global rescale brings each model to the mean norm of the reference group's three epsilon = 0 models, separately
for clean and adversarial inputs: the T4 models (registered) or, for A7's second primary, the NCSA controls.

Model groups (--groups): t4 (the registered epsilon = 0 models, week 2 C1), adversarial (the nine, week 3 C2),
ncsa (A7's epsilon = 0 controls). Results go to Hugging Face under week4_c1/<reference>_ref/<group>/eps_<e>/
run_<i>/<stage>/ as they finish; a rerun skips finished files. --report collects them into a table: with
--stages layer4.1, c1_values_<reference>_ref.csv/.md (C1); with --stages layer3.1 layer2.1 layer1.1 relu,
c5_values_<reference>_ref.csv/.md (C5); with every stage (the default), c1_c5_values_<reference>_ref.csv/.md.

From the repository root, on a machine with a GPU, HF_TOKEN set:
  uv run --with torchvision --with nnsight --with huggingface_hub \
      python scripts/set_b/week4_c1/c1_measure.py --groups t4 adversarial --stages layer4.1
  (C6 and C3 first: --groups t4 adversarial --epsilons 0 0.03 --stages layer4.1 --conditions raw)
  uv run --with huggingface_hub python scripts/set_b/week4_c1/c1_measure.py --report --stages layer4.1
"""

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import time
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
HF_REPO = "algoverse-iua/week2-c1-checkpoints"
CIFAR_HF_PATH = "data/cifar-10-batches-py"
AUTHORS_REPO = "https://github.com/leonardbereska/superposition-measurement"
AUTHORS_COMMIT = "acd8e776a7a484488726378724f4b1b047837947"
STAGES = ("layer4.1", "layer3.1", "layer2.1", "layer1.1", "relu")   # C1's stage first, then C5's
CONDITIONS = ("raw", "rescale", "standardize")
RUNS = (0, 1, 2)
IMAGE_SEED = 42                # the C2/C3 order of the 10,000 test images
ATTACK_SEED = 0                # the adversarial inputs' random start, the same for every model
TRAIN_BATCH = 128
GROUPS = {
    "t4": [(0.0, r, f"week2_c1/cifar10_resnet18/batch{TRAIN_BATCH}/eps_0.0/run_{r}/model.pt") for r in RUNS],
    "adversarial": [(e, r, f"set_b/cifar10_resnet18/batch{TRAIN_BATCH}/eps_{e}/run_{r}/model.pt")
                    for e in (0.01, 0.02, 0.03) for r in RUNS],
    "ncsa": [(0.0, r, f"set_b_ncsa_controls/cifar10_resnet18/batch{TRAIN_BATCH}/eps_0.0/run_{r}/model.pt")
             for r in RUNS],
}


def selected(group: str, epsilons) -> list:
    """The group's (epsilon, run, path) entries, limited to `epsilons` if given."""
    return [m for m in GROUPS[group] if epsilons is None or m[0] in epsilons]


def result_dir(reference: str, group: str, eps: float, run: int, stage: str) -> str:
    return f"week4_c1/{reference}_ref/{group}/eps_{eps}/run_{run}/{stage}"


def reference_norms(norm_records: list[dict]) -> dict:
    """{stage: {"clean": mean, "adversarial": mean}} over the reference group's per-model norm records."""
    stages = norm_records[0].keys()
    return {s: {k: statistics.mean(r[s][k] for r in norm_records) for k in ("clean", "adversarial")} for s in stages}


def hf_token() -> str:
    token = os.environ.get("HF_TOKEN")
    if not token:
        try:
            from kaggle_secrets import UserSecretsClient
            token = UserSecretsClient().get_secret("HF_TOKEN")
        except ImportError:
            pass
    if not token:
        sys.exit("set HF_TOKEN in the environment (on Kaggle: attach the HF_TOKEN secret)")
    return token


class Hub:
    def __init__(self, token: str, work: Path):
        from huggingface_hub import HfApi
        self.token, self.work = token, work
        self.api = HfApi(token=token)
        self.files = set(self.api.list_repo_files(HF_REPO))

    def write_json(self, obj, path: str) -> None:
        local = self.work / "results" / path
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")
        self.api.upload_file(path_or_fileobj=str(local), path_in_repo=path, repo_id=HF_REPO, repo_type="model",
                             commit_message=f"C1 {path}")
        self.files.add(path)

    def read_json(self, path: str):
        from huggingface_hub import hf_hub_download
        return json.loads(Path(hf_hub_download(HF_REPO, path, repo_type="model", token=self.token))
                          .read_text(encoding="utf-8"))


def activation_stats(acts, chunk: int = 500) -> dict:
    """Week 2 C2's statistics of [images, channels, positions] activations, plus zeros and dead channels."""
    import torch

    from iuha.measures import count
    mean_c, std_c = count.channel_stats(acts, chunk)
    zeros, total, ch_max = 0, 0, None
    for i in range(0, acts.shape[0], chunk):
        a = acts[i:i + chunk]
        zeros += int((a == 0).sum())
        total += a.numel()
        m = a.amax(dim=(0, 2))
        ch_max = m if ch_max is None else torch.maximum(ch_max, m)
    return {
        "channels": acts.shape[1], "positions": acts.shape[2], "rows": acts.shape[0] * acts.shape[2],
        "mean": float(mean_c.mean()), "mean_norm": count.mean_activation_norm(acts, chunk),
        "per_channel_mean": mean_c.tolist(), "per_channel_std": std_c.tolist(),
        "fraction_zero": zeros / total, "dead_channels": int((ch_max <= 0).sum()),
    }


class SetB:
    """Bereska et al.'s code at the pinned commit: models, the 10,000 test images, their training attack."""

    def __init__(self, hub: Hub, work: Path):
        import torch
        from huggingface_hub import snapshot_download
        self.hub, self.work = hub, work
        authors = work / "superposition-measurement"
        if not (authors / ".git").exists():
            subprocess.run(["git", "clone", "-q", AUTHORS_REPO, str(authors)], check=True)
        subprocess.run(["git", "-C", str(authors), "checkout", "-q", AUTHORS_COMMIT], check=True)
        sys.path.insert(0, str(authors / "experiments" / "adversarial"))
        from config import get_default_config, update_config
        from main import create_attack_config, create_dataloaders_from_config
        data = work / "data"
        if not (data / "cifar-10-batches-py" / "test_batch").exists():
            snapshot_download(HF_REPO, repo_type="model", token=hub.token, allow_patterns=f"{CIFAR_HF_PATH}/*",
                              local_dir=work / "hf_data")
            data.mkdir(parents=True, exist_ok=True)
            (work / "hf_data" / CIFAR_HF_PATH).rename(data / "cifar-10-batches-py")
        cfg = get_default_config(testing_mode=False, dataset_type="cifar10", selected_classes=tuple(range(10)))
        cfg = update_config(cfg, {"training": {"batch_size": TRAIN_BATCH}})   # as train_one.py builds it
        cfg["data_dir"] = str(data)
        self.attack = create_attack_config(cfg)                               # their training attack
        _, test_loader = create_dataloaders_from_config(cfg)
        ds = test_loader.dataset
        idx = torch.randperm(len(ds.data), generator=torch.Generator().manual_seed(IMAGE_SEED))[:10000]
        import hashlib
        self.fingerprint = hashlib.sha256(idx.numpy().tobytes()).hexdigest()[:16]
        self.images, self.labels = ds.data[idx], torch.as_tensor(ds.targets)[idx]
        self.device = torch.device("cuda")

    def load(self, path: str):
        from huggingface_hub import hf_hub_download
        from training import load_model

        from iuha.measures import count
        model, _ = load_model(hf_hub_download(HF_REPO, path, repo_type="model", token=self.hub.token),
                              device=self.device)
        return count.load_for_measurement(model)

    def accuracy(self, model, images) -> float:
        import torch
        correct = 0
        with torch.no_grad():
            for i in range(0, len(images), 500):
                correct += int((model(images[i:i + 500].to(self.device)).argmax(1).cpu()
                                == self.labels[i:i + 500]).sum())
        return 100.0 * correct / len(images)

    def adversarial(self, model, eps: float):
        """The model's own training attack (PGD, their settings) at its own epsilon, from one fixed seed."""
        import torch
        from attacks import generate_adversarial_examples
        torch.manual_seed(ATTACK_SEED)
        torch.cuda.manual_seed_all(ATTACK_SEED)
        out = []
        for i in range(0, len(self.images), 500):
            x = self.images[i:i + 500].to(self.device)
            y = self.labels[i:i + 500].to(self.device)
            out.append(generate_adversarial_examples(model, x, y, eps, self.attack).detach().cpu())
        return torch.cat(out)

    def attack_record(self, eps: float) -> dict:
        a = self.attack
        return {"type": a.attack_type, "epsilon": eps, "steps": a.pgd_steps, "alpha": a.pgd_alpha,
                "random_start": a.pgd_random_start, "seed": ATTACK_SEED, "model_mode": "eval"}


def stage_acts(setb: SetB, model, eps: float, stage: str, adv_images):
    from iuha.measures import count
    clean = count.extract_activations(model, setb.images, stage)
    adv = clean if eps == 0 else count.extract_activations(model, adv_images, stage)
    return clean, adv


def platform() -> dict:
    """The GPU, torch version and TF32 flags as they are set, recorded in every result file."""
    import torch
    return {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32}


def norms_pass(a, hub: Hub, setb: SetB, group: str) -> list[dict]:
    """Per-model mean activation norms at every stage (clean and adversarial) for a reference group."""
    records = []
    for eps, run, path in GROUPS[group]:
        p = f"week4_c1/norms/{group}/eps_{eps}/run_{run}.json"
        if p in hub.files:
            records.append(hub.read_json(p)["norms"])
            continue
        print(f"norms: {group} eps {eps} run {run}", flush=True)
        model = setb.load(path)
        adv_images = None if eps == 0 else setb.adversarial(model, eps)
        rec = {}
        from iuha.measures import count
        for stage in STAGES:
            clean, adv = stage_acts(setb, model, eps, stage, adv_images)
            rec[stage] = {"clean": count.mean_activation_norm(clean), "adversarial": count.mean_activation_norm(adv)}
            del clean, adv
        hub.write_json({"group": group, "epsilon": eps, "run": run, "model": path, "norms": rec,
                        "images_fingerprint": setb.fingerprint, **platform()}, p)
        records.append(rec)
        del model
    return records


def measure(a, hub: Hub, setb: SetB, refs: dict, seeds) -> None:
    import torch

    from iuha.measures import comparison, count
    s1, s2, s3, s4 = seeds
    t0 = time.perf_counter()
    for group in a.groups:
        for eps, run, path in selected(group, a.epsilons):
            todo = [(st, what, cond) for st in a.stages for what in ("stats", "count", "comparison")
                    for cond in (("all",) if what == "stats" else a.conditions)
                    if f"{result_dir(a.reference, group, eps, run, st)}/{what}_{cond}.json" not in hub.files]
            if not todo:
                print(f"{group} eps {eps} run {run}: all done", flush=True)
                continue
            print(f"\n=== {group} eps {eps} run {run} ({path}) ===", flush=True)
            model = setb.load(path)
            adv_images = None if eps == 0 else setb.adversarial(model, eps)
            base = {"group": group, "epsilon": eps, "run": run, "training_seed": 42 + run, "model": path,
                    "reference_group": a.reference, "images_fingerprint": setb.fingerprint,
                    "adversarial_inputs": None if eps == 0 else setb.attack_record(eps),
                    "authors_commit": AUTHORS_COMMIT, **platform(),
                    "count_version": count.VERSION, "comparison_version": comparison.VERSION}
            acc = {"clean": setb.accuracy(model, setb.images),
                   "adversarial": None if eps == 0 else setb.accuracy(model, adv_images)}
            for stage in a.stages:
                need = [t for t in todo if t[0] == stage]
                if not need:
                    continue
                d = result_dir(a.reference, group, eps, run, stage)
                clean, adv = stage_acts(setb, model, eps, stage, adv_images)
                ref = refs[stage]
                for _, what, cond in need:
                    info = {**base, "stage": stage}
                    if what == "stats":
                        out = {**info, "accuracy": acc, "clean": activation_stats(clean),
                               "adversarial": None if eps == 0 else activation_stats(adv)}
                    elif what == "count":
                        r_clean = ref["clean"] if cond == "rescale" else None
                        r_adv = ref["adversarial"] if cond == "rescale" else None
                        adv_in, adv_seeds = (clean, (s3, s4)) if eps == 0 else (adv, (s1, s2))
                        fits = []
                        for label, x, rs, rn in (("clean", clean, (s1, s2), r_clean),
                                                 ("adversarial", adv_in, adv_seeds, r_adv)):
                            for s in rs:
                                print(f"{stage} | {cond} | {label} | seed {s}", flush=True)
                                f = count.measure_count(x, s, cond, rn)
                                f["input"] = label
                                fits.append(f)
                        cm = statistics.mean(f["count"] for f in fits if f["input"] == "clean")
                        am = statistics.mean(f["count"] for f in fits if f["input"] == "adversarial")
                        out = {**info, "condition": cond, "count": (cm + am) / 2, "clean_mean": cm,
                               "adversarial_mean": am, "fit_counts": [f["count"] for f in fits],
                               "seeds": list(seeds), "adversarial_equals_clean": eps == 0,
                               "reference_norms": {"clean": r_clean, "adversarial": r_adv}, "fits": fits}
                    else:
                        r = comparison.model_comparison(
                            clean, cond, adversarial=None if eps == 0 else adv, epsilon=eps,
                            reference_norm=ref["clean"] if cond == "rescale" else None,
                            adversarial_reference_norm=ref["adversarial"] if cond == "rescale" else None)
                        out = {**info, "condition": cond, **r}
                    hub.write_json(out, f"{d}/{what}_{cond}.json")
                    if what != "stats":
                        print(f"  {what} {cond}: {out.get('count', out.get('statistic')):.3f} "
                              f"| {(time.perf_counter() - t0) / 60:.0f} min", flush=True)
                del clean, adv
                torch.cuda.empty_cache()
            del model


def report_name(stages) -> tuple[str, str]:
    """The table's file prefix and task: c1 for layer4.1 alone, c5 for C5's four stages, c1_c5 for any other mix."""
    chosen = set(stages)
    if chosen == {STAGES[0]}:
        return "c1", "C1"
    if chosen == set(STAGES[1:]):
        return "c5", "C5"
    return "c1_c5", "C1/C5"


def report(a, hub: Hub) -> None:
    prefix, task = report_name(a.stages)
    rows = []
    for group, models in GROUPS.items():
        for eps, run, _ in models:
            for stage in (s for s in STAGES if s in a.stages):
                d = result_dir(a.reference, group, eps, run, stage)
                for cond in CONDITIONS:
                    cp, kp = f"{d}/count_{cond}.json", f"{d}/comparison_{cond}.json"
                    if cp not in hub.files and kp not in hub.files:
                        continue
                    c = hub.read_json(cp) if cp in hub.files else {}
                    k = hub.read_json(kp) if kp in hub.files else {}
                    rows.append({
                        "reference": a.reference, "group": group, "epsilon": eps, "run": run,
                        "training_seed": 42 + run, "stage": stage, "condition": cond,
                        "count": c.get("count"), "count_clean": c.get("clean_mean"),
                        "count_adversarial": c.get("adversarial_mean"),
                        "fit_counts": " / ".join(f"{x:.4f}" for x in c.get("fit_counts", [])),
                        "comparison": k.get("statistic"),
                        "comparison_clean": (k.get("clean") or {}).get("statistic"),
                        "comparison_adversarial": (k.get("adversarial") or {}).get("statistic"),
                    })
    if not rows:
        sys.exit(f"no results yet for reference {a.reference} at stages {a.stages}")
    out = a.out / f"{prefix}_values_{a.reference}_ref.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def fmt(v):
        return "" if v is None else f"{v:.2f}"
    lines = [f"# Week 4 {task}: count and comparison statistic (global rescale to the {a.reference} models)", ""]
    for stage in STAGES:
        sr = [r for r in rows if r["stage"] == stage]
        if not sr:
            continue
        lines += [f"## {stage}", "", "| group | epsilon | run | condition | count | comparison |",
                  "| --- | --- | --- | --- | --- | --- |"]
        lines += [f"| {r['group']} | {r['epsilon']:g} | {r['run']} | {r['condition']} | {fmt(r['count'])} | "
                  f"{fmt(r['comparison'])} |" for r in sr]
        lines.append("")
    (a.out / f"{prefix}_values_{a.reference}_ref.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"wrote {out.name} and its .md in {a.out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", nargs="+", choices=list(GROUPS), default=["t4"])
    ap.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    ap.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS),
                    help="which conditions to measure now (a later run fills in the rest)")
    ap.add_argument("--epsilons", nargs="+", type=float, default=None,
                    help="only the models at these epsilons, e.g. 0 0.03 (default: every model in the groups)")
    ap.add_argument("--reference", choices=("t4", "ncsa"), default="t4",
                    help="whose epsilon = 0 mean norms the global rescale uses: t4 (registered) or ncsa (A7)")
    ap.add_argument("--report", action="store_true",
                    help="collect the finished results at --stages into a table (no GPU)")
    ap.add_argument("--work", type=Path, default=Path.home() / "c1_work")
    ap.add_argument("--out", type=Path, default=HERE)
    a = ap.parse_args()

    sys.path.insert(0, str(ROOT / "src"))
    seeds = tuple(tomllib.loads((ROOT / "config.toml").read_text(encoding="utf-8"))["seeds"]["autoencoder"])
    if len(seeds) != 4:
        sys.exit(f"config.toml [seeds] autoencoder must hold s1-s4, got {seeds}")
    a.work.mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True, exist_ok=True)
    hub = Hub(hf_token(), a.work)
    if a.report:
        report(a, hub)
        return

    import torch
    if not torch.cuda.is_available():
        sys.exit("no GPU: the fits need one (on Kaggle: Accelerator GPU T4)")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    needed = {path for g in a.groups for _, _, path in selected(g, a.epsilons)}
    needed |= {path for _, _, path in GROUPS[a.reference]}         # the reference norms need all three
    missing = sorted(p for p in needed if p not in hub.files)
    if missing:
        sys.exit("missing models: " + ", ".join(missing))
    print(f"GPU: {torch.cuda.get_device_name(0)}; torch {torch.__version__}; TF32 matmul "
          f"{torch.backends.cuda.matmul.allow_tf32}, cudnn {torch.backends.cudnn.allow_tf32}", flush=True)
    print(f"seeds (config.toml [seeds] autoencoder): {seeds}; groups {a.groups}; epsilons "
          f"{a.epsilons or 'all'}; conditions {a.conditions}; reference {a.reference}; stages {a.stages}", flush=True)
    setb = SetB(hub, a.work)
    refs = reference_norms(norms_pass(a, hub, setb, a.reference))
    hub.write_json({"reference_group": a.reference, "reference_norms": refs, **platform(),
                    "models": [p for _, _, p in GROUPS[a.reference]]}, f"week4_c1/{a.reference}_ref/reference.json")
    print("reference norms:", json.dumps(refs), flush=True)
    measure(a, hub, setb, refs, seeds)
    print("\ndone; run with --report to collect the values", flush=True)


if __name__ == "__main__":
    main()