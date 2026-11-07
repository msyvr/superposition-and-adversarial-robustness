"""Run the exploratory mean-removed count using C1's data and fit settings."""

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import torch

from iuha import decision
from iuha.config import load
from iuha.measures import count

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/set_b/week4_c1"))
import c1_measure as c1

SECTION = "2026-11-06: exploratory mean-removed count"
REVISION = "14837c5fc33644724a9408695747ed7760d11340"
LAYER = "layer4.1"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, encoding="utf-8").strip()


def center(acts):
    mean, std = count.channel_stats(acts)
    mean_energy = mean.square().sum()
    total_energy = mean_energy + std.square().sum()
    if not torch.isfinite(total_energy) or total_energy <= 0:
        raise ValueError("Activation energy must be finite and positive")
    centered = torch.empty_like(acts)
    for start in range(0, len(acts), 500):
        batch = slice(start, start + 500)
        centered[batch] = acts[batch] - mean.reshape(1, -1, 1)
    return centered, float(mean_energy / total_energy), mean


def read_hub(path, token):
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(c1.HF_REPO, path, token=token, revision=REVISION))


def write_record(path, record):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def run_model(setb, token, group, epsilon, run, model_path, seeds):
    from training import load_model

    prefix = c1.result_dir("t4", group, epsilon, run, LAYER)
    stats = json.loads(read_hub(f"{prefix}/stats_all.json", token).read_text(encoding="utf-8"))
    raw = json.loads(read_hub(f"{prefix}/count_raw.json", token).read_text(encoding="utf-8"))
    if stats["model"] != model_path or raw["model"] != model_path:
        raise ValueError("C1 model path mismatch")
    if stats["images_fingerprint"] != setb.fingerprint or raw["images_fingerprint"] != setb.fingerprint:
        raise ValueError("C1 image fingerprint mismatch")
    attack = setb.attack_record(epsilon) if epsilon else None
    if stats["adversarial_inputs"] != attack or raw["seeds"] != list(seeds):
        raise ValueError("C1 attack or seed convention mismatch")
    model_file = read_hub(model_path, token)
    with model_file.open("rb") as handle:
        model_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    model, _ = load_model(str(model_file), device=setb.device)
    model = count.load_for_measurement(model)
    adv_images = setb.adversarial(model, epsilon) if epsilon else None
    clean, adv = c1.stage_acts(setb, model, epsilon, LAYER, adv_images)

    if clean.shape != (10000, 512, 16) or adv.shape != clean.shape:
        raise ValueError("Unexpected layer4.1 tensor shape")
    clean, clean_share, clean_mean = center(clean)
    if epsilon:
        adv, adv_share, adv_mean = center(adv)
    else:
        adv, adv_share, adv_mean = clean, clean_share, clean_mean
    fit = count.model_count(clean, seeds, adversarial=adv, epsilon=epsilon, device=setb.device)
    return {
        "group": group, "epsilon": epsilon, "run": run, "model": model_path,
        "model_sha256": model_hash, "images_fingerprint": setb.fingerprint, "attack": attack,
        "mean_energy_share": {"clean": clean_share, "adversarial": adv_share, "mean": (clean_share + adv_share) / 2},
        "c1_channel_mean_max_abs_difference": {
            label: float((values - torch.tensor((stats[label] or stats["clean"])["per_channel_mean"], dtype=values.dtype)).abs().max())
            for label, values in (("clean", clean_mean), ("adversarial", adv_mean))
        },
        "c1_raw_count": {key: raw[key] for key in ("count", "clean_mean", "adversarial_mean")},
        "mean_removed_count": fit,
    }


def summarize(records):
    epsilon = [r["epsilon"] for r in records]
    raw = decision.normalize([r["c1_raw_count"]["count"] for r in records], epsilon)
    centered = decision.normalize([r["mean_removed_count"]["count"] for r in records], epsilon)
    delta = [c - r for c, r in zip(centered, raw, strict=True)]
    share = [r["mean_energy_share"]["mean"] for r in records]
    return {
        label: asdict(decision.slope_interval(epsilon, values))
        for label, values in (
            ("raw_normalized", raw), ("centered_normalized", centered),
            ("paired_centered_minus_raw", delta), ("mean_energy_share", share),
        )
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--token-file", type=Path)
    args = parser.parse_args()
    commit = git("rev-parse", "HEAD")
    if SECTION not in git("show", f"{commit}:docs/prereg.md"):
        raise ValueError("Commit the exploratory protocol before computing readouts")
    if git("status", "--porcelain", "--", "config.toml", "docs/prereg.md", "src/iuha/measures",
           "scripts/set_b/week4_c1/c1_measure.py", str(Path(__file__).resolve())):
        raise ValueError("Analysis code or protocol has uncommitted changes")

    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    signature = {"commit": commit, "hf_revision": REVISION, **c1.platform()}
    token = args.token_file.read_text(encoding="utf-8-sig").strip() if args.token_file else c1.hf_token()
    setb = c1.SetB(c1.Hub(token, work), work)
    seeds = load()["seeds"]["autoencoder"]
    records = []
    for group in ("t4", "adversarial"):
        for epsilon, run, model in c1.GROUPS[group]:
            path = work / f"{group}_{epsilon}_run_{run}.json"
            if path.exists():
                record = json.loads(path.read_text(encoding="utf-8"))
                if record["execution"] != signature:
                    raise ValueError(f"Cannot combine differing execution provenance: {path}")
            else:
                record = run_model(setb, token, group, epsilon, run, model, seeds)
                record["execution"] = signature
                write_record(path, record)
            records.append(record)
            print(f"{group} ε={epsilon} run={run}: {record['mean_removed_count']['count']:.6f}", flush=True)
    write_record(work / "mean_removed_counts.json", records)
    write_record(work / "mean_removed_slopes.json", summarize(records))


if __name__ == "__main__":
    main()
