"""A8 sensitivity of the three-run C4 count to the paper-form penalty."""

import argparse
import hashlib
import json
import statistics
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

SECTION = "2026-11-07: A8 three-run penalty sensitivity"
HF_REVISION = "14837c5fc33644724a9408695747ed7760d11340"
LAYER = "layer4.1"
PENALTY = 0.4
RESCALE = ROOT / "scripts/set_b/week4_c1/c1_rescale_t4_ref.json"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, encoding="utf-8").strip()


def pinned_file(path, token):
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(c1.HF_REPO, path, token=token, revision=HF_REVISION))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_record(path, record):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def fit_model(setb, token, group, epsilon, run, model_path, seeds, reference):
    from training import load_model

    prefix = c1.result_dir("t4", group, epsilon, run, LAYER)
    stats_path = pinned_file(f"{prefix}/stats_all.json", token)
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    attack = setb.attack_record(epsilon) if epsilon else None
    if (stats["model"], stats["images_fingerprint"], stats["adversarial_inputs"]) != (
        model_path, setb.fingerprint, attack,
    ):
        raise ValueError("C1 model, input order or attack differs")
    model_file = pinned_file(model_path, token)
    model, _ = load_model(str(model_file), device=setb.device)
    model = count.load_for_measurement(model)
    adv_images = setb.adversarial(model, epsilon) if epsilon else None
    clean, adv = c1.stage_acts(setb, model, epsilon, LAYER, adv_images)
    if clean.shape != (10000, 512, 16) or adv.shape != clean.shape:
        raise ValueError("Unexpected activation shape")

    inputs = (("clean", clean, seeds[:2]), ("adversarial", adv, seeds[:2] if epsilon else seeds[2:]))
    cfg = count.AEConfig(l1_lambda=PENALTY)
    outcomes = {}
    for condition in ("raw", "rescale"):
        fits = []
        for label, acts, input_seeds in inputs:
            ref = reference[label] if condition == "rescale" else None
            for seed in input_seeds:
                print(f"{epsilon} run {run} | {condition} | {label} | {seed}", flush=True)
                fit = count.measure_count(acts, seed, condition, ref, cfg=cfg, device=setb.device)
                fits.append({"input": label, **fit})
        means = {label: statistics.mean(f["count"] for f in fits if f["input"] == label)
                 for label, _, _ in inputs}
        outcomes[condition] = {"count": statistics.mean(means.values()), "input_means": means, "fits": fits}
    return {
        "group": group, "epsilon": epsilon, "run": run, "model": model_path,
        "model_sha256": digest(model_file), "c1_stats_sha256": digest(stats_path),
        "image_fingerprint": setb.fingerprint, "attack": attack,
        "c1_clean_mean_norm": stats["clean"]["mean_norm"],
        "c1_adversarial_mean_norm": (stats["adversarial"] or stats["clean"])["mean_norm"],
        "regenerated_mean_norm": {label: count.mean_activation_norm(acts) for label, acts, _ in inputs},
        "outcomes": outcomes,
    }


def summarize(records):
    epsilons = [r["epsilon"] for r in records]
    raw = [r["outcomes"]["raw"]["count"] for r in records]
    rescale = [r["outcomes"]["rescale"]["count"] for r in records]
    norms = [r["c1_clean_mean_norm"] for r in records]
    raw_norm = decision.normalize(raw, epsilons)
    rescale_norm = decision.normalize(rescale, epsilons)
    sign = decision.PUBLISHED_SIGN["count"]
    try:
        outcome = asdict(decision.activation_outcome(raw, rescale, epsilons, sign, norms))
    except decision.UncoveredOutcome as error:
        delta = [a - b for a, b in zip(raw_norm, rescale_norm, strict=True)]
        outcome = {
            "r_p": asdict(decision.slope_interval(epsilons, raw_norm)),
            "r_g": asdict(decision.slope_interval(epsilons, rescale_norm)),
            "delta": asdict(decision.slope_interval(epsilons, delta)),
            "norm_ratio": decision.norm_ratio(norms, epsilons),
            "outcome": "uncovered", "uncovered_reason": str(error), "share": None, "models": len(epsilons),
        }
    return {
        "penalty": PENALTY, "reference_group": "t4", "layer": LAYER,
        "published_sign": sign, "raw_normalized": raw_norm, "rescaled_normalized": rescale_norm,
        **outcome,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--token-file", type=Path)
    args = parser.parse_args()
    commit = git("rev-parse", "HEAD")
    if SECTION not in git("show", f"{commit}:docs/prereg.md"):
        raise ValueError("Commit the dated sensitivity protocol before fitting")
    if git("status", "--porcelain", "--", "config.toml", "docs/prereg.md", "src/iuha",
           "scripts/set_b/week4_c1", str(Path(__file__).resolve())):
        raise ValueError("Analysis inputs or protocol have uncommitted changes")
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    token = args.token_file.read_text(encoding="utf-8-sig").strip() if args.token_file else c1.hf_token()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    seeds = load()["seeds"]["autoencoder"]
    if len(seeds) != 4:
        raise ValueError("Expected C1's four seed slots")
    reference = json.loads(RESCALE.read_text(encoding="utf-8"))["reference_norms"][LAYER]
    execution = {"commit": commit, "hf_revision": HF_REVISION, "rescale_reference": reference, **c1.platform()}
    setb = c1.SetB(c1.Hub(token, work), work)
    records = []
    for group in ("t4", "adversarial"):
        for epsilon, run, path in c1.GROUPS[group]:
            target = work / f"{group}_{epsilon}_run_{run}.json"
            if target.exists():
                record = json.loads(target.read_text(encoding="utf-8"))
                if record["execution"] != execution:
                    raise ValueError(f"Existing model has different provenance: {target}")
            else:
                record = fit_model(setb, token, group, epsilon, run, path, seeds, reference)
                record["execution"] = execution
                write_record(target, record)
            records.append(record)
    write_record(work / "a8_full_models.json", records)
    write_record(work / "a8_full_c4.json", summarize(records))


if __name__ == "__main__":
    main()
