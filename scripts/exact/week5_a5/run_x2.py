"""Extend the exploratory mean-removed count to the eight added X2 models."""

import argparse
import json
from pathlib import Path

import run as a5
import torch
from huggingface_hub import HfApi

REVISION = "e8b7fc61336baee2c881379dec6160b6feea40bb"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--token-file", type=Path)
    args = parser.parse_args()
    commit = a5.git("rev-parse", "HEAD")
    if a5.SECTION not in a5.git("show", f"{commit}:docs/prereg.md"):
        raise ValueError("Commit the exploratory protocol before computing readouts")
    if a5.git("status", "--porcelain", "--", "config.toml", "docs/prereg.md", "src/iuha/measures",
              "scripts/set_b/week4_c1/c1_measure.py", str(Path(__file__).parent)):
        raise ValueError("Analysis code or protocol has uncommitted changes")

    a5.REVISION = REVISION
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise ValueError("A CUDA device is required")
    token = args.token_file.read_text(encoding="utf-8-sig").strip() if args.token_file else a5.c1.hf_token()
    files = set(HfApi(token=token).list_repo_files(a5.c1.HF_REPO, revision=REVISION))
    added = []
    for epsilon in (0.0, 0.01, 0.02, 0.03):
        group = "adversarial" if epsilon else "t4"
        model_prefix = "set_b" if epsilon else "week2_c1"
        for run in (3, 4):
            model = f"{model_prefix}/cifar10_resnet18/batch128/eps_{epsilon}/run_{run}/model.pt"
            prefix = a5.c1.result_dir("t4", group, epsilon, run, a5.LAYER)
            if not {model, f"{prefix}/count_raw.json", f"{prefix}/stats_all.json"} <= files:
                raise ValueError(f"Missing model or C1 inputs at {REVISION}: {model}")
            added.append((group, epsilon, run, model))

    initial = Path(__file__).parent / "results_12" / "mean_removed_counts.json"
    records = json.loads(initial.read_text(encoding="utf-8"))
    platform = a5.c1.platform()
    if any(any(record["execution"][key] != value for key, value in platform.items()) for record in records):
        raise ValueError("Run on the platform that generated the original twelve fits")
    signature = {"commit": commit, "hf_revision": REVISION, **platform}
    args.work.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    setb = a5.c1.SetB(a5.c1.Hub(token, args.work), args.work)
    seeds = a5.load()["seeds"]["autoencoder"]
    for group, epsilon, run, model in added:
        path = args.out / f"{group}_{epsilon}_run_{run}.json"
        if path.exists():
            record = json.loads(path.read_text(encoding="utf-8"))
            if record["execution"] != signature or record["model"] != model:
                raise ValueError(f"Existing fit has different provenance: {path}")
        else:
            record = a5.run_model(setb, token, group, epsilon, run, model, seeds)
            record["execution"] = signature
            a5.write_record(path, record)
        records.append(record)
        print(f"{group} epsilon={epsilon} run={run}: {record['mean_removed_count']['count']:.6f}", flush=True)
    a5.write_record(args.out / "mean_removed_counts.json", records)
    a5.write_record(args.out / "mean_removed_slopes.json", a5.summarize(records))


if __name__ == "__main__":
    main()
