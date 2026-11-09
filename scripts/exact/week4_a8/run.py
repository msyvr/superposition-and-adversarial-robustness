"""Run the four A8 fits with C1's extraction and shared count implementation."""

import argparse
import hashlib
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

from iuha.config import load
from iuha.measures import count

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts/set_b/week4_c1"))
import c1_measure as c1

SECTION = "November 6, 2026: A8 paper-form penalty check"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, encoding="utf-8").strip()


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def extract(args, cfg, token):
    from training import load_model

    for epsilon, group in ((0.0, "t4"), (0.03, "adversarial")):
        prefix = c1.result_dir("t4", group, epsilon, cfg["run"], cfg["layer"])
        source = Path(hf_hub_download(c1.HF_REPO, f"{prefix}/stats_all.json", token=token,
                                     revision=cfg["hf_revision"]))
        info = json.loads(source.read_text(encoding="utf-8"))
        model_file = Path(hf_hub_download(c1.HF_REPO, info["model"], token=token,
                                         revision=cfg["hf_revision"]))
        model, _ = load_model(str(model_file), device=args.setb.device)
        acts = count.extract_activations(count.load_for_measurement(model), args.setb.images, cfg["layer"])
        stats = c1.activation_stats(acts)
        if args.setb.fingerprint != info["images_fingerprint"]:
            raise ValueError("C1 image fingerprint mismatch")
        if tuple(acts.shape) != (10000, 512, 16):
            raise ValueError(f"Unexpected C1 activation shape {tuple(acts.shape)}")
        # Integrity check for reproducing the tensor across GPUs, not a scientific criterion.
        for key in ("mean_norm", "mean"):
            if not math.isclose(stats[key], info["clean"][key], rel_tol=1e-5, abs_tol=1e-6):
                raise ValueError(f"C1 clean activation {key} mismatch at ε={epsilon}")
        target = args.work / f"eps_{epsilon}.pt"
        torch.save(acts, target)
        record = {"epsilon": epsilon, "model": info["model"], "model_sha256": digest(model_file),
                  "activation_sha256": digest(target), "shape": list(acts.shape),
                  "images_fingerprint": args.setb.fingerprint, "C1_stats_sha256": digest(source),
                  "mean_norm": stats["mean_norm"], "C1_mean_norm": info["clean"]["mean_norm"],
                  "torch": torch.__version__, "gpu": torch.cuda.get_device_name(), "tf32": False}
        (args.work / f"eps_{epsilon}.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(record, flush=True)


def fit(args, cfg):
    protocol = git("rev-parse", args.protocol_commit)
    if SECTION not in git("show", f"{protocol}:docs/prereg.md"):
        raise ValueError("The pinned commit lacks A8's dated protocol")
    for path in ("config.toml", "src/iuha/measures/count.py", "scripts/exact/week4_a8/run.py",
                 "scripts/exact/week4_a8/input_manifest.json"):
        if (ROOT / path).read_text(encoding="utf-8").strip() != git("show", f"{protocol}:{path}"):
            raise ValueError(f"Working copy differs from protocol commit: {path}")
    if (args.work / "a8_outcome.json").exists():
        raise ValueError("A8 is already complete in this work directory")
    manifest = json.loads((HERE / "input_manifest.json").read_text(encoding="utf-8"))
    records = []
    for epsilon in cfg["epsilons"]:
        target = args.work / f"eps_{epsilon}.pt"
        source = json.loads((args.work / f"eps_{epsilon}.json").read_text(encoding="utf-8"))
        if source != manifest[str(epsilon)]:
            raise ValueError(f"Input provenance differs from the pinned manifest at ε={epsilon}")
        if digest(target) != source["activation_sha256"]:
            raise ValueError(f"Activation bytes changed at ε={epsilon}")
        acts = torch.load(target, map_location="cpu", weights_only=True)
        for seed in load()["seeds"]["autoencoder"][:2]:
            path = args.work / f"fit_{epsilon}_{seed}.json"
            if path.exists():
                record = json.loads(path.read_text(encoding="utf-8"))
                if record["protocol_commit"] != protocol or record["source"] != source:
                    raise ValueError(f"Existing fit has different provenance: {path}")
            else:
                result = count.measure_count(acts, seed, "raw", cfg=count.AEConfig(l1_lambda=cfg["lambda"]))
                record = {"epsilon": epsilon, "seed": seed, "protocol_commit": protocol, "source": source,
                          "fit": result, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
                          "tf32": False}
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
                tmp.replace(path)
            records.append(record)
            print(f"ε={epsilon}, seed={seed}, count={record['fit']['count']:.6f}", flush=True)
    means = {str(e): statistics.mean(r["fit"]["count"] for r in records if r["epsilon"] == e)
             for e in cfg["epsilons"]}
    ratio = means["0.03"] / means["0.0"]
    report = {"lambda": cfg["lambda"], "means": means, "ratio": ratio, "C6_ratio_lambda_0.1": cfg["c6_ratio"],
              "figure_8b_ratio": cfg["figure_ratio"], "fits": records,
              "interpretation": "Single model pair with two SAE seeds each. No decision threshold was registered."}
    (args.work / "a8_outcome.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("extract", "fit"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--token-file", type=Path)
    parser.add_argument("--protocol-commit")
    args = parser.parse_args()
    # The authors' main module changes the process working directory on import.
    args.work = args.work.resolve()
    args.work.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg = load()["exact"]["week4_a8"]
    if args.phase == "extract":
        token = args.token_file.read_text(encoding="utf-8-sig").strip()
        args.setb = c1.SetB(c1.Hub(token, args.work), args.work)
        extract(args, cfg, token)
    else:
        if not args.protocol_commit:
            parser.error("fit requires --protocol-commit")
        fit(args, cfg)


if __name__ == "__main__":
    main()
