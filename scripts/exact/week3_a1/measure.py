"""Run the fixed constructed-case grid with the shared count and TopK measures."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from iuha.config import ROOT, load
from iuha.measures import count, topk


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    if plan["settings"] != load()["exact"]["week3_a1"] or len(plan["jobs"]) != 80:
        raise ValueError("Expected the registered 80-fit plan")
    if not (ROOT / "scripts/set_b/week3_b3_stopping/stopping_check.json").is_file():
        raise ValueError("TopK stopping-check evidence missing")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for job in plan["jobs"]:
        case, measure, seed = job["case"], job["measure"], job["sae_seed"]
        target = args.out / f"{case}_{measure}_{seed}.json"
        input_path = args.plan.parent / job["input_file"]
        signature = {"source_commit": commit, "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
                     "device": str(device), "torch": torch.__version__, "condition": "raw", "tf32": False}
        if target.exists():
            row = json.loads(target.read_text(encoding="utf-8"))
            if row["provenance"] != signature:
                raise ValueError(f"Existing fit differs in provenance: {target}")
        else:
            with np.load(input_path, allow_pickle=False) as saved:
                acts = torch.from_numpy(saved["hidden_activations"].astype(np.float32))
            if measure == "effective_count":
                fit = count.measure_count(acts, seed, "raw", dictionary_size=job["dictionary_atoms"],
                                          device=device, log=lambda _: None)
                value = fit["count"]
            elif measure == "normalized_topk_error":
                fit = topk.measure_topk(acts, seed, k=job["k"], condition="raw", device=device,
                                        cfg=topk.TopKConfig(max_epochs=50, stop_early=False), log=lambda _: None)
                if fit["fit"]["n_latents"] != job["dictionary_atoms"] or fit["fit"]["epochs_run"] != 50:
                    raise ValueError("TopK fit differed from the fixed budget or dictionary")
                value = fit["error"]
            else:
                raise ValueError(f"Unknown measure {measure}")
            row = {"case": case, "measure": measure, "sae_seed": seed, "value": value,
                   "fit": fit, "provenance": signature}
            tmp = target.with_suffix(".tmp")
            tmp.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
            tmp.replace(target)
        rows.append(row)
        print(f"{len(rows)}/80 {case} {measure} seed {seed}: {row['value']:.6g}", flush=True)
    (args.out / "measurements.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
