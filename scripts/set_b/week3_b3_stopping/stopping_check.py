"""Week 3 B3: the TopK stopping check, run before any scientific TopK fit (Monica's review of PR #22).

One model's activations at one stage, per-channel standardized, k = 16, the two TopK seeds (config.toml
[seeds].autoencoder's s1 and s2), every one of the 50 epochs run and every row scored after each. For each seed it
records the epoch where the registered 1 percent rule would stop, and the error there and at epoch 50. The model's
error is the mean over the two seeds, so the gap is the mean of the two seeds' (error at the rule's epoch minus error
at epoch 50), and it is compared with the spread between the two seeds' errors at epoch 50. If the gap is larger, the
dated section proposes a rule (for example, all 50 epochs); otherwise the 1 percent rule stands.

    uv run python scripts/set_b/week3_b3_stopping/stopping_check.py --acts PATH --label "set (b), eps 0, run 0, layer4.1"

--acts is a .pt file holding one tensor, [images, channels, H, W] or [images, channels, positions]; --key picks it out
of a dict. The result goes to stopping_check.json beside this script (--out to change), with the file's sha256, the
commit, and each fit's time. Ashlesha runs the same script on one set (a) model as the first step of week 3's C6.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import torch

from iuha.config import ROOT, load
from iuha.measures import count, topk

OUT = Path(__file__).parent / "stopping_check.json"
CONDITION = "standardize"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--acts", type=Path, required=True, help="a .pt tensor [images, channels, H, W or positions]")
    parser.add_argument("--key", help="the tensor's key, if the file holds a dict")
    parser.add_argument("--label", required=True, help="which model and stage, e.g. 'set (b), eps 0, run 0, layer4.1'")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args(argv)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def commit() -> dict:
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def load_acts(path: Path, key: str | None) -> torch.Tensor:
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(loaded, dict):
        if key is None:
            raise ValueError(f"{path} holds a dict ({sorted(loaded)}); name the tensor with --key")
        loaded = loaded[key]
    if not isinstance(loaded, torch.Tensor):
        raise TypeError(f"{path} must hold a tensor, got {type(loaded).__name__}")
    return count.from_conv(loaded)


def seed_summary(fit: dict) -> dict:
    """One seed: the rule's epoch (the last epoch if the rule never fires), its error there and at the last epoch."""
    errors = [s["error"] for s in fit["epoch_scores"]]
    rule = fit["rule_epoch"] or len(errors)
    return {"seed": fit["seed"], "rule_epoch": fit["rule_epoch"], "epochs_run": len(errors),
            "error_at_rule": errors[rule - 1], "error_at_last": errors[-1],
            "gap": errors[rule - 1] - errors[-1], "dead_at_last": fit["epoch_scores"][-1]["dead_latents"]}


def summarize(fits: list[dict]) -> dict:
    """The comparison Monica's review sets: the mean gap over the seeds against the seeds' spread at the last epoch."""
    if len(fits) != 2:
        raise ValueError(f"the check uses two seeds, got {len(fits)}")
    seeds = [seed_summary(f) for f in fits]
    gap = sum(s["gap"] for s in seeds) / 2
    spread = abs(seeds[0]["error_at_last"] - seeds[1]["error_at_last"])
    keep = abs(gap) <= spread
    return {"seeds": seeds, "mean_gap": gap, "seed_spread_at_last": spread,
            "seed_spread_at_rule": abs(seeds[0]["error_at_rule"] - seeds[1]["error_at_rule"]),
            "rule_stands": keep,
            "verdict": ("the 1 percent rule stands: its gap is within the spread between the seeds" if keep else
                        "the gap exceeds the spread between the seeds: the dated section proposes a rule")}


def main(argv=None):
    args = parse_args(argv)
    acts = load_acts(args.acts, args.key)
    seeds = load()["seeds"]["autoencoder"][:2]
    cfg = topk.TopKConfig(stop_early=False)
    device = torch.device(args.device)
    x, info = count.apply_condition(acts, CONDITION)
    rows = count.to_rows(x)
    del x
    fits = []
    for seed in seeds:
        _, fit = topk.fit_topk(rows, topk.PRIMARY_K, seed, cfg, device, track_error=True)
        fits.append(fit)
    result = {
        "task": "Week 3 B3: the TopK stopping check, before any scientific TopK fit",
        "label": args.label,
        "inputs": {"acts": str(args.acts), "sha256": file_sha256(args.acts), "key": args.key,
                   "shape": list(acts.shape), "rows": rows.shape[0]},
        "code": {**commit(), "topk": topk.VERSION, "torch": torch.__version__, "device": str(device)},
        "condition": info, "k": topk.PRIMARY_K, "config": asdict(cfg),
        "summary": summarize(fits), "fits": fits,
    }
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"{args.label}: {result['summary']['verdict']} (mean gap {result['summary']['mean_gap']:.4g}, "
          f"spread {result['summary']['seed_spread_at_last']:.4g}); wrote {args.out}")
    return result


if __name__ == "__main__":
    sys.exit(main() and 0)
