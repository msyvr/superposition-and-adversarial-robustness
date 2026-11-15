"""Week 5 B3: set (c)'s TopK fits' late decline by group, before the TopK outcome is posted.

Written by team iuha (Track B). Week 4 B2 found that set (b)'s TopK fits were not equally converged at epoch 50: the
relative decline of the training loss from epoch 41 to epoch 50 differed by ε by 17.0 (standardize) and 5.9
(rescale) times the spread between autoencoder seeds at k = 16. This is the same comparison on set (c), between the
robust-data and the non-robust-data models, with week 4's own functions (b2_topk_late_decline.py, imported).

Per condition and k: each group's mean decline over its six fits (three models, two seeds), the seed spread (per
model, |decline at seed 1001 - decline at seed 1002|, averaged over the six models), and the difference between the
two groups' means over that spread.

The files are the kernel's topk_<condition>.json on Hugging Face (set_c/week5_b3/measures/), read at a pinned
revision. Each is checked as week 4 checked C1's: topk.py v2, all 50 epochs, seeds 1001 and 1002, TF32 off, each k's
error the mean of its two seeds', and the k = 16 error equal to the committed value (set_c_values.csv).

  HF_TOKEN=... uv run --with huggingface_hub python scripts/set_c/week5_b3/set_c_late_decline.py

Writes set_c_late_decline.json and .md beside this script. No GPU.
"""

import csv
import hashlib
import json
import os
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "set_b" / "week4_b2"))
import b2_topk_late_decline as week4

REVISION = "72c569ae18bb9bb76e172fdc581b28543672c4fe"  # the repository's head on November 14, after the kernel's run
PREFIX = "set_c/week5_b3/measures"
GROUPS = ("robust", "non_robust")
RUNS = (0, 1, 2)
RISE = 1.05                 # a loss rise: an epoch's loss more than 5 percent above the previous epoch's
SET_B_RATIOS = {"standardize": 17.0, "rescale": 5.9}   # week 4 B2, k = 16: the size that triggered set (b)'s refit


def model_path(group: str, run: int, condition: str) -> str:
    return f"{PREFIX}/{group}/run_{run}/layer4.1/topk_{condition}.json"


def committed_values() -> dict:
    """The committed k = 16 errors, {(group, run, condition): value}."""
    with (HERE / "set_c_values.csv").open(newline="", encoding="utf-8") as f:
        return {(r["group"], int(r["run"]), r["condition"]): float(r["topk_k16"])
                for r in csv.DictReader(f) if r["topk_k16"]}


def rises(losses: list[float]) -> list[int]:
    """The epochs (from 1) in the window whose loss is more than 5 percent above the previous epoch's."""
    return [e for e in range(week4.FIRST, week4.LAST + 1) if losses[e - 1] > RISE * losses[e - 2]]


def read_fits(root: Path) -> tuple[list[dict], list[dict], list[str]]:
    """One row per fit with its late decline; the files read; any problems found (week 4's checks)."""
    committed, fits, files, problems = committed_values(), [], [], []
    for group in GROUPS:
        for run in RUNS:
            for condition in week4.CONDITIONS:
                path = model_path(group, run, condition)
                blob = (root / path).read_bytes()
                record = json.loads(blob)
                files.append({"path": path, "sha256": hashlib.sha256(blob).hexdigest()})
                problems += week4.file_problems(record, (group, run, condition),
                                                committed.get((group, run, condition)))
                fits += [{"group": group, "run": run, "condition": condition, "k": f["k"], "seed": f["seed"],
                          "error": f["error"], "late_decline": week4.late_decline(f["fit"]["epoch_losses"]),
                          "rule_epoch": f["fit"]["rule_epoch"], "rises": rises(f["fit"]["epoch_losses"]),
                          "dead_at_last": f["fit"]["epoch_dead_latents"][-1]} for f in record["fits"]]
    return fits, files, problems


def summarize(fits: list[dict], condition: str, k: int) -> dict:
    """By group: the mean late decline; the seed spread; the groups' difference over that spread."""
    mine = [f for f in fits if f["condition"] == condition and f["k"] == k]
    by_group = {}
    for group in GROUPS:
        values = [f["late_decline"] for f in mine if f["group"] == group]
        group_fits = [f for f in mine if f["group"] == group]
        by_group[group] = {"mean": statistics.mean(values), "min": min(values), "max": max(values),
                           "fits": len(values),
                           "dead_at_last_mean": statistics.mean(f["dead_at_last"] for f in group_fits),
                           "fits_with_a_rise": sum(bool(f["rises"]) for f in group_fits),
                           "error_min": min(f["error"] for f in group_fits),
                           "error_max": max(f["error"] for f in group_fits)}
    spreads = []
    for group in GROUPS:
        for run in RUNS:
            a, b = (f["late_decline"] for f in mine if f["group"] == group and f["run"] == run)
            spreads.append(abs(a - b))
    spread = statistics.mean(spreads)
    difference = by_group["robust"]["mean"] - by_group["non_robust"]["mean"]
    return {"condition": condition, "k": k, "by_group": by_group, "seed_spread": spread,
            "seed_spread_max": max(spreads), "robust_minus_non_robust": difference,
            "difference_over_seed_spread": abs(difference) / spread}


def markdown(result: dict) -> str:
    lines = ["# Week 5 B3: set (c)'s TopK fits' late decline by group (epochs 41 to 50)", "",
             ("Relative decline of each fit's training loss from epoch 41 to epoch 50: the mean over each group's six "
             "fits (range in brackets). Seed spread: per model, the absolute difference between the two seeds' "
             "declines, mean (max). The last column is set (b)'s ratio at k = 16 (week 4 B2), which triggered its "
             "150-epoch refit."), "",
             ("| Condition | k | robust_CIFAR | non_robust_CIFAR | Seed spread | Difference / seed spread | "
             "Set (b), k = 16 |"), "| --- " * 7 + "|"]
    for s in result["summaries"]:
        g = s["by_group"]
        cells = [f"{g[x]['mean']:.4f} [{g[x]['min']:.4f}, {g[x]['max']:.4f}]" for x in GROUPS]
        set_b = f"{SET_B_RATIOS[s['condition']]:.1f}" if s["k"] == week4.PRIMARY_K else ""
        lines.append(f"| {s['condition']} | {s['k']} | {cells[0]} | {cells[1]} | {s['seed_spread']:.4f} "
                     f"({s['seed_spread_max']:.4f}) | {s['difference_over_seed_spread']:.1f} | {set_b} |")
    lines += ["", ("Stability of the same fits: dead latents after epoch 50 (mean over the group's six fits), the "
              f"fits whose loss rose by more than {RISE - 1:.0%} between two epochs in the window, and the range of "
              "the six fits' errors."), "",
              ("| Condition | k | robust: dead | robust: fits with a rise | robust: error | non_robust: dead | "
              "non_robust: fits with a rise | non_robust: error |"), "| --- " * 8 + "|"]
    for s in result["summaries"]:
        cells = [f"{g['dead_at_last_mean']:.0f} | {g['fits_with_a_rise']} of {g['fits']} | "
                 f"{g['error_min']:.4f} to {g['error_max']:.4f}" for g in (s["by_group"][x] for x in GROUPS)]
        lines.append(f"| {s['condition']} | {s['k']} | {cells[0]} | {cells[1]} |")
    problems = result["problems"]
    lines += ["", f"Files: {len(result['files'])} at revision `{result['revision'][:10]}` of `{week4.HF_REPO}`. "
              + ("Every file checked out (topk.py v2, 50 epochs, seeds 1001 and 1002, TF32 off, k = 16 errors as "
                 "committed)." if not problems else "Problems: " + "; ".join(problems))]
    return "\n".join(lines) + "\n"


def main() -> int:
    from huggingface_hub import snapshot_download
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is not set; it needs read access to " + week4.HF_REPO)
    patterns = [model_path(g, r, c) for g in GROUPS for r in RUNS for c in week4.CONDITIONS]
    root = Path(snapshot_download(week4.HF_REPO, repo_type="model", revision=REVISION, token=token,
                                  allow_patterns=patterns))
    fits, files, problems = read_fits(root)
    result = {"task": "B3", "week": 5, "stage": "layer4.1", "hf_repo": week4.HF_REPO, "revision": REVISION,
              "epochs": [week4.FIRST, week4.LAST], "files": files, "problems": problems,
              "summaries": [summarize(fits, c, k) for c in week4.CONDITIONS for k in week4.KS], "fits": fits}
    (HERE / "set_c_late_decline.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    text = markdown(result)
    (HERE / "set_c_late_decline.md").write_text(text, encoding="utf-8")
    print(text)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
