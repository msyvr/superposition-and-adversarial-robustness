"""Week 4 B2: the TopK fits' late decline by ε, before TopK's outcome is read (added to B2 on November 5).

Written by team iuha (Track B). The stopping check (docs/prereg.md, November 5) found the TopK error still falling at
epoch 50, so equal epochs need not mean equal convergence. From each of C1's TopK fits on set (b) at layer4.1 (12
models, standardize and rescale, k = 8, 16 and 32, seeds 1001 and 1002), the relative decline of the recorded training
loss from epoch 41 to epoch 50,

    (loss at epoch 41 - loss at epoch 50) / loss at epoch 41,

reported by ε beside the spread between the seeds (per model, |decline at seed 1001 - decline at seed 1002|). The
week plan's judgment: if the decline differs by ε by about the seed spread or more, it is posted before TopK's
outcome. The loss is topk.py's epoch_losses: each epoch's mean reconstruction MSE over the rows' variance, in training.

The files are C1's topk_<condition>.json on Hugging Face (algoverse-iua/week2-c1-checkpoints, week4_c1/t4_ref/),
read at a pinned revision, since the repository keeps receiving X2's checkpoints. Each file is also checked: topk.py
v2, all 50 epochs run, seeds 1001 and 1002, TF32 off, and each k's error the mean of its two seeds' and, at k = 16,
equal to C1's committed value (c1_values_t4_ref.csv at #42's head).

  git fetch origin pull/42/head
  HF_TOKEN=... uv run --with huggingface_hub --with matplotlib python scripts/set_b/week4_b2/b2_topk_late_decline.py

Writes b2_topk_late_decline.json, .md and .png beside this script. No GPU.
"""

import argparse
import csv
import hashlib
import io
import json
import os
import statistics
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
HF_REPO = "algoverse-iua/week2-c1-checkpoints"
REVISION = "950de36478e78cdbb443f3f80f4014d1c8d6c43b"  # the repository's head on November 8, 04:27 UTC
PREFIX = "week4_c1/t4_ref"
MODELS = [("t4", 0.0, r) for r in range(3)] + [("adversarial", e, r) for e in (0.01, 0.02, 0.03) for r in range(3)]
CONDITIONS = ("standardize", "rescale")
KS = (8, 16, 32)
SEEDS = [1001, 1002]
EPOCHS = 50
FIRST, LAST = 41, 50
PRIMARY_K = 16
TOPK_VERSION = "topk.py 2026-11-03 v2"
C1_REF = "2281ce8a6bb44a6bfbe1070c283e8e7c087f8ce1"  # PR #42's head
C1_VALUES = "scripts/set_b/week4_c1/c1_values_t4_ref.csv"


def model_path(group: str, eps: float, run: int, condition: str) -> str:
    return f"{PREFIX}/{group}/eps_{eps}/run_{run}/layer4.1/topk_{condition}.json"


def download(revision: str) -> Path:
    """C1's 24 TopK files at the pinned revision, in the Hugging Face cache."""
    from huggingface_hub import snapshot_download

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is not set; it needs read access to " + HF_REPO)
    patterns = [model_path(g, e, r, c) for g, e, r in MODELS for c in CONDITIONS]
    return Path(snapshot_download(HF_REPO, repo_type="model", revision=revision, token=token,
                                  allow_patterns=patterns))


def c1_topk_values() -> dict:
    """C1's committed k = 16 errors, {(group, ε, run, condition): value}."""
    text = subprocess.check_output(["git", "show", f"{C1_REF}:{C1_VALUES}"]).decode("utf-8")
    return {(r["group"], float(r["epsilon"]), int(r["run"]), r["condition"]): float(r["topk_k16"])
            for r in csv.DictReader(io.StringIO(text)) if r["stage"] == "layer4.1" and r["topk_k16"]}


def late_decline(losses: list[float]) -> float:
    return (losses[FIRST - 1] - losses[LAST - 1]) / losses[FIRST - 1]


def file_problems(record: dict, key: tuple, c1_value: float | None) -> list[str]:
    """Everything about one result file that differs from what C1's README and the preregistration state."""
    problems = []
    if record.get("topk_version") != TOPK_VERSION:
        problems.append(f"topk_version {record.get('topk_version')!r}")
    if record["topk_config"]["stop_early"] or record["seeds"] != SEEDS:
        problems.append("stop_early on or seeds not 1001 and 1002")
    if record["allow_tf32_matmul"] or record["allow_tf32_cudnn"]:
        problems.append("TF32 on")
    for fit in record["fits"]:
        if fit["fit"]["epochs_run"] != EPOCHS or len(fit["fit"]["epoch_losses"]) != EPOCHS:
            problems.append(f"k {fit['k']} seed {fit['seed']}: {fit['fit']['epochs_run']} epochs")
    for k in KS:
        seeds = [f["error"] for f in record["fits"] if f["k"] == k]
        if len(seeds) != 2 or abs(statistics.mean(seeds) - record["error"][str(k)]) > 1e-12:
            problems.append(f"k {k}: the error is not the mean of its two seeds'")
    if c1_value is None or record["error"][str(PRIMARY_K)] != c1_value:
        problems.append(f"k {PRIMARY_K}: {record['error'][str(PRIMARY_K)]} against C1's committed {c1_value}")
    return [f"{'/'.join(map(str, key))}: {p}" for p in problems]


def read_fits(root: Path) -> tuple[list[dict], list[dict], list[str]]:
    """One row per fit (model, condition, k, seed) with its late decline; the files read; any problems found."""
    c1 = c1_topk_values()
    fits, files, problems = [], [], []
    for group, eps, run in MODELS:
        for condition in CONDITIONS:
            path = model_path(group, eps, run, condition)
            blob = (root / path).read_bytes()
            record = json.loads(blob)
            files.append({"path": path, "sha256": hashlib.sha256(blob).hexdigest()})
            problems += file_problems(record, (group, eps, run, condition), c1.get((group, eps, run, condition)))
            fits += [{"group": group, "epsilon": eps, "run": run, "condition": condition, "k": f["k"],
                      "seed": f["seed"], "error": f["error"], "late_decline": late_decline(f["fit"]["epoch_losses"]),
                      "rule_epoch": f["fit"]["rule_epoch"], "dead_at_last": f["fit"]["epoch_dead_latents"][-1],
                      "losses": f["fit"]["epoch_losses"]} for f in record["fits"]]
    return fits, files, problems


def summarize(fits: list[dict], condition: str, k: int) -> dict:
    """By ε: the late decline over the six fits; the seed spread; how far apart the ε groups' means are."""
    mine = [f for f in fits if f["condition"] == condition and f["k"] == k]
    epsilons = sorted({f["epsilon"] for f in mine})
    by_eps = {}
    for eps in epsilons:
        values = [f["late_decline"] for f in mine if f["epsilon"] == eps]
        by_eps[str(eps)] = {"mean": statistics.mean(values), "min": min(values), "max": max(values), "fits": len(values)}
    spreads = []
    for group, eps, run in MODELS:
        pair = [f["late_decline"] for f in mine if (f["group"], f["epsilon"], f["run"]) == (group, eps, run)]
        spreads.append(abs(pair[0] - pair[1]))
    means = [by_eps[str(e)]["mean"] for e in epsilons]
    seed_spread = statistics.mean(spreads)
    between = max(means) - min(means)
    return {"condition": condition, "k": k, "by_epsilon": by_eps, "seed_spread_mean": seed_spread,
            "seed_spread_max": max(spreads), "between_epsilon_range": between,
            "eps0_minus_eps003": by_eps["0.0"]["mean"] - by_eps["0.03"]["mean"],
            "range_over_seed_spread": between / seed_spread}


def plot(path: Path, fits: list[dict]) -> None:
    """At k = 16, each fit's loss relative to its epoch-50 value, from epoch 21, by ε."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = {0.0: "#1f6feb", 0.01: "#2da44e", 0.02: "#d4762c", 0.03: "#cf222e"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    epochs = list(range(21, EPOCHS + 1))
    for ax, condition in zip(axes, CONDITIONS, strict=True):
        for f in (f for f in fits if f["condition"] == condition and f["k"] == PRIMARY_K):
            rel = [f["losses"][e - 1] / f["losses"][-1] for e in epochs]
            ax.plot(epochs, rel, color=colours[f["epsilon"]], lw=1, alpha=0.8)
        ax.axvspan(FIRST, LAST, color="0.9", zorder=0)
        ax.set_title(f"{condition}, k = {PRIMARY_K}")
        ax.set_xlabel("epoch")
    axes[0].set_ylabel("training loss / loss at epoch 50")
    for eps, colour in colours.items():
        axes[1].plot([], [], color=colour, label=f"ε = {eps}")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def markdown(result: dict) -> str:
    intro = (f"Relative decline of each fit's training loss from epoch {FIRST} to epoch {LAST}, mean over each ε's "
             "six fits (three runs, two seeds; range in brackets). Seed spread: per model, the absolute difference "
             "between seed 1001's and seed 1002's declines, mean (max) over the 12 models.")
    lines = [f"# Week 4 B2: the TopK fits' late decline by ε (epochs {FIRST} to {LAST})", "", intro, "",
             "| Condition | k | ε = 0 | ε = 0.01 | ε = 0.02 | ε = 0.03 | Seed spread | ε range / seed spread |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for s in result["summaries"]:
        cells = [f"{b['mean']:.4f} [{b['min']:.4f}, {b['max']:.4f}]" for b in s["by_epsilon"].values()]
        lines.append(f"| {s['condition']} | {s['k']} | {' | '.join(cells)} | {s['seed_spread_mean']:.4f} "
                     f"({s['seed_spread_max']:.4f}) | {s['range_over_seed_spread']:.1f} |")
    lines += ["", f"Files: {len(result['files'])} at revision `{result['revision'][:10]}` of `{HF_REPO}`. "
              + ("Every file checked out (topk.py v2, 50 epochs, seeds 1001 and 1002, TF32 off, errors as C1 "
                 "committed)." if not result["problems"] else f"Problems: {'; '.join(result['problems'])}."), ""]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--out-dir", type=Path, default=HERE)
    args = parser.parse_args()
    fits, files, problems = read_fits(download(args.revision))
    summaries = [summarize(fits, c, k) for c in CONDITIONS for k in KS]
    result = {"task": "B2 (late decline)", "week": 4, "stage": "layer4.1", "hf_repo": HF_REPO,
              "revision": args.revision, "epochs": [FIRST, LAST], "files": files, "problems": problems,
              "summaries": summaries, "fits": [{k: v for k, v in f.items() if k != "losses"} for f in fits]}
    (args.out_dir / "b2_topk_late_decline.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    report = markdown(result)
    (args.out_dir / "b2_topk_late_decline.md").write_text(report, encoding="utf-8")
    plot(args.out_dir / "b2_topk_late_decline.png", fits)
    print(report)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
