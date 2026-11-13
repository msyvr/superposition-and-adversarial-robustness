"""Week 5 B2: the TopK fits' late decline by ε on X2's runs 3 and 4, before the five-run TopK outcome is read.

Written by team iuha (Track B). Week 4 B2 (#52) found set (b)'s TopK fits on runs 0 to 2 still falling at epoch 50,
and falling by different amounts at different ε: at k = 16 the range of the decline across ε was 17.0 (standardize)
and 5.9 (rescale) times the spread between autoencoder seeds, and a 150-epoch refit followed. Week 5's plan asks for
the same comparison on X2's eight models (runs 3 and 4) before the five-run TopK outcome is read; C5 (#69) marks that
outcome pending until it is posted.

The five-run primary reads P from each model's standardized fit (week4_c1/t4_ref/: runs 0 to 2 from week 4 C1, runs 3
and 4 from week 5 C4's pass A) and G from its fit rescaled to the five T4 models' mean norm (week4_c1/t4x5_ref/, refit
for all twenty models in pass B). So the comparison is made twice: on X2's eight models, as the plan asks, and on all
twenty, since every G fit in the five-run primary is new.

The quantity is #52's: each fit's relative decline of the recorded training loss from epoch 41 to epoch 50,

    (loss at epoch 41 - loss at epoch 50) / loss at epoch 41,

beside the spread between the seeds (per model, |decline at seed 1001 - decline at seed 1002|). Every file is checked:
topk.py v2, all 50 epochs run, seeds 1001 and 1002, TF32 off, each k's error the mean of its two seeds', and the k = 16
error equal to C4's committed value (#68's merge). Files are read at a pinned Hugging Face revision.

  HF_TOKEN=... uv run --with huggingface_hub --with matplotlib python scripts/set_b/week5_b2/b2_x2_late_decline.py

Writes b2_x2_late_decline.json, .md and .png beside this script. No GPU. Exits 1 if any file fails its checks.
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
REVISION = "3bcd28dd1e0f5b5267594d0d3570cc0d103380cc"  # the repository's head on November 12, 05:30 UTC
SOURCES = {"standardize": "week4_c1/t4_ref", "rescale": "week4_c1/t4x5_ref"}  # P's fits and G's, as C5 reads them
C4_REF = "170db18f6c6e428c4111f38dab41b6b6a959c770"  # PR #68's merge (week 5 C4)
C4_VALUES = {"standardize": "scripts/set_b/week5_c4/c1_values_t4_ref.csv",
             "rescale": "scripts/set_b/week5_c4/c1_values_t4x5_ref.csv"}
WEEK4_REF = "6c2038325818157c4b0347634859262186770275"  # PR #52's merge (week 4 B2)
WEEK4_RESULT = "scripts/set_b/week4_b2/b2_topk_late_decline.json"
EPSILONS = (0.0, 0.01, 0.02, 0.03)
MODELS = [("t4" if e == 0 else "adversarial", e, r) for e in EPSILONS for r in range(5)]
X2_RUNS = (3, 4)
CONDITIONS = ("standardize", "rescale")
KS = (8, 16, 32)
SEEDS = [1001, 1002]
EPOCHS = 50
FIRST, LAST = 41, 50
PRIMARY_K = 16
TOPK_VERSION = "topk.py 2026-11-03 v2"


def model_path(group: str, eps: float, run: int, condition: str) -> str:
    return f"{SOURCES[condition]}/{group}/eps_{eps}/run_{run}/layer4.1/topk_{condition}.json"


def git_show(ref: str, path: str) -> str:
    return subprocess.check_output(["git", "show", f"{ref}:{path}"]).decode("utf-8")


def download(revision: str) -> Path:
    """The forty TopK files at the pinned revision, in the Hugging Face cache."""
    from huggingface_hub import snapshot_download

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is not set; it needs read access to " + HF_REPO)
    patterns = [model_path(g, e, r, c) for g, e, r in MODELS for c in CONDITIONS]
    return Path(snapshot_download(HF_REPO, repo_type="model", revision=revision, token=token,
                                  allow_patterns=patterns))


def c4_topk_values() -> dict:
    """C4's committed k = 16 errors, {(group, ε, run, condition): value}: standardize from t4_ref, rescale from t4x5."""
    values = {}
    for condition, path in C4_VALUES.items():
        for r in csv.DictReader(io.StringIO(git_show(C4_REF, path))):
            if r["stage"] == "layer4.1" and r["condition"] == condition and r["topk_k16"]:
                values[(r["group"], float(r["epsilon"]), int(r["run"]), condition)] = float(r["topk_k16"])
    return values


def late_decline(losses: list[float]) -> float:
    return (losses[FIRST - 1] - losses[LAST - 1]) / losses[FIRST - 1]


def file_problems(record: dict, key: tuple, c4_value: float | None) -> list[str]:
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
    if c4_value is None or record["error"][str(PRIMARY_K)] != c4_value:
        problems.append(f"k {PRIMARY_K}: {record['error'][str(PRIMARY_K)]} against C4's committed {c4_value}")
    return [f"{'/'.join(map(str, key))}: {p}" for p in problems]


def read_fits(root: Path) -> tuple[list[dict], list[dict], list[str]]:
    """One row per fit (model, condition, k, seed) with its late decline; the files read; any problems found."""
    c4 = c4_topk_values()
    fits, files, problems = [], [], []
    for group, eps, run in MODELS:
        for condition in CONDITIONS:
            path = model_path(group, eps, run, condition)
            blob = (root / path).read_bytes()
            record = json.loads(blob)
            files.append({"path": path, "sha256": hashlib.sha256(blob).hexdigest()})
            problems += file_problems(record, (group, eps, run, condition), c4.get((group, eps, run, condition)))
            fits += [{"group": group, "epsilon": eps, "run": run, "condition": condition, "k": f["k"],
                      "seed": f["seed"], "error": f["error"], "late_decline": late_decline(f["fit"]["epoch_losses"]),
                      "losses": f["fit"]["epoch_losses"]} for f in record["fits"]]
    return fits, files, problems


def summarize(fits: list[dict], runs: tuple[int, ...], condition: str, k: int) -> dict:
    """By ε: the late decline over the chosen runs' fits; the seed spread; how far apart the ε groups' means are."""
    mine = [f for f in fits if f["condition"] == condition and f["k"] == k and f["run"] in runs]
    by_eps, spreads = {}, []
    for eps in EPSILONS:
        values = [f["late_decline"] for f in mine if f["epsilon"] == eps]
        by_eps[str(eps)] = {"mean": statistics.mean(values), "min": min(values), "max": max(values),
                            "fits": len(values)}
        for run in runs:
            pair = [f["late_decline"] for f in mine if (f["epsilon"], f["run"]) == (eps, run)]
            spreads.append(abs(pair[0] - pair[1]))
    means = [b["mean"] for b in by_eps.values()]
    seed_spread = statistics.mean(spreads)
    between = max(means) - min(means)
    return {"runs": list(runs), "condition": condition, "k": k, "by_epsilon": by_eps,
            "seed_spread_mean": seed_spread, "seed_spread_max": max(spreads), "between_epsilon_range": between,
            "eps0_minus_eps003": by_eps["0.0"]["mean"] - by_eps["0.03"]["mean"],
            "range_over_seed_spread": between / seed_spread}


def week4_ratios() -> dict:
    """Week 4 B2's range / seed spread on runs 0 to 2, {(condition, k): ratio}, from its committed result."""
    result = json.loads(git_show(WEEK4_REF, WEEK4_RESULT))
    return {(s["condition"], s["k"]): s["range_over_seed_spread"] for s in result["summaries"]}


def plot(path: Path, fits: list[dict]) -> None:
    """At k = 16, each fit's loss relative to its epoch-50 value, from epoch 21, by ε; X2's runs solid."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = {0.0: "#1f6feb", 0.01: "#2da44e", 0.02: "#d4762c", 0.03: "#cf222e"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    epochs = list(range(21, EPOCHS + 1))
    for ax, condition in zip(axes, CONDITIONS, strict=True):
        for f in (f for f in fits if f["condition"] == condition and f["k"] == PRIMARY_K):
            x2 = f["run"] in X2_RUNS
            ax.plot(epochs, [f["losses"][e - 1] / f["losses"][-1] for e in epochs], color=colours[f["epsilon"]],
                    lw=1.3 if x2 else 0.7, alpha=0.9 if x2 else 0.35, ls="-" if x2 else "--")
        ax.axvspan(FIRST, LAST, color="0.9", zorder=0)
        ax.set_title(f"{condition} ({SOURCES[condition].split('/')[1]}), k = {PRIMARY_K}")
        ax.set_xlabel("epoch")
    axes[0].set_ylabel("training loss / loss at epoch 50")
    for eps, colour in colours.items():
        axes[1].plot([], [], color=colour, label=f"ε = {eps}")
    axes[1].plot([], [], color="0.4", ls="--", lw=0.7, label="runs 0-2")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def table(summaries: list[dict], week4: dict) -> list[str]:
    header = ("| Condition | k | ε = 0 | ε = 0.01 | ε = 0.02 | ε = 0.03 | Seed spread | ε range / seed spread | "
              "Week 4 (runs 0-2) |")
    lines = [header, "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for s in summaries:
        cells = [f"{b['mean']:.4f} [{b['min']:.4f}, {b['max']:.4f}]" for b in s["by_epsilon"].values()]
        lines.append(f"| {s['condition']} | {s['k']} | {' | '.join(cells)} | {s['seed_spread_mean']:.4f} "
                     f"({s['seed_spread_max']:.4f}) | {s['range_over_seed_spread']:.1f} | "
                     f"{week4[(s['condition'], s['k'])]:.1f} |")
    return lines


def markdown(result: dict, week4: dict) -> str:
    x2 = [s for s in result["summaries"] if s["runs"] == list(X2_RUNS)]
    twenty = [s for s in result["summaries"] if s["runs"] == list(range(5))]
    intro = (f"Relative decline of each fit's training loss from epoch {FIRST} to epoch {LAST}: the mean over each "
             "ε's fits (range in brackets). Seed spread: per model, the absolute difference between seed 1001's and "
             "seed 1002's declines, mean (max). Standardize fits are P's (`t4_ref`), rescale fits G's (`t4x5_ref`), "
             "as the five-run primary reads them. The last column is week 4 B2's ratio on runs 0 to 2.")
    lines = [f"# Week 5 B2: the TopK fits' late decline by ε on X2's runs 3 and 4 (epochs {FIRST} to {LAST})", "",
             intro, "",
             "## X2's eight models (runs 3 and 4; four fits per ε)", "", *table(x2, week4), "",
             "## All twenty models (runs 0 to 4; ten fits per ε)", "", *table(twenty, week4), "",
             f"Files: {len(result['files'])} at revision `{result['revision'][:10]}` of `{HF_REPO}`. "
             + ("Every file checked out (topk.py v2, 50 epochs, seeds 1001 and 1002, TF32 off, k = 16 errors as C4 "
                "committed)." if not result["problems"] else f"Problems: {'; '.join(result['problems'])}."), ""]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--out-dir", type=Path, default=HERE)
    args = parser.parse_args()
    fits, files, problems = read_fits(download(args.revision))
    summaries = [summarize(fits, runs, c, k) for runs in (X2_RUNS, tuple(range(5))) for c in CONDITIONS for k in KS]
    week4 = week4_ratios()
    result = {"task": "B2 (late decline, X2)", "week": 5, "stage": "layer4.1", "hf_repo": HF_REPO,
              "revision": args.revision, "c4_ref": C4_REF, "week4_ref": WEEK4_REF, "epochs": [FIRST, LAST],
              "files": files, "problems": problems, "summaries": summaries,
              "week4_ratios": {f"{c}/{k}": v for (c, k), v in week4.items()},
              "fits": [{key: v for key, v in f.items() if key != "losses"} for f in fits]}
    (args.out_dir / "b2_x2_late_decline.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    report = markdown(result, week4)
    (args.out_dir / "b2_x2_late_decline.md").write_text(report, encoding="utf-8")
    plot(args.out_dir / "b2_x2_late_decline.png", fits)
    print(report)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
