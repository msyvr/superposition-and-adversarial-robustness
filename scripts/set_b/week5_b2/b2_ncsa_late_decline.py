"""Week 5 B2: the TopK fits' late decline by ε on the fits the five-run NCSA baseline reads (#79).

Written by team iuha (Track B). The registered five-run TopK outcome was read after this comparison on its own fits
(b2_x2_late_decline.py, #72). The NCSA baseline at five runs (#79), reported beside it, reads two groups of fits that
check did not cover:

  - P, the five NCSA ε = 0 models' own standardized fits (week4_c1/ncsa_ref/ncsa/);
  - G, all twenty models' fits rescaled to the five NCSA models' mean norm (week4_c1/ncsax5_ref/).

P for the fifteen ε > 0 models is the registered standardized fit (week4_c1/t4_ref/), which #52 and #72 covered; those
fifteen are read again here because the comparison is across ε. So each condition is compared over all twenty models,
exactly as the NCSA baseline reads them, with #72's quantity and file checks (imported from b2_x2_late_decline.py):
each fit's relative decline of the training loss from epoch 41 to epoch 50, against the spread between the two
autoencoder seeds. Each file's k = 16 error must equal the value committed for it: #79's head for the new fits, #68's
merge for the registered ones. Files are read at a pinned Hugging Face revision.

  git fetch origin pull/79/head      # while #79 is open
  HF_TOKEN=... uv run --with huggingface_hub --with matplotlib python scripts/set_b/week5_b2/b2_ncsa_late_decline.py

Writes b2_ncsa_late_decline.json, .md and .png beside this script. No GPU. Exits 1 if any file fails its checks.
"""

import argparse
import csv
import hashlib
import io
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import b2_x2_late_decline as x2

REVISION = "d8bc0e094de58f028841deff999762e364502ea2"  # the repository's head on November 15, 08:44 UTC
NCSA_FIVE = "76035a5e6885ba3b809b61b80f8b88b2f4e80220"  # PR #79's head (open on November 17)
REGISTERED = x2.C4_REF  # PR #68's merge: the registered standardized fits' committed values
X2_RESULT_REF = "16dde52"  # PR #72's merge: the registered fits' late decline
X2_RESULT = "scripts/set_b/week5_b2/b2_x2_late_decline.json"
REFERENCE_GROUP = "ncsa"
MODELS = [(REFERENCE_GROUP if e == 0 else "adversarial", e, r) for e in x2.EPSILONS for r in range(5)]
RUNS = tuple(range(5))
CONDITIONS = x2.CONDITIONS
_C4 = "scripts/set_b/week5_c4/"
# (condition, whether the model is an NCSA one) -> (Hugging Face folder, values file, its commit, its reference label)
SOURCES = {("standardize", True): ("week4_c1/ncsa_ref", _C4 + "c1_values_ncsa_ref.csv", NCSA_FIVE, "ncsa"),
           ("standardize", False): ("week4_c1/t4_ref", _C4 + "c1_values_t4_ref.csv", REGISTERED, "t4"),
           ("rescale", True): ("week4_c1/ncsax5_ref", _C4 + "c1_values_ncsax5_ref.csv", NCSA_FIVE, "ncsax5"),
           ("rescale", False): ("week4_c1/ncsax5_ref", _C4 + "c1_values_ncsax5_ref.csv", NCSA_FIVE, "ncsax5")}


def source(group: str, condition: str) -> tuple:
    return SOURCES[(condition, group == REFERENCE_GROUP)]


def is_new(group: str, condition: str) -> bool:
    """Whether #72's check did not read this fit: every rescaled fit, and the NCSA models' standardized ones."""
    return condition == "rescale" or group == REFERENCE_GROUP


def model_path(group: str, eps: float, run: int, condition: str) -> str:
    return f"{source(group, condition)[0]}/{group}/eps_{eps}/run_{run}/layer4.1/topk_{condition}.json"


def download(revision: str) -> Path:
    """The forty TopK files at the pinned revision, in the Hugging Face cache."""
    from huggingface_hub import snapshot_download

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is not set; it needs read access to " + x2.HF_REPO)
    patterns = [model_path(g, e, r, c) for g, e, r in MODELS for c in CONDITIONS]
    try:
        return Path(snapshot_download(x2.HF_REPO, repo_type="model", revision=revision, token=token,
                                      allow_patterns=patterns))
    except Exception as error:
        raise SystemExit(f"cannot read {x2.HF_REPO} at {revision[:10]}: {type(error).__name__}") from error


def committed_topk_values() -> dict:
    """The committed k = 16 errors, {(group, ε, run, condition): value}, each from the file its fit belongs to."""
    values = {}
    for (condition, ncsa_model), (_, path, ref, reference) in SOURCES.items():
        for r in csv.DictReader(io.StringIO(x2.git_show(ref, path))):
            mine = (r["group"] == REFERENCE_GROUP) == ncsa_model and r["group"] in (REFERENCE_GROUP, "adversarial")
            if (mine and r["stage"] == "layer4.1" and r["reference"] == reference and r["condition"] == condition
                    and r["topk_k16"]):
                values[(r["group"], float(r["epsilon"]), int(r["run"]), condition)] = float(r["topk_k16"])
    return values


def read_fits(root: Path) -> tuple[list[dict], list[dict], list[str]]:
    """One row per fit (model, condition, k, seed) with its late decline; the files read; any problems found."""
    committed = committed_topk_values()
    fits, files, problems = [], [], []
    for group, eps, run in MODELS:
        for condition in CONDITIONS:
            path = model_path(group, eps, run, condition)
            blob = (root / path).read_bytes()
            record = json.loads(blob)
            key = (group, eps, run, condition)
            files.append({"path": path, "sha256": hashlib.sha256(blob).hexdigest(),
                          "new": is_new(group, condition)})
            problems += x2.file_problems(record, key, committed.get(key))
            fits += [{"group": group, "epsilon": eps, "run": run, "condition": condition, "k": f["k"],
                      "seed": f["seed"], "error": f["error"],
                      "late_decline": x2.late_decline(f["fit"]["epoch_losses"]),
                      "losses": f["fit"]["epoch_losses"]} for f in record["fits"]]
    return fits, files, problems


def registered_summaries() -> dict:
    """#72's all-twenty summaries on the registered fits, {(condition, k): summary}, from its committed result."""
    result = json.loads(x2.git_show(X2_RESULT_REF, X2_RESULT))
    return {(s["condition"], s["k"]): s for s in result["summaries"] if s["runs"] == list(RUNS)}


def plot(path: Path, fits: list[dict]) -> None:
    """At k = 16, each fit's loss relative to its epoch-50 value, from epoch 21, by ε; the new fits solid."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = {0.0: "#1f6feb", 0.01: "#2da44e", 0.02: "#d4762c", 0.03: "#cf222e"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    epochs = list(range(21, x2.EPOCHS + 1))
    for ax, condition in zip(axes, CONDITIONS, strict=True):
        for f in (f for f in fits if f["condition"] == condition and f["k"] == x2.PRIMARY_K):
            new = is_new(f["group"], condition)
            ax.plot(epochs, [f["losses"][e - 1] / f["losses"][-1] for e in epochs], color=colours[f["epsilon"]],
                    lw=1.3 if new else 0.7, alpha=0.9 if new else 0.35, ls="-" if new else "--")
        ax.axvspan(x2.FIRST, x2.LAST, color="0.9", zorder=0)
        ax.set_title(f"{condition}, k = {x2.PRIMARY_K} (NCSA baseline, five runs)")
        ax.set_xlabel("epoch")
    axes[0].set_ylabel("training loss / loss at epoch 50")
    for eps, colour in colours.items():
        axes[1].plot([], [], color=colour, label=f"ε = {eps}")
    axes[1].plot([], [], color="0.4", ls="--", lw=0.7, label="registered fits (#72)")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def table(summaries: list[dict], registered: dict) -> list[str]:
    header = ("| Condition | k | ε = 0 | ε = 0.01 | ε = 0.02 | ε = 0.03 | Seed spread | ε range / seed spread | "
              "Registered fits (#72) |")
    lines = [header, "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for s in summaries:
        cells = [f"{b['mean']:.4f} [{b['min']:.4f}, {b['max']:.4f}]" for b in s["by_epsilon"].values()]
        lines.append(f"| {s['condition']} | {s['k']} | {' | '.join(cells)} | {s['seed_spread_mean']:.4f} "
                     f"({s['seed_spread_max']:.4f}) | {s['range_over_seed_spread']:.1f} | "
                     f"{registered[(s['condition'], s['k'])]['range_over_seed_spread']:.1f} |")
    return lines


def markdown(result: dict, registered: dict) -> str:
    new = sum(f["new"] for f in result["files"])
    intro = (f"Relative decline of each fit's training loss from epoch {x2.FIRST} to epoch {x2.LAST}: the mean over "
             "each ε's ten fits (range in brackets). Seed spread: per model, the absolute difference between seed "
             "1001's and seed 1002's declines, mean (max). Standardize fits are P's: the five NCSA models' own "
             "(`ncsa_ref`) at ε = 0 and the registered ones (`t4_ref`) at ε > 0. Rescale fits are G's "
             "(`ncsax5_ref`), all twenty. The last column is the same ratio on the registered primary's fits (#72, "
             "all twenty models).")
    zero = [f"- {s['condition']}, k = {s['k']}: {s['by_epsilon']['0.0']['mean']:.4f} here, "
            f"{registered[(s['condition'], s['k'])]['by_epsilon']['0.0']['mean']:.4f} on the T4 models (#72)"
            for s in result["summaries"] if s["k"] == x2.PRIMARY_K]
    checked = ("Every file checked out (topk.py v2, 50 epochs, seeds 1001 and 1002, TF32 off, k = 16 errors as "
               "committed)." if not result["problems"] else f"Problems: {'; '.join(result['problems'])}.")
    title = (f"# Week 5 B2: the TopK fits' late decline by ε on the five-run NCSA baseline's fits (epochs {x2.FIRST} "
             f"to {x2.LAST})")
    files = (f"Files: {len(result['files'])} at revision `{result['revision'][:10]}` of `{x2.HF_REPO}`, {new} of "
             f"them not read by #72. {checked}")
    return "\n".join([title, "", intro, "", "## All twenty models (runs 0 to 4; ten fits per ε)", "",
                      *table(result["summaries"], registered), "",
                      "## The ε = 0 models' mean decline, NCSA against T4", "", *zero, "", files, ""])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--out-dir", type=Path, default=HERE)
    args = parser.parse_args()
    fits, files, problems = read_fits(download(args.revision))
    summaries = [x2.summarize(fits, RUNS, c, k) for c in CONDITIONS for k in x2.KS]
    registered = registered_summaries()
    result = {"task": "B2 (late decline, NCSA baseline at five runs)", "week": 5, "stage": "layer4.1",
              "hf_repo": x2.HF_REPO, "revision": args.revision, "ncsa_ref": NCSA_FIVE, "registered_ref": REGISTERED,
              "x2_result_ref": X2_RESULT_REF, "epochs": [x2.FIRST, x2.LAST], "files": files, "problems": problems,
              "summaries": summaries,
              "registered_ratios": {f"{c}/{k}": s["range_over_seed_spread"] for (c, k), s in registered.items()},
              "fits": [{key: v for key, v in f.items() if key != "losses"} for f in fits]}
    (args.out_dir / "b2_ncsa_late_decline.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    report = markdown(result, registered)
    (args.out_dir / "b2_ncsa_late_decline.md").write_text(report, encoding="utf-8")
    plot(args.out_dir / "b2_ncsa_late_decline.png", fits)
    print(report)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
