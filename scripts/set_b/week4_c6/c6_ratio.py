"""Week 4 C6: set (b)'s count ratio against Bereska et al.'s Figure 8b.

For each training epsilon, each adversarially trained model's count divided by the mean count of the three epsilon = 0
models, at layer4.1, raw condition (the paper's own measure, with no rescaling). This is the registered normalization
(docs/prereg.md, section 2; decision.normalize): separately trained models are not paired by seed. The three runs'
ratios, their mean and standard deviation, are set beside Figure 8b's
value at 1x width (week 2 C4's reading, fig8b_1x_layer4_read_values.csv), for clean inputs, adversarial inputs and
their average (the model's count).

The task's rule (week 4 C6, X4's architecture from Figure 8b): if Bereska et al. have not said which network their
1x denotes, compare the raw layer4.1 count ratio (epsilon = 0.03 over epsilon = 0, clean inputs) with Figure 8b's 1x
value at epsilon = 0.03. If their value lies within the range of set (b)'s three runs (a convention), their 1x is the
standard ResNet-18. The verdict below applies that rule to the three runs' ratios and is recorded for week 6.

Reads C1's results from Hugging Face (week4_c1/t4_ref/...; c1_measure.py writes them), so it needs no GPU.
epsilon = 0 is the T4 group (the registered epsilon = 0 models). Writes c6_ratio.json and c6_ratio.md next to this
script. An epsilon whose six count files are not all there yet is skipped and listed.

From the repository root, HF_TOKEN set:
  uv run --with huggingface_hub python scripts/set_b/week4_c6/c6_ratio.py
"""

import argparse
import csv
import json
import math
import os
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
HF_REPO = "algoverse-iua/week2-c1-checkpoints"
FIG8B = ROOT / "scripts/set_b/week2_c4/fig8b_1x_layer4_read_values.csv"
RUNS = (0, 1, 2)
EPSILONS = (0.01, 0.02, 0.03)
# the count file's field for each input, and Figure 8b's column for it
INPUTS = {"clean": ("clean_mean", "clean"), "adversarial": ("adversarial_mean", "adversarial"),
          "model": ("count", "mean")}


def hf_token() -> str:
    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("set HF_TOKEN in the environment")
    return token


def count_path(reference: str, group: str, eps: float, run: int, stage: str, condition: str) -> str:
    """c1_measure.py's result path (result_dir + count_<condition>.json)."""
    return f"week4_c1/{reference}_ref/{group}/eps_{eps}/run_{run}/{stage}/count_{condition}.json"


def read_fig8b(path: Path) -> dict:
    """{epsilon: {"clean": v, "adversarial": v, "mean": v}} from week 2 C4's reading."""
    with path.open(encoding="utf-8", newline="") as f:
        return {round(float(r["epsilon"]), 4): {k: float(r[k]) for k in ("clean", "adversarial", "mean")}
                for r in csv.DictReader(f)}


def ratios(base: list[dict], adv: list[dict]) -> dict:
    """Each run's ratio adv[r] / mean(base) for each input (the registered normalization), with their mean and sd."""
    out = {}
    for name, (field, _) in INPUTS.items():
        denominator = statistics.mean(b[field] for b in base)
        per_run = [a[field] / denominator for a in adv]
        out[name] = {"per_run": per_run, "mean": statistics.mean(per_run), "sd": statistics.stdev(per_run)}
    return out


def compare(eps: float, r: dict, fig: dict | None) -> dict:
    """Each input's mean ratio beside Figure 8b's value: difference, relative difference, inside the runs' range."""
    out = {}
    for name, (_, col) in INPUTS.items():
        v = r[name]
        row = {"ours_mean": v["mean"], "ours_sd": v["sd"], "ours_per_run": v["per_run"]}
        if fig is not None:
            f = fig[col]
            row.update(fig8b=f, difference=v["mean"] - f, relative_difference=v["mean"] / f - 1,
                       fig8b_inside_run_range=min(v["per_run"]) <= f <= max(v["per_run"]))
        out[name] = row
    return out


def x4_verdict(results: list[dict]) -> dict | None:
    """The task's rule on the epsilon = 0.03, clean-input row: is Figure 8b's value within the three runs' range?"""
    row = next((r["comparison"]["clean"] for r in results if math.isclose(r["epsilon"], 0.03)), None)
    if row is None or "fig8b" not in row:
        return None
    lo, hi = min(row["ours_per_run"]), max(row["ours_per_run"])
    inside = lo <= row["fig8b"] <= hi
    return {
        "rule": ("if Figure 8b's 1x value at epsilon = 0.03 lies within the range of set (b)'s three runs (raw "
                 "layer4.1 count ratio, clean inputs), their 1x is the standard ResNet-18 (a convention)"),
        "applies_because": "Bereska et al. have not said which network their 1x denotes",
        "fig8b": row["fig8b"], "runs": row["ours_per_run"], "range": [lo, hi], "inside_range": inside,
        "conclusion": ("Figure 8b's 1x is the standard ResNet-18" if inside else
                       "Figure 8b's value lies outside the range of set (b)'s three runs, so the rule does not "
                       "identify their 1x as the standard ResNet-18"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="layer4.1")
    ap.add_argument("--condition", default="raw", choices=("raw", "rescale", "standardize"),
                    help="raw is the paper's own measure (default)")
    ap.add_argument("--reference", default="t4", choices=("t4", "ncsa"),
                    help="which C1 results folder (t4_ref is the registered one)")
    ap.add_argument("--fig8b", type=Path, default=FIG8B)
    ap.add_argument("--out", type=Path, default=HERE)
    a = ap.parse_args()

    from huggingface_hub import HfApi, hf_hub_download
    token = hf_token()
    files = set(HfApi(token=token).list_repo_files(HF_REPO))

    def read(path):
        return json.loads(Path(hf_hub_download(HF_REPO, path, token=token)).read_text(encoding="utf-8"))

    base_paths = [count_path(a.reference, "t4", 0.0, r, a.stage, a.condition) for r in RUNS]
    missing = [p for p in base_paths if p not in files]
    if missing:
        sys.exit("the epsilon = 0 counts are missing: " + ", ".join(missing))
    base = [read(p) for p in base_paths]
    fig8b = read_fig8b(a.fig8b)

    results, skipped = [], []
    for eps in EPSILONS:
        paths = [count_path(a.reference, "adversarial", eps, r, a.stage, a.condition) for r in RUNS]
        if any(p not in files for p in paths):
            skipped.append(eps)
            continue
        adv = [read(p) for p in paths]
        r = ratios(base, adv)
        results.append({"epsilon": eps, "training_seeds": [42 + run for run in RUNS],
                        "counts_eps0": {k: [b[f] for b in base] for k, (f, _) in INPUTS.items()},
                        "counts_eps": {k: [x[f] for x in adv] for k, (f, _) in INPUTS.items()},
                        "comparison": compare(eps, r, fig8b.get(round(eps, 4)))})
    if not results:
        sys.exit(f"no epsilon has all three counts yet (skipped {skipped})")

    summary = {"stage": a.stage, "condition": a.condition, "reference_folder": f"{a.reference}_ref",
               "normalization": ("each run's count over the mean of the three epsilon = 0 (T4) models' counts "
                                 "(docs/prereg.md section 2; decision.normalize); runs are not paired by seed"),
               "fig8b_source": str(a.fig8b.relative_to(ROOT)) if a.fig8b.is_relative_to(ROOT) else str(a.fig8b),
               "count_files": base_paths, "x4_verdict": x4_verdict(results), "results": results,
               "skipped_epsilons": skipped}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "c6_ratio.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")

    lines = [f"# Week 4 C6: count ratio against Figure 8b ({a.stage}, {a.condition})", ""]
    v = summary["x4_verdict"]
    if v is not None:
        lo, hi = v["range"]
        lines += [("Rule (week 4 C6, applies because Bereska et al. have not said which network their 1x denotes): "
                   "if Figure 8b's 1x value at epsilon = 0.03 lies within the range of set (b)'s three runs (raw "
                   "layer4.1 count ratio, clean inputs), their 1x is the standard ResNet-18."), "",
                  (f"Figure 8b at epsilon = 0.03: {v['fig8b']:.4f}. Set (b)'s three runs: "
                   f"{', '.join(f'{x:.4f}' for x in v['runs'])} (range {lo:.4f} to {hi:.4f}). "
                   f"Inside the range: **{'yes' if v['inside_range'] else 'no'}**."), "",
                  f"**Conclusion (recorded for week 6): {v['conclusion']}.**", ""]
    else:
        lines += ["The rule needs the epsilon = 0.03 row, not measured yet.", ""]
    lines += [("Ratio = each run's count over the mean count of the three epsilon = 0 models (the registered "
               "normalization). Figure 8b's value is week 2 C4's reading at 1x width."), "",
              "| epsilon | input | run 0 | run 1 | run 2 | mean (sd) | Figure 8b | difference | relative |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for res in results:
        for name, row in res["comparison"].items():
            ps = " | ".join(f"{x:.4f}" for x in row["ours_per_run"])
            fig = (f"{row['fig8b']:.4f} | {row['difference']:+.4f} | {100 * row['relative_difference']:+.1f}%"
                   if "fig8b" in row else "| |")
            lines.append(f"| {res['epsilon']:g} | {name} | {ps} | {row['ours_mean']:.4f} ({row['ours_sd']:.4f}) "
                         f"| {fig} |")
    if skipped:
        lines += ["", f"Not yet measured: epsilon {', '.join(f'{e:g}' for e in skipped)}."]
    lines += ["", ("Input: clean = clean-input count; adversarial = adversarial-input count; model = their "
                   "average (C1's count). Figure 8b columns: clean, adversarial, mean.")]
    (a.out / "c6_ratio.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
