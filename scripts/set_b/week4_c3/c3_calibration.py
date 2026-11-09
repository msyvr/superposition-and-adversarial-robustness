"""Week 4 C3: the calibration. How much of set (b)'s count change could scale alone produce?

Applies src/iuha/calibration.py (docs/prereg.md, "Calibration, week 4") to C1's results:
  norms   each model's mean activation norm at layer4.1 on clean inputs (stats_all.json, "clean" -> "mean_norm"),
          for the three epsilon = 0.03 models and the three epsilon = 0 (T4) models;
  counts  each model's clean-input count at layer4.1, raw condition (count_raw.json, "clean_mean");
  curve   P5's mean count at each scale c, lambda = 0.1 (scripts/set_b/week3_c4/p5_counts.csv).
The ratio of mean norms is read on P5's curve (linear in log c) for the predicted change from scale alone, and the
rule compares it with half the observed change. If the ratio lies outside P5's grid, no rule is applied and the
output says to rerun P5 at the ratio.

Reads C1's results from Hugging Face (c1_measure.py writes them), so it needs no GPU. Writes c3_calibration.json
and c3_calibration.md next to this script.

From the repository root, HF_TOKEN set:
  uv run --with huggingface_hub python scripts/set_b/week4_c3/c3_calibration.py
"""

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
HF_REPO = "algoverse-iua/week2-c1-checkpoints"
P5_CSV = ROOT / "scripts/set_b/week3_c4/p5_counts.csv"
STAGE = "layer4.1"
RUNS = (0, 1, 2)


def hf_token() -> str:
    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("set HF_TOKEN in the environment")
    return token


def model_dir(group: str, eps: float, run: int) -> str:
    """c1_measure.py's result folder for the registered (T4) reference."""
    return f"week4_c1/t4_ref/{group}/eps_{eps}/run_{run}/{STAGE}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--p5", type=Path, default=P5_CSV, help="P5's p5_counts.csv")
    ap.add_argument("--out", type=Path, default=HERE)
    a = ap.parse_args()

    sys.path.insert(0, str(ROOT / "src"))
    from huggingface_hub import HfApi, hf_hub_download

    from iuha import calibration
    token = hf_token()
    files = set(HfApi(token=token).list_repo_files(HF_REPO))

    def read(path):
        return json.loads(Path(hf_hub_download(HF_REPO, path, token=token)).read_text(encoding="utf-8"))

    sides = {"eps0": [model_dir("t4", 0.0, r) for r in RUNS],
             "eps003": [model_dir("adversarial", 0.03, r) for r in RUNS]}
    need = [f"{d}/{f}" for ds in sides.values() for d in ds for f in ("stats_all.json", "count_raw.json")]
    missing = [p for p in need if p not in files]
    if missing:
        sys.exit("C1's results are missing (run c1_measure.py first): " + ", ".join(missing))

    norms, counts, gpus = {}, {}, set()
    for side, dirs in sides.items():
        stats = [read(f"{d}/stats_all.json") for d in dirs]
        cnts = [read(f"{d}/count_raw.json") for d in dirs]
        norms[side] = [s["clean"]["mean_norm"] for s in stats]
        counts[side] = [c["clean_mean"] for c in cnts]
        gpus |= {x.get("gpu") for x in stats + cnts}

    curve = calibration.read_p5_curve(a.p5)
    result = calibration.calibrate(curve, norms["eps003"], norms["eps0"], counts["eps003"], counts["eps0"])
    summary = {"stage": STAGE, "inputs": "clean", "condition": "raw",
               "models": sides, "norms_clean": norms, "counts_clean": counts, "p5_curve": curve,
               "p5_source": str(a.p5.relative_to(ROOT)) if a.p5.is_relative_to(ROOT) else str(a.p5),
               "gpus": sorted(g for g in gpus if g), **result}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "c3_calibration.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")

    p = result["prediction"]

    def row(label, values):
        return f"| {label} | " + " | ".join(f"{v:.4f}" for v in values) + f" | {sum(values) / len(values):.4f} |"
    lines = ["# Week 4 C3: calibration (layer4.1, clean inputs)", "",
             "| | run 0 | run 1 | run 2 | mean |", "| --- | --- | --- | --- | --- |",
             row("mean norm, epsilon = 0", norms["eps0"]), row("mean norm, epsilon = 0.03", norms["eps003"]),
             row("clean count (raw), epsilon = 0", counts["eps0"]),
             row("clean count (raw), epsilon = 0.03", counts["eps003"]), "",
             (f"- Norm ratio (epsilon = 0.03 over 0): **{result['ratio']:.4f}**; P5's grid "
              f"{', '.join(f'{c:g}' for c in p['grid'])}"),
             f"- Observed change in the clean count: **{result['observed_change']:+.4f}**"]
    if p["inside_grid"]:
        rule = result["rule"]
        lines += [f"- P5's curve at the ratio: {p['predicted_count']:.4f} (at c = 1: {p['curve_at_1']:.4f})",
                  (f"- Predicted change from scale alone: **{p['predicted_change']:+.4f}** "
                   f"({100 * p['predicted_relative_change']:+.1f}%)"),
                  f"- Predicted / observed: **{rule['fraction']:.4f}** (threshold {rule['threshold']})",
                  "", f"**Rule:** {rule['conclusion']}."]
    else:
        lines += ["", f"**{p['action']}.** No rule is applied until P5 covers the ratio."]
    lines += ["", f"GPU: {', '.join(summary['gpus']) or 'not recorded'}. {result['version']}."]
    (a.out / "c3_calibration.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
