"""Week 5 B2: run 3's ε = 0 and ε = 0.03 models refit for 150 epochs at k = 16, as the plan's rule asks.

Written by team iuha (Track B). X2's TopK fits decline late by ε at the size of set (b)'s (b2_x2_late_decline.md), so
the rule's refit follows: X2's lowest and highest ε, as week 4 B2 did for run 0. This is week 4's refit
(scripts/set_b/week4_b2/b2_topk_refit.py, imported: the same loader, fit and per-epoch scoring), with two changes:

  * the models are run 3's (training seed 45): the T4 ε = 0 model and the ε = 0.03 model;
  * the rescale's reference norm is the five-run one (week 5 C4's c1_rescale_t4x5_ref.json), which the five-run
    primary's G values use.

Each fit's epoch-50 error is compared with C4's (A100) as a platform check, from b2_x2_late_decline.json.

  HF_TOKEN=... uv run --with torchvision --with nnsight --with huggingface_hub \\
      python scripts/set_b/week5_b2/b2_x2_topk_refit.py --work <a folder outside the repository>

Writes b2_x2_topk_refit.json after each fit (a rerun skips finished fits), then b2_x2_topk_refit_summary.json and
b2_x2_topk_refit.md once all eight are done. About 15 minutes per fit on an M-series Mac.
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "set_b" / "week4_b2"))
import b2_topk_refit as refit
import b2_topk_refit_report as report

RUN = 3
LOW, HIGH = ("t4", 0.0, RUN), ("adversarial", 0.03, RUN)
REFERENCE_FILE = ROOT / "scripts" / "set_b" / "week5_c4" / "c1_rescale_t4x5_ref.json"
LATE_DECLINE_FILE = HERE / "b2_x2_late_decline.json"
OUT = HERE / "b2_x2_topk_refit.json"
WEEK4_SUMMARY = ROOT / "scripts" / "set_b" / "week4_b2" / "b2_topk_refit_summary.json"


def configure() -> None:
    """Point week 4's refit and report at run 3's two models."""
    refit.MODELS = [LOW, HIGH]
    report.LOW, report.HIGH = LOW, HIGH


def markdown(summary: dict, week4: dict) -> str:
    lines = [f"# Week 5 B2: run {RUN}'s ε = 0 and ε = 0.03 TopK fits at 150 epochs (k = 16)", "",
             ("The ε = 0.03 model's error over the ε = 0 model's (each the mean of seeds 1001 and 1002), at epoch 50 and "
             "at epoch 150, beside week 4's refit of run 0."), "",
             ("| Condition | ε = 0, epoch 50 | ε = 0.03, epoch 50 | Ratio at 50 | ε = 0, epoch 150 | "
             "ε = 0.03, epoch 150 | Ratio at 150 | Run 0 (week 4): ratio at 50 → 150 |"), "| --- " * 8 + "|"]
    for condition, body in summary["by_condition"].items():
        a, b = body["at"]["50"], body["at"]["150"]
        w = week4["by_condition"][condition]["at"]
        lines.append(f"| {condition} | {a['eps0']:.4f} | {a['eps003']:.4f} | {a['ratio']:.2f} | {b['eps0']:.4f} | "
                     f"{b['eps003']:.4f} | {b['ratio']:.2f} | {w['50']['ratio']:.2f} → {w['150']['ratio']:.2f} |")
    lines += ["", ("The ratio at other epochs (an asterisk marks an epoch at which one of the condition's fits is "
              "inside a dead-latent spike):"), "",
              "| Condition | " + " | ".join(str(e) for e in report.TRACK_EPOCHS) + " |",
              "| --- " * (1 + len(report.TRACK_EPOCHS)) + "|"]
    for condition, body in summary["by_condition"].items():
        cells = [f"{t['ratio']:.2f}{'*' if t['in_spike'] else ''}" for t in body["ratio_track"].values()]
        lines.append(f"| {condition} | " + " | ".join(cells) + " |")
    lines += ["", report.spike_paragraph(summary["spikes"]), "",
              "Platform check, each fit's epoch-50 error here against C4's (A100):", "",
              "| Fit | Here | C4 | Relative difference |", "| --- " * 4 + "|"]
    lines += [f"| `{r['fit']}` | {r['here_at_50']:.5f} | {r['c1_at_50']:.5f} | {r['relative_difference']:+.2%} |"
              for r in summary["platform_check"]]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--work", type=Path, required=True, help="for Bereska et al.'s code, CIFAR-10 and the models")
    parser.add_argument("--smoke", action="store_true", help="one fit, two epochs, written into --work")
    args = parser.parse_args()
    configure()
    args.work.mkdir(parents=True, exist_ok=True)
    hub = refit.c1_measure.Hub(refit.c1_measure.hf_token(), args.work)
    setb = refit.c1_measure.SetB(hub, args.work)
    device = refit.pick_device()
    setb.device = device  # SetB assumes CUDA; its load() uses this
    if setb.fingerprint != refit.C1_FINGERPRINT:
        sys.exit(f"image order {setb.fingerprint} is not C1's {refit.C1_FINGERPRINT}")
    reference = json.loads(REFERENCE_FILE.read_text(encoding="utf-8"))["reference_norms"][refit.STAGE]["clean"]
    out = args.work / "smoke.json" if args.smoke else OUT
    state = refit.run_fits(setb, device, reference, 2 if args.smoke else refit.EPOCHS, out, args.smoke)
    if args.smoke or len(state["fits"]) < 2 * len(refit.CONDITIONS) * len(refit.SEEDS):
        return 0
    summary = report.summarize(state, json.loads(LATE_DECLINE_FILE.read_text(encoding="utf-8")))
    (HERE / "b2_x2_topk_refit_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    text = markdown(summary, json.loads(WEEK4_SUMMARY.read_text(encoding="utf-8")))
    (HERE / "b2_x2_topk_refit.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
