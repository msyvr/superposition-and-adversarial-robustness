"""Week 5 C3, part 2: the TopK late-decline check on set (a)'s earlier stages, before each stage's TopK reading.

docs/prereg.md, December 15, 2026 (#105): "The TopK late-decline check, as the December 5 section restates it, is
applied to each stage's fits before its TopK reading." This is week 7 Z3's check (scripts/set_a/week7_linf/
linf_late_decline.py, #96) unchanged, applied to the four l2 ResNet-50s at one stage, on the 490,000-row sample.


The December 5 dated section (week 6 A3) restates week 4 B2's check: refit the series' lowest and highest epsilon for
150 epochs only if both hold:
  (1) their k = 16 fits' declines over epochs 41 to 50 differ by more than the seed spread, and
  (2) the direction of that difference could move R_P's or R_G's interval across zero.
Otherwise the diagnostic and the reason are recorded.

The decline is #52's quantity: each fit's (loss at epoch 41 - loss at epoch 50) / loss at epoch 41. The seed spread is
#52's and week 5 B2's: per model, |decline at seed 1001 - decline at seed 1002|; (1) uses its mean over the four
models, and the largest is reported beside it.

(2) is read from the direction of the endpoint difference. If the epsilon = 0 fits decline more, they are the furthest
from converged; longer training would lower the epsilon = 0 error most, raise every value normalized by it, and move the
slope up, so the interval could cross zero only if part of it lies below zero. If the largest epsilon declines more,
the slope moves down, and it could cross only if part of the interval lies above zero. Each condition is judged with
its own interval (R_P for standardize, R_G for rescale), computed exactly as decision.py computes it.

Reads the stage's TopK records from Hugging Face (algoverse-iua/week2-c1-checkpoints, set_a_c6/resnet50/eps_<e>/<stage>/
topk_<condition>_rows490000.json), written by set_a_measure.py --stage <stage> --topk-rows 490000; no GPU, nothing is
fitted or written to the Hub. HF_TOKEN set. From the repository root:
  uv run --with huggingface_hub --with scipy python scripts/set_a/week5_c3/stage_late_decline.py --stage layer3
Writes stage_late_decline_<stage>.json and .md beside this script.
"""

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "set_a" / "week3_c6"))
sys.path.insert(0, str(ROOT / "src"))

ARCH = "resnet50"
STAGES = ("layer3", "layer2", "layer1")
EPSILONS = (0, 1, 3, 5)                 # l2
ROWS = 490000                           # the registered sample (#105)
CONDITIONS = {"standardize": "r_p", "rescale": "r_g"}
SEEDS = (1001, 1002)
K = 16
FIRST, LAST = 41, 50


def late_decline(losses) -> float:
    return (losses[FIRST - 1] - losses[LAST - 1]) / losses[FIRST - 1]


def k16_curves(record: dict) -> dict:
    """{seed: the k = 16 fit's per-epoch losses}; exactly one fit per seed, all 50 epochs run."""
    curves = {}
    for f in record["fits"]:
        if f["k"] != K:
            continue
        losses = f["fit"]["epoch_losses"]
        if len(losses) < LAST or f["fit"]["epochs_run"] < LAST:
            raise ValueError(f"seed {f['seed']}: only {len(losses)} epochs recorded")
        window = losses[FIRST - 1:LAST]
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in window):
            raise ValueError(f"seed {f['seed']}: a nonfinite or non-numeric loss in epochs {FIRST} to {LAST}")
        if not window[0] > 0:
            raise ValueError(f"seed {f['seed']}: the epoch-{FIRST} loss is {window[0]}, not positive")
        if f["seed"] in curves:
            raise ValueError(f"two k = {K} fits at seed {f['seed']}")
        curves[f["seed"]] = losses
    if sorted(curves) != list(SEEDS):
        raise ValueError(f"k = {K} fits at seeds {sorted(curves)}, expected {list(SEEDS)}")
    return curves


def direction_could_cross(endpoint_difference: float, low: float, high: float) -> bool:
    """endpoint_difference = decline at epsilon 0 minus decline at the largest epsilon. Positive: longer training
    moves the normalized slope up, so it could cross zero only if the interval reaches below zero."""
    if endpoint_difference > 0:
        return low < 0
    if endpoint_difference < 0:
        return high > 0
    return False


def condition_check(records: dict, condition: str, interval: dict) -> dict:
    declines = {e: {s: late_decline(c) for s, c in k16_curves(records[e][condition]).items()} for e in EPSILONS}
    means = {e: statistics.mean(d.values()) for e, d in declines.items()}
    spreads = {e: abs(d[SEEDS[0]] - d[SEEDS[1]]) for e, d in declines.items()}
    spread = statistics.mean(spreads.values())
    nonpositive = [f"{e}/{s}" for e, d in declines.items() for s, v in d.items() if v <= 0]
    endpoint = means[EPSILONS[0]] - means[EPSILONS[-1]]
    exceeds = abs(endpoint) > spread
    could = direction_could_cross(endpoint, interval["low"], interval["high"])
    return {"condition": condition, "k": K, "epochs": [FIRST, LAST],
            "declines": {str(e): {"seeds": {str(s): v for s, v in d.items()}, "mean": means[e]}
                         for e, d in declines.items()},
            "seed_spread_mean": spread, "seed_spread_max": max(spreads.values()),
            "endpoint_difference": endpoint, "endpoint_over_seed_spread": abs(endpoint) / spread if spread else None,
            "exceeds_seed_spread": exceeds,
            "interval": {"which": CONDITIONS[condition], "estimate": interval["estimate"], "low": interval["low"],
                         "high": interval["high"]},
            "nonpositive_declines": nonpositive,
            "longer_training_moves_slope": "up" if endpoint > 0 else "down" if endpoint < 0 else "nowhere",
            "direction_could_cross_zero": could, "refit": exceeds and could}


def intervals(records: dict) -> dict:
    """R_P and R_G at k = 16, as set_a_measure.py --report computes them (decision.activation_outcome)."""
    from iuha import decision
    norms = [records[e]["stats"]["clean"]["mean_norm"] for e in EPSILONS]
    p = [records[e]["standardize"]["error"][str(K)] for e in EPSILONS]
    g = [records[e]["rescale"]["error"][str(K)] for e in EPSILONS]
    r = decision.activation_outcome(p, g, list(EPSILONS), decision.PUBLISHED_SIGN["topk"], norms)
    return {"r_p": vars(r.r_p), "r_g": vars(r.r_g)}


def markdown(result: dict) -> str:
    lines = [(f"# Week 5 C3, part 2: set (a)'s ResNet-50s at {result['stage']}, TopK late decline "
             f"(k = 16, epochs 41 to 50, {ROWS:,}-row sample)"), "",
             ("Relative decline of each fit's training loss from epoch 41 to 50; each ε's mean over seeds 1001 and "
              "1002. Rule (docs/prereg.md, December 5, 2026, applied by the December 15 section): refit ε = 0 and "
              "ε = 5 for 150 epochs only if their declines differ by more than the seed spread and the direction "
              "could move the interval across zero."), "",
             ("| condition | ε = 0 | ε = 1 | ε = 3 | ε = 5 | seed spread, mean (max) | ε 0 − ε 5 | "
              "/ seed spread | interval | longer training moves slope | could cross zero | refit |"),
             "| --- " * 12 + "|"]
    for c in result["checks"]:
        d = [f"{c['declines'][str(e)]['mean']:.4f}" for e in EPSILONS]
        iv = c["interval"]
        ratio = "n/a" if c["endpoint_over_seed_spread"] is None else f"{c['endpoint_over_seed_spread']:.1f}"
        lines.append(f"| {c['condition']} | {' | '.join(d)} | {c['seed_spread_mean']:.4f} ({c['seed_spread_max']:.4f}) | "
                     f"{c['endpoint_difference']:+.4f} | {ratio} | {iv['which']} {iv['estimate']:+.4f} "
                     f"[{iv['low']:+.4f}, {iv['high']:+.4f}] | {c['longer_training_moves_slope']} | "
                     f"{'yes' if c['direction_could_cross_zero'] else 'no'} | {'yes' if c['refit'] else 'no'} |")
    lines += ["", f"**Verdict:** {result['verdict']}", ""]
    return "\n".join(lines)


def run(read, stage: str) -> dict:
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}, got {stage!r}")
    records = {e: {"stats": read(f"set_a_c6/{ARCH}/eps_{e}/{stage}/stats.json"),
                   **{c: read(f"set_a_c6/{ARCH}/eps_{e}/{stage}/topk_{c}_rows{ROWS}.json") for c in CONDITIONS}}
               for e in EPSILONS}
    iv = intervals(records)
    checks = [condition_check(records, c, iv[key]) for c, key in CONDITIONS.items()]
    refit = any(c["refit"] for c in checks)
    reasons = []
    for c in checks:
        if not c["exceeds_seed_spread"]:
            reasons.append(f"{c['condition']}: the endpoint declines differ by no more than the seed spread")
        elif not c["direction_could_cross_zero"]:
            reasons.append(f"{c['condition']}: by the direction of the late decline, longer training would move the slope "
                           f"{c['longer_training_moves_slope']}, away from zero, since {c['interval']['which']}'s "
                           f"interval lies {'above' if c['longer_training_moves_slope'] == 'up' else 'below'} zero")
        else:
            reasons.append(f"{c['condition']}: the declines differ by more than the seed spread and the direction "
                           "could move the interval across zero")
        if c["nonpositive_declines"]:
            reasons.append(f"{c['condition']}: fits whose loss did not fall over epochs {FIRST} to {LAST} "
                           f"(ε/seed): {', '.join(c['nonpositive_declines'])}")
    verdict = ("Both conditions of the rule hold by direction: post the diagnostic before the TopK reading. Whether the "
               "shift could be large enough to reach zero is the owner's call, posted with its reason (as #78 and #82 "
               "were); if it could, refit ε = 0 and ε = 5 for 150 epochs. " if refit else
               "No refit: the diagnostic and the reason are recorded. ") + "; ".join(reasons) + (
               ". The direction is a diagnostic judgment from the late decline, not a bound on what longer training "
               "would give.")
    return {"task": "week 5 C3 part 2, late-decline check", "arch": ARCH, "norm": "l2", "stage": stage,
            "topk_rows": ROWS, "epsilons": list(EPSILONS), "k": K, "epochs": [FIRST, LAST],
            "rule": "docs/prereg.md, December 5, 2026 (week 6 A3), applied by the December 15, 2026 section (#105)",
            "checks": checks,
            "refit_needed": refit, "verdict": verdict}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=STAGES)
    ap.add_argument("--out-dir", type=Path, default=HERE)
    ap.add_argument("--work", type=Path, default=Path.home() / "set_a_work")
    a = ap.parse_args()
    import set_a_measure as sam
    hub = sam.Hub(sam.base.hf_token(), a.work)
    result = run(hub.read_json, a.stage)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / f"stage_late_decline_{a.stage}.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    md = markdown(result)
    (a.out_dir / f"stage_late_decline_{a.stage}.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())