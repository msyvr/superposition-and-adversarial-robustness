"""Week 10 M: the TopK late-decline check on the CIFAR-10 ResNet-50 series, before its TopK reading.

The December 22 section (#113) runs the December 5 check on this series: refit the epsilon = 0 and epsilon = 1.0
models for 150 epochs only if both hold:
  (1) their k = 16 fits' declines over epochs 41 to 50 differ by more than the seed spread, and
  (2) the direction of that difference could move R_P's or R_G's interval across zero.
Otherwise the diagnostic and the reason are recorded.

The quantities and the direction rule are week 7 Z3's (scripts/set_a/week7_linf/linf_late_decline.py), whose functions
are reused: the decline is (loss at epoch 41 - loss at epoch 50) / loss at epoch 41; the seed spread is the mean over
the four models of |decline at seed 1001 - decline at seed 1002|. Each condition is judged with its own interval (R_P
for standardize, R_G for rescale), computed as measure.py --report computes it.

Reads the series' records from Hugging Face (set_a_c6/cifar10_resnet50/), written by measure.py; no GPU, nothing is
fitted or written to the Hub. HF_TOKEN set. From the repository root:
  python scripts/set_a/week10_m_cifar10_resnet50/late_decline.py
Writes late_decline.json and .md beside this script.
"""

import argparse
import importlib.util
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "set_a" / "week3_c6"))
sys.path.insert(0, str(ROOT / "src"))


def _module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


linf = _module("week7_linf_late_decline", ROOT / "scripts" / "set_a" / "week7_linf" / "linf_late_decline.py")
m = _module("week10_m_measure", HERE / "measure.py")

LABELS = m.LABELS
CONDITIONS = {"standardize": "r_p", "rescale": "r_g"}
SEEDS, K, FIRST, LAST = linf.SEEDS, linf.K, linf.FIRST, linf.LAST


def intervals(records: dict) -> dict:
    """R_P and R_G at k = 16, as measure.py --report computes them."""
    from iuha import decision
    eps = [float(e) for e in LABELS]
    out = {}
    for cond, key in CONDITIONS.items():
        values = decision.normalize([records[e][cond]["error"][str(K)] for e in LABELS], eps)
        out[key] = vars(decision.slope_interval(eps, values))
    return out


def condition_check(records: dict, condition: str, interval: dict) -> dict:
    declines = {e: {s: linf.late_decline(c) for s, c in linf.k16_curves(records[e][condition]).items()}
                for e in LABELS}
    means = {e: statistics.mean(d.values()) for e, d in declines.items()}
    spreads = {e: abs(d[SEEDS[0]] - d[SEEDS[1]]) for e, d in declines.items()}
    spread = statistics.mean(spreads.values())
    nonpositive = [f"{e}/{s}" for e, d in declines.items() for s, v in d.items() if v <= 0]
    endpoint = means[LABELS[0]] - means[LABELS[-1]]
    exceeds = abs(endpoint) > spread
    could = linf.direction_could_cross(endpoint, interval["low"], interval["high"])
    return {"condition": condition, "k": K, "epochs": [FIRST, LAST],
            "declines": {e: {"seeds": {str(s): v for s, v in d.items()}, "mean": means[e]} for e, d in declines.items()},
            "seed_spread_mean": spread, "seed_spread_max": max(spreads.values()),
            "endpoint_difference": endpoint, "endpoint_over_seed_spread": abs(endpoint) / spread if spread else None,
            "exceeds_seed_spread": exceeds,
            "interval": {"which": CONDITIONS[condition], "estimate": interval["estimate"], "low": interval["low"],
                         "high": interval["high"]},
            "nonpositive_declines": nonpositive,
            "longer_training_moves_slope": "up" if endpoint > 0 else "down" if endpoint < 0 else "nowhere",
            "direction_could_cross_zero": could, "refit": exceeds and could}


def run(read) -> dict:
    records = {e: {"stats": read(f"{m.result_dir(e)}/stats.json"),
                   **{c: read(f"{m.result_dir(e)}/topk_{c}.json") for c in CONDITIONS}} for e in LABELS}
    for e in LABELS:
        st = records[e]["stats"]
        if st["gpu"] != m.GPU or st["torch"] != m.TORCH:
            raise ValueError(f"eps {e} was measured on {st['gpu']}, torch {st['torch']}: not the registered platform")
    iv = intervals(records)
    checks = [condition_check(records, c, iv[key]) for c, key in CONDITIONS.items()]
    refit = any(c["refit"] for c in checks)
    reasons = []
    for c in checks:
        if not c["exceeds_seed_spread"]:
            reasons.append(f"{c['condition']}: the endpoint declines differ by no more than the seed spread")
        elif not c["direction_could_cross_zero"]:
            reasons.append(f"{c['condition']}: by the direction of the late decline, longer training would move the "
                           f"slope {c['longer_training_moves_slope']}, away from zero, since "
                           f"{c['interval']['which']}'s interval lies "
                           f"{'above' if c['longer_training_moves_slope'] == 'up' else 'below'} zero")
        else:
            reasons.append(f"{c['condition']}: the declines differ by more than the seed spread and the direction "
                           "could move the interval across zero")
        if c["nonpositive_declines"]:
            reasons.append(f"{c['condition']}: fits whose loss did not fall over epochs {FIRST} to {LAST} "
                           f"(ε/seed): {', '.join(c['nonpositive_declines'])}")
    verdict = (("Both conditions of the rule hold: refit ε = 0 and ε = 1.0 for 150 epochs (both conditions, seeds "
                "1001 and 1002, k = 16) before the TopK reading. " if refit else
                "No refit: the diagnostic and the reason are recorded. ") + "; ".join(reasons)
               + ". The direction is a diagnostic judgment from the late decline, not a bound on what longer training "
               "would give.")
    return {"task": "week 10 M, late-decline check", "series": m.SERIES, "stage": m.STAGE, "epsilons_l2": list(LABELS),
            "k": K, "epochs": [FIRST, LAST], "rule": f"{m.SECTION}, using the December 5 check", "checks": checks,
            "refit_needed": refit, "verdict": verdict}


def markdown(result: dict) -> str:
    lines = ["# Week 10 M: the CIFAR-10 ResNet-50 series' TopK late decline (k = 16, epochs 41 to 50)", "",
             ("Relative decline of each fit's training loss from epoch 41 to 50; each ε's mean over seeds 1001 and "
              "1002. Rule (docs/prereg.md, December 22, using the December 5 check): refit ε = 0 and ε = 1.0 for 150 "
              "epochs only if their declines differ by more than the seed spread and the direction could move the "
              "interval across zero."), "",
             ("| condition | ε = 0 | ε = 0.25 | ε = 0.5 | ε = 1.0 | seed spread, mean (max) | ε 0 − ε 1.0 | "
              "/ seed spread | interval | longer training moves slope | could cross zero | refit |"),
             "| --- " * 12 + "|"]
    for c in result["checks"]:
        d = [f"{c['declines'][e]['mean']:.4f}" for e in LABELS]
        iv = c["interval"]
        ratio = "n/a" if c["endpoint_over_seed_spread"] is None else f"{c['endpoint_over_seed_spread']:.1f}"
        lines.append(f"| {c['condition']} | {' | '.join(d)} | {c['seed_spread_mean']:.4f} ({c['seed_spread_max']:.4f}) | "
                     f"{c['endpoint_difference']:+.4f} | {ratio} | {iv['which']} {iv['estimate']:+.4f} "
                     f"[{iv['low']:+.4f}, {iv['high']:+.4f}] | {c['longer_training_moves_slope']} | "
                     f"{'yes' if c['direction_could_cross_zero'] else 'no'} | {'yes' if c['refit'] else 'no'} |")
    lines += ["", f"**Verdict:** {result['verdict']}", ""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=HERE)
    ap.add_argument("--work", type=Path, default=Path.home() / "set_a_work")
    a = ap.parse_args()
    import set_a_measure as sam
    hub = sam.Hub(sam.base.hf_token(), a.work)
    result = run(hub.read_json)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "late_decline.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    md = markdown(result)
    (a.out_dir / "late_decline.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
