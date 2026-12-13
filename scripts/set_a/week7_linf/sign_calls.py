"""Week 7 Z3: the registered rule for a sign difference between model series, applied (docs/prereg.md, December 5, 2026,
week 6 A3).

Two comparisons, each between two series of MadryLab's released ImageNet models at the deepest stage, clean inputs:
  * capacity: ResNet-18 l2 against ResNet-50 l2 (epsilon 0, 1, 3, 5);
  * perturbation model: ResNet-18 l-inf (epsilon 0, 1, 4, 8 in units of 1/255) against ResNet-18 l2.
Measures: the count, raw (P) against the global rescale (G); the TopK error at k = 16, standardized (P) against the
global rescale (G). Each series' response is the least-squares slope across epsilon of its values normalized by its own
epsilon = 0 model, with the 95 percent t interval on two degrees of freedom, as each series' committed result records it.

For each pair, measure and condition:
  * a series' sign is supported positive if its whole interval lies above zero, supported negative if below, and
    unresolved otherwise;
  * the call is "opposite" if both are supported on opposite sides, "matching" if both are supported on the same side,
    and "unresolved" if either interval includes zero (not evidence that the signs are equal).
All eight calls are reported with their intervals. They are separate directional descriptions, not tests of the
difference between slopes, not equivalence tests, and not a familywise guarantee. Raw slope magnitudes are not compared
across series.

Inputs (committed files):
  scripts/set_a/week3_c6/set_a_c6_resnet50.json        ResNet-50 l2 (#54)
  scripts/set_a/week5_resnet18/outcome.json           ResNet-18 l2 (#78)
  scripts/set_a/week7_linf/set_a_c6_resnet18_linf.json ResNet-18 l-inf (week 7 Z2, set_a_measure.py --report)
From the repository root (no GPU, no token):
  uv run --with numpy python scripts/set_a/week7_linf/sign_calls.py
Writes sign_calls.json and .md beside this script. Exits 1 if an input is missing or malformed.
"""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SERIES = {
    "resnet50_l2": ("ResNet-50 ℓ2", "scripts/set_a/week3_c6/set_a_c6_resnet50.json", [0, 1, 3, 5]),
    "resnet18_l2": ("ResNet-18 ℓ2", "scripts/set_a/week5_resnet18/outcome.json", [0, 1, 3, 5]),
    "resnet18_linf": ("ResNet-18 ℓ∞", "scripts/set_a/week7_linf/set_a_c6_resnet18_linf.json", [0, 1, 4, 8]),
}
PAIRS = (("capacity", "resnet18_l2", "resnet50_l2"), ("perturbation model", "resnet18_linf", "resnet18_l2"))
MEASURES = {"count": ("count_raw", "count_rescale"), "topk": ("topk_standardize_k16", "topk_rescale_k16")}
CONDITIONS = (("P", "r_p"), ("G", "r_g"))


def interval_problem(iv) -> str | None:
    """None if iv is a well-formed interval: finite numbers (not booleans) with low <= estimate <= high."""
    if not isinstance(iv, dict):
        return "has no interval"
    vals = [iv.get(x) for x in ("estimate", "low", "high")]
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
        return "has no interval"
    if not all(math.isfinite(v) for v in vals):
        return "has a nonfinite interval"
    est, low, high = vals
    if not low <= est <= high:
        return f"has a malformed interval (low {low}, estimate {est}, high {high})"
    return None


def sign(iv: dict) -> str:
    if iv["low"] > 0:
        return "positive"
    if iv["high"] < 0:
        return "negative"
    return "unresolved"


def call(a: str, b: str) -> str:
    if "unresolved" in (a, b):
        return "unresolved"
    return "matching" if a == b else "opposite"


def load(root: Path) -> tuple[dict, list[str]]:
    series, problems = {}, []
    for key, (label, rel, eps) in SERIES.items():
        path = root / rel
        if not path.exists():
            problems.append(f"{rel} is missing")
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if list(data.get("epsilons", [])) != eps:
            problems.append(f"{rel}: epsilons {data.get('epsilons')}, expected {eps}")
        for m, (p, g) in MEASURES.items():
            o = (data.get("outcomes") or {}).get(m) or {}
            if (o.get("p"), o.get("g")) != (p, g):
                problems.append(f"{rel}: {m} compares {o.get('p')} with {o.get('g')}, expected {p} with {g}")
            for _, k in CONDITIONS:
                problem = interval_problem(o.get(k))
                if problem:
                    problems.append(f"{rel}: {m} {k} {problem}")
        # hashed with line endings normalized to LF, so a Windows (CRLF) checkout records the same hash as any other
        lf = path.read_bytes().replace(b"\r\n", b"\n")
        series[key] = {"label": label, "file": rel, "sha256": hashlib.sha256(lf).hexdigest(),
                       "epsilons": eps, "outcomes": data.get("outcomes")}
    return series, problems


def calls(series: dict) -> list[dict]:
    out = []
    for name, a, b in PAIRS:
        for m in MEASURES:
            for cond, k in CONDITIONS:
                ia, ib = series[a]["outcomes"][m][k], series[b]["outcomes"][m][k]
                sa, sb = sign(ia), sign(ib)
                out.append({"comparison": name, "measure": m, "condition": cond,
                            "series": [{"series": a, "interval": {x: ia[x] for x in ("estimate", "low", "high")},
                                        "sign": sa},
                                       {"series": b, "interval": {x: ib[x] for x in ("estimate", "low", "high")},
                                        "sign": sb}],
                            "call": call(sa, sb)})
    return out


def markdown(result: dict) -> str:
    def iv(x):
        i = x["interval"]
        return f"{i['estimate']:+.4f} [{i['low']:+.4f}, {i['high']:+.4f}] ({x['sign']})"
    labels = {k: v[0] for k, v in SERIES.items()}
    lines = ["# Week 7 Z3: the sign calls between model series (docs/prereg.md, December 5, 2026)", "",
             ("Slope across ε of each series' values normalized by its own ε = 0 model, 95% t interval (2 df). "
              "P: count raw, TopK standardized (k = 16); G: the global rescale. A sign is supported only if its whole "
              "interval excludes zero; a call is unresolved if either interval includes zero, which is not evidence "
              "that the signs are equal. Raw slopes are not compared across series (their ε have different units)."),
             "",
             "| comparison | measure | condition | series A | series B | call |", "| --- | --- | --- | --- | --- | --- |"]
    for c in result["calls"]:
        a, b = c["series"]
        lines.append(f"| {c['comparison']} | {c['measure']} | {c['condition']} | {labels[a['series']]}: {iv(a)} | "
                     f"{labels[b['series']]}: {iv(b)} | **{c['call']}** |")
    counts = {k: sum(c["call"] == k for c in result["calls"]) for k in ("opposite", "matching", "unresolved")}
    lines += ["", (f"{counts['opposite']} opposite, {counts['matching']} matching, {counts['unresolved']} "
                   "unresolved, of 8. Separate directional descriptions: not tests of the difference between slopes, "
                   "not equivalence tests, and not a familywise 95 percent guarantee."), "",
              "Inputs: " + "; ".join(f"`{s['file']}` (sha256 {s['sha256'][:12]})" for s in result["series"].values())
              + "."]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--out-dir", type=Path, default=HERE)
    a = ap.parse_args()
    series, problems = load(a.root)
    if problems:
        print("inputs failed their checks:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 1
    result = {"task": "week 7 Z3, sign calls", "rule": "docs/prereg.md, December 5, 2026 (week 6 A3)",
              "series": {k: {x: v[x] for x in ("label", "file", "sha256", "epsilons")} for k, v in series.items()},
              "calls": calls(series)}
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "sign_calls.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    md = markdown(result)
    (a.out_dir / "sign_calls.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
