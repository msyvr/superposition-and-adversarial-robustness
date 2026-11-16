"""Week 5 B3: set (c)'s comparison. decision.py on the six models' committed values.

Written by team iuha (Track B). Reads set_c_values.csv and set_c_rescale.json (set_c_measure.py --report), no GPU and
no token, and writes set_c_outcomes.json and .md beside them.

  * The decision rule (decision.set_c_outcome, docs/prereg.md, November 10): the count, raw (P) against the global
    rescale (G), reported without an outcome; the TopK error at k = 16, standardized (P) against the global rescale
    (G), with its published sign mapped to lower for the robust-data models. Each value is normalized by the
    non-robust group's mean; R_P, R_G and Delta are robust minus non-robust, with Welch t intervals across the three
    seeds per group. The clean tensor fills the count's adversarial slot, so its adversarial-input norm ratio is
    computed from the same norms as the clean one.
  * The week plan's table: robust against non-robust per measure and condition, on the values as measured, each with
    Welch's interval (decision.welch_interval): the count and the comparison statistic in the three conditions, and
    the TopK error at k = 8, 16 and 32 in its two.

If the rule's uncovered combination arises (decision.UncoveredOutcome), the three intervals are written with the
outcome "uncovered", to be posted with the values, as the rule says.

  uv run python scripts/set_c/week5_b3/set_c_outcomes.py
"""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
from iuha import decision  # the rule, as merged

GROUPS = decision.SET_C_GROUPS
DECISION_PY = "src/iuha/decision.py"
DECISION_MERGE = "03b4077"              # decision.py's set (c) merge (#63), recorded in docs/prereg.md
TOPK_K = 16                             # the registered k
RULE = {"count": ("count", "raw", "rescale"), "topk": (f"topk_k{TOPK_K}", "standardize", "rescale")}
TABLE = (("count", ("raw", "rescale", "standardize")), ("comparison", ("raw", "rescale", "standardize")),
         ("topk_k8", ("standardize", "rescale")), ("topk_k16", ("standardize", "rescale")),
         ("topk_k32", ("standardize", "rescale")))
UNCOVERED = "uncovered"


def read_values(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def by_group(rows: list[dict], column: str, condition: str) -> dict:
    """{group: [run 0's value, run 1's, run 2's]} of one column in one condition."""
    out = {}
    for group in GROUPS:
        chosen = sorted((r for r in rows if r["group"] == group and r["condition"] == condition),
                        key=lambda r: int(r["run"]))
        if [int(r["run"]) for r in chosen] != [0, 1, 2] or any(r[column] == "" for r in chosen):
            raise ValueError(f"{column} in {condition}: the {group} group needs runs 0, 1 and 2")
        out[group] = [float(r[column]) for r in chosen]
    return out


def norms(models: list[dict]) -> dict:
    """{group: the three models' mean clean activation norms, in run order}."""
    out = {group: [m["mean_norm_clean"] for m in sorted(models, key=lambda m: m["run"]) if m["group"] == group]
           for group in GROUPS}
    if any(len(v) != 3 for v in out.values()):
        raise ValueError("set_c_rescale.json needs three models per group")
    return out


def uncovered(p: dict, g: dict) -> dict:
    """The three intervals when the rule covers no outcome, computed as decision.set_c_outcome computes them."""
    def normalized(values):
        mean = sum(values["non_robust"]) / len(values["non_robust"])
        return {group: [v / mean for v in vs] for group, vs in values.items()}
    p, g = normalized(p), normalized(g)
    diff = {group: [a - b for a, b in zip(p[group], g[group], strict=True)] for group in GROUPS}
    return {"r_p": asdict(decision.welch_interval(p["robust"], p["non_robust"])),
            "r_g": asdict(decision.welch_interval(g["robust"], g["non_robust"])),
            "delta": asdict(decision.welch_interval(diff["robust"], diff["non_robust"])),
            "outcome": UNCOVERED, "share": None}


def rule(rows: list[dict], clean_norms: dict) -> dict:
    """The decision rule's result per measure, with the per-model values it read."""
    out = {}
    for measure, (column, p_condition, g_condition) in RULE.items():
        p, g = by_group(rows, column, p_condition), by_group(rows, column, g_condition)
        adversarial = clean_norms if measure == "count" else None
        try:
            result = asdict(decision.set_c_outcome(measure, p, g, clean_norms, adversarial))
        except decision.UncoveredOutcome:
            ratio = decision.set_c_outcome("count", p, g, clean_norms, adversarial)
            result = {**uncovered(p, g), "norm_ratio": ratio.norm_ratio,
                      "norm_ratio_adversarial": ratio.norm_ratio_adversarial, "models": ratio.models}
        out[measure] = {"p_condition": p_condition, "g_condition": g_condition, "column": column,
                        "published_sign": decision.SET_C_PUBLISHED_SIGN[measure], "p_values": p, "g_values": g,
                        **result}
    return out


def table(rows: list[dict]) -> list[dict]:
    """Robust against non-robust per measure and condition, on the values as measured."""
    out = []
    for column, conditions in TABLE:
        for condition in conditions:
            v = by_group(rows, column, condition)
            out.append({"measure": column, "condition": condition,
                        "robust_mean": sum(v["robust"]) / 3, "non_robust_mean": sum(v["non_robust"]) / 3,
                        "robust": v["robust"], "non_robust": v["non_robust"],
                        "robust_minus_non_robust": asdict(decision.welch_interval(v["robust"], v["non_robust"]))})
    return out


def source_sha256(data: bytes) -> str:
    """SHA-256 of a source file with its line endings normalized to LF, so a checkout that converts them to CRLF
    (Git on Windows) hashes as the committed blob does."""
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def decision_provenance() -> dict:
    """decision.py's hash (line endings normalized), and whether it is the version merged in #63."""
    sha = source_sha256((ROOT / DECISION_PY).read_bytes())
    merged = subprocess.run(["git", "-C", str(ROOT), "show", f"{DECISION_MERGE}:{DECISION_PY}"],
                            capture_output=True, check=False)
    same = merged.returncode == 0 and source_sha256(merged.stdout) == sha
    return {"path": DECISION_PY, "sha256": sha, "sha256_of": "the source with line endings normalized to LF",
            "merge_commit": DECISION_MERGE, "same_as_merge": same}


def interval(i: dict, digits: int = 4) -> str:
    return f"{i['estimate']:+.{digits}f} [{i['low']:+.{digits}f}, {i['high']:+.{digits}f}]"


def markdown(result: dict) -> str:
    lines = ["# Week 5 B3: set (c), robust against non-robust training data (layer4.1)", "",
             "## The decision rule", "",
             ("Each value is divided by the non-robust group's mean. R_P, R_G and Δ are robust minus non-robust, with "
              "Welch 95 percent t intervals across the three seeds per group."), "",
             "| Measure | P | G | R_P | R_G | Δ | Norm ratio | Outcome |", "| --- " * 8 + "|"]
    for measure, r in result["rule"].items():
        outcome = r["outcome"] or "none (no published sign on set (c))"
        if r["share"] is not None:
            outcome += f", share {r['share']:.2f}"
        lines.append(f"| {measure} | {r['p_condition']} | {r['g_condition']} | {interval(r['r_p'])} | "
                     f"{interval(r['r_g'])} | {interval(r['delta'])} | {r['norm_ratio']:.4f} | {outcome} |")
    lines += ["", "## Per measure and condition, as measured", "",
              "| Measure | Condition | Robust (mean) | Non-robust (mean) | Robust − non-robust |",
              "| --- " * 5 + "|"]
    for t in result["table"]:
        digits = 4 if t["measure"].startswith("topk") else 2
        lines.append(f"| {t['measure']} | {t['condition']} | {t['robust_mean']:.{digits}f} | "
                     f"{t['non_robust_mean']:.{digits}f} | {interval(t['robust_minus_non_robust'], digits)} |")
    d = result["decision_py"]
    lines += ["", f"decision.py: SHA-256 `{d['sha256'][:12]}`, "
              + ("the version merged in" if d["same_as_merge"] else "NOT the version merged in")
              + f" #63 (`{d['merge_commit']}`)."]
    return "\n".join(lines) + "\n"


def compute(values: Path, rescale: Path) -> dict:
    rows = read_values(values)
    clean_norms = norms(json.loads(rescale.read_text(encoding="utf-8"))["models"])
    return {"rule": rule(rows, clean_norms), "table": table(rows), "clean_norms": clean_norms,
            "decision_py": decision_provenance(), "inputs": [values.name, rescale.name]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=HERE, help="where set_c_values.csv and set_c_rescale.json are")
    a = ap.parse_args()
    result = compute(a.dir / "set_c_values.csv", a.dir / "set_c_rescale.json")
    (a.dir / "set_c_outcomes.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    text = markdown(result)
    (a.dir / "set_c_outcomes.md").write_text(text, encoding="utf-8")
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
