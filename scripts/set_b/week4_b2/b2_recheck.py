"""Week 4 B2: the second check of the primary at three runs (C4, PR #43), T4 baseline.

Written by team iuha (Track B). Reruns decision.py on C's committed per-model values and confirms every number in
C4's primary file, scripts/set_b/week4_c4/c4_primary_t4_ref.json. C's files are read through git at pinned commits,
so the output names exactly what was checked, and the check runs from any clean checkout that has the commits:

  --c4-ref  C4's commit (default: #43's final head, as merged): c4_values_t4_ref.csv and c4_primary_t4_ref.json
  --c1-ref  C1's commit (default: #42's head): c1_values_t4_ref.csv, the copy that carries the TopK columns

Each number in C4's file is reached three ways:

  A  C4's own input file, c4_values_t4_ref.csv, through decision.activation_outcome (the recheck in C4's README);
  B  decision.py's inputs rebuilt from C1's values file, not through c4_primary.py (which reads C1's Hugging Face
     files), then decision.activation_outcome;
  C  route B's inputs, normalized here, with each slope and interval from scipy.stats.linregress rather than
     decision.slope_interval, and the outcome from decision.classify_activation.

The count's adversarial-input norm ratio, which C4 reports beside the clean-input one, and its per-model adversarial
norms go through the same three routes. A number in C4's file that no route reaches fails the recheck, so a field
C4 adds later cannot pass unchecked.

Route A must match C4's per-model numbers exactly (same floats, same code). Its slopes and interval ends may differ in
the last place or two (MAX_REL below): numpy's dot products go through the machine's BLAS, whose summation order is
the machine's. On November 7 this Mac (Accelerate) and C4's Colab run each landed within one unit in the last place of
the exact rational slope, neither always the closer. B and C are allowed float rounding too: C1's file and C4's norms
come from different writers, and C sums in another order.

C1's file is also checked for consistency: each model's count is the mean of its clean-input and adversarial-input
counts, each of those the mean of its two fits (printed to four places); the rescale's reference norm is the mean of the
three ε = 0 models' clean norms; and each model's scale is that reference over its own norm.

  git fetch origin pull/42/head pull/43/head
  uv run python scripts/set_b/week4_b2/b2_recheck.py

Writes b2_recheck_t4_ref.json and b2_recheck_t4_ref.md beside this script and exits 1 if any check fails. No GPU,
no network.
"""

import argparse
import csv
import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import stats

from iuha import decision

HERE = Path(__file__).resolve().parent
C4_REF = "ee29c7af1aadc9feff04ee9123407fb720372238"  # PR #43's final head, merged as 90ed4ef on November 8
C1_REF = "2281ce8a6bb44a6bfbe1070c283e8e7c087f8ce1"  # PR #42's head, approved by Monica
DECISION_MERGE = "8187f7e"  # decision.py's merge (#20), recorded in docs/prereg.md
C4_VALUES = "scripts/set_b/week4_c4/c4_values_t4_ref.csv"
C4_PRIMARY = "scripts/set_b/week4_c4/c4_primary_t4_ref.json"
C1_VALUES = "scripts/set_b/week4_c1/c1_values_t4_ref.csv"
DECISION_PY = "src/iuha/decision.py"
STAGE = "layer4.1"
REFERENCE = "t4"
# measure -> (P's condition, G's condition, C1's column)
MEASURES = {"count": ("raw", "rescale", "count"), "topk": ("standardize", "rescale", "topk_k16")}
MAX_REL = {"A": 1e-15, "B": 1e-12, "C": 1e-9}
PER_MODEL = ("epsilons", "p_values", "g_values", "p_normalized", "g_normalized")  # exact on route A
ADVERSARIAL_RATIO = ("count",)  # measures whose adversarial-input norm ratio C4 reports (week 4, B5)
FIT_PLACES = 5e-5  # C1's fit_counts column prints each fit to four places
CONSISTENCY_REL = 1e-12


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args])


def git_file(ref: str, path: str) -> tuple[str, dict]:
    """A file's text at a commit, with the commit and the file's SHA-256, so the output pins what it read."""
    commit = git("rev-parse", "--verify", f"{ref}^{{commit}}").decode().strip()
    blob = git("show", f"{commit}:{path}")
    return blob.decode("utf-8"), {"path": path, "commit": commit, "sha256": hashlib.sha256(blob).hexdigest()}


def decision_provenance() -> dict:
    head = git("rev-parse", f"HEAD:{DECISION_PY}").decode().strip()
    merged = git("rev-parse", f"{DECISION_MERGE}:{DECISION_PY}").decode().strip()
    dirty = git("status", "--porcelain", "--", DECISION_PY).decode().strip()
    return {"path": DECISION_PY, "head_commit": git("rev-parse", "HEAD").decode().strip(), "blob": head,
            "same_as_merge": head == merged, "merge_commit": DECISION_MERGE, "working_tree_clean": not dirty}


def rows_of(text: str) -> list[dict]:
    return list(csv.DictReader(io.StringIO(text)))


def inputs_from_c4(rows: list[dict], measure: str) -> dict:
    """Route A: decision.py's inputs as C4 committed them."""
    mine = [r for r in rows if r["measure"] == measure]
    adversarial = ({"adversarial_norms": [float(r["adversarial_mean_norm"]) for r in mine]}
                   if measure in ADVERSARIAL_RATIO else {})  # C4 fills the column for these measures only
    return {"models": [(r["group"], float(r["epsilon"]), int(r["run"])) for r in mine],
            "epsilons": [float(r["epsilon"]) for r in mine],
            "p_values": [float(r["p_value"]) for r in mine],
            "g_values": [float(r["g_value"]) for r in mine],
            "clean_norms": [float(r["clean_mean_norm"]) for r in mine], **adversarial}


def inputs_from_c1(rows: list[dict], measure: str) -> dict:
    """Route B: the same inputs rebuilt from C1's per-model values, ordered by ε, then run."""
    p_cond, g_cond, column = MEASURES[measure]
    cell = {(r["group"], float(r["epsilon"]), int(r["run"]), r["condition"]): r
            for r in rows if r["stage"] == STAGE and r["reference"] == REFERENCE}
    models = sorted({key[:3] for key in cell}, key=lambda m: (m[1], m[2]))
    return {"models": models,
            "epsilons": [m[1] for m in models],
            "p_values": [float(cell[(*m, p_cond)][column]) for m in models],
            "g_values": [float(cell[(*m, g_cond)][column]) for m in models],
            "clean_norms": [float(cell[(*m, p_cond)]["mean_norm_clean"]) for m in models],
            "adversarial_norms": [float(cell[(*m, p_cond)]["mean_norm_adversarial"]) for m in models]}


def interval_dict(interval: decision.Interval) -> dict:
    return {"estimate": interval.estimate, "low": interval.low, "high": interval.high, "df": interval.df}


def through_decision(inputs: dict, measure: str) -> dict:
    """Routes A and B: decision.activation_outcome, as the registered rule computes it."""
    sign = decision.PUBLISHED_SIGN[measure]
    eps = inputs["epsilons"]
    res = decision.activation_outcome(inputs["p_values"], inputs["g_values"], eps, sign, inputs["clean_norms"])
    out = {"published_sign": sign, "p_condition": MEASURES[measure][0], "g_condition": MEASURES[measure][1],
            "epsilons": eps, "p_values": inputs["p_values"], "g_values": inputs["g_values"],
            "p_normalized": list(decision.normalize(inputs["p_values"], eps)),
            "g_normalized": list(decision.normalize(inputs["g_values"], eps)),
            "r_p": interval_dict(res.r_p), "r_g": interval_dict(res.r_g), "delta": interval_dict(res.delta),
            "norm_ratio": res.norm_ratio, "outcome": res.outcome, "share": res.share, "models": res.models}
    if measure in ADVERSARIAL_RATIO:
        out |= {"norm_ratio_adversarial": decision.norm_ratio(inputs["adversarial_norms"], eps),
                "adversarial_mean_norms": list(inputs["adversarial_norms"])}
    return out


def linregress_interval(x: np.ndarray, y: np.ndarray) -> decision.Interval:
    fit = stats.linregress(x, y)
    df = x.size - 2
    half = float(stats.t.ppf(0.975, df)) * fit.stderr
    return decision.Interval(float(fit.slope), float(fit.slope - half), float(fit.slope + half), df)


def independent(inputs: dict, measure: str) -> dict:
    """Route C: normalization, norm ratio and slopes computed here, without decision.py's arithmetic."""
    sign = decision.PUBLISHED_SIGN[measure]
    eps = np.array(inputs["epsilons"])
    p, g, norms = (np.array(inputs[k]) for k in ("p_values", "g_values", "clean_norms"))
    pn, gn = p / p[eps == 0].mean(), g / g[eps == 0].mean()
    r_p, r_g, delta = linregress_interval(eps, pn), linregress_interval(eps, gn), linregress_interval(eps, pn - gn)
    outcome = decision.classify_activation(r_p, r_g, delta, sign)
    out = {"published_sign": sign, "p_condition": MEASURES[measure][0], "g_condition": MEASURES[measure][1],
            "epsilons": inputs["epsilons"], "p_values": inputs["p_values"],
            "g_values": inputs["g_values"], "p_normalized": pn.tolist(), "g_normalized": gn.tolist(),
            "r_p": interval_dict(r_p), "r_g": interval_dict(r_g), "delta": interval_dict(delta),
            "norm_ratio": float(norms[eps == eps.max()].mean() / norms[eps == 0].mean()), "outcome": outcome,
            "share": delta.estimate / r_p.estimate if outcome == decision.REMAINS else None, "models": int(eps.size)}
    if measure in ADVERSARIAL_RATIO:
        adv = np.array(inputs["adversarial_norms"])
        out |= {"norm_ratio_adversarial": float(adv[eps == eps.max()].mean() / adv[eps == 0].mean()),
                "adversarial_mean_norms": adv.tolist()}
    return out


def leaves(tree: dict, prefix: str = ""):
    for key, value in tree.items():
        if isinstance(value, dict):
            yield from leaves(value, f"{prefix}{key}.")
        else:
            yield f"{prefix}{key}", value


def field_difference(want, got) -> float:
    """The largest relative difference between two numbers or lists of numbers; 0 or inf for anything else."""
    if want is None or got is None or isinstance(want, str) or isinstance(got, str):
        return 0.0 if want == got else float("inf")
    a, b = np.atleast_1d(np.asarray(want, dtype=float)), np.atleast_1d(np.asarray(got, dtype=float))
    if a.shape != b.shape:
        return float("inf")
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(a), np.finfo(float).tiny)))


def is_number(value) -> bool:
    """A number, or a non-empty list of numbers; not text, None, or a flag."""
    if isinstance(value, list):
        return bool(value) and all(is_number(v) for v in value)
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def unreached(expected: dict, got: dict) -> list[str]:
    """The numbers in C4's file that a route's output does not hold, so nothing compares them."""
    reached = dict(leaves(got))
    return sorted(field for field, value in leaves(expected) if is_number(value) and field not in reached)


def compare(expected: dict, got: dict) -> dict:
    """Every number in `got`, against C4's value for it: per field, the largest relative difference."""
    want = dict(leaves(expected))
    return {field: field_difference(want.get(field), value) for field, value in leaves(got)}


def c1_consistency(rows: list[dict]) -> list[dict]:
    """C1's values file against itself: the count's averages, and the global rescale's reference and scales."""
    mine = [r for r in rows if r["stage"] == STAGE and r["reference"] == REFERENCE]
    checks = []
    for r in mine:
        fits = [float(f) for f in r["fit_counts"].split("/")]
        clean, adv, count = float(r["count_clean"]), float(r["count_adversarial"]), float(r["count"])
        checks.append({"check": "count = mean(clean, adversarial)", "row": f"{r['epsilon']}/{r['run']}/{r['condition']}",
                       "difference": abs(count - (clean + adv) / 2) / count, "limit": CONSISTENCY_REL})
        checks.append({"check": "clean and adversarial = mean of their two fits",
                       "row": f"{r['epsilon']}/{r['run']}/{r['condition']}",
                       "difference": max(abs(np.mean(fits[:2]) - clean), abs(np.mean(fits[2:]) - adv)),
                       "limit": FIT_PLACES})
    zero = {(r["run"]): float(r["mean_norm_clean"]) for r in mine if float(r["epsilon"]) == 0}
    reference = float(np.mean(list(zero.values())))
    for r in mine:
        stated = float(r["reference_norm_clean"])
        scale = reference / float(r["mean_norm_clean"])
        checks.append({"check": "reference norm = mean of the ε = 0 clean norms; scale = reference / norm",
                       "row": f"{r['epsilon']}/{r['run']}/{r['condition']}",
                       "difference": max(abs(stated - reference) / reference,
                                         abs(float(r["scale_clean"]) - scale) / scale),
                       "limit": CONSISTENCY_REL})
    return checks


def recheck(c4_rows: list[dict], c4_primary: dict, c1_rows: list[dict]) -> dict:
    """Every route against C4's file, per measure, with the model lists and the file's top-level numbers."""
    measures = {}
    for measure in MEASURES:
        expected = c4_primary["measures"][measure]
        a_in, b_in = inputs_from_c4(c4_rows, measure), inputs_from_c1(c1_rows, measure)
        file_models = [(m["group"], m["epsilon"], m["run"]) for m in c4_primary["models"]]
        outputs = {"A": through_decision(a_in, measure), "B": through_decision(b_in, measure),
                   "C": independent(b_in, measure)}
        routes = {route: compare(expected, out) for route, out in outputs.items()}
        measures[measure] = {
            "routes": routes,
            "unreached": sorted(set().union(*(unreached(expected, out) for out in outputs.values()))),
            "models_match": a_in["models"] == file_models and b_in["models"] == file_models,
            "clean_norms": {"A": field_difference(c4_primary["clean_mean_norms"], a_in["clean_norms"]),
                            "B": field_difference(c4_primary["clean_mean_norms"], b_in["clean_norms"])},
            "csv_normalized_vs_file": max(
                field_difference(expected["p_normalized"], [float(r["p_normalized"]) for r in c4_rows
                                                            if r["measure"] == measure]),
                field_difference(expected["g_normalized"], [float(r["g_normalized"]) for r in c4_rows
                                                            if r["measure"] == measure]))}
    return measures


def verdicts(measures: dict, consistency: list[dict], provenance: dict, level: float) -> dict:
    route_ok = {f"{m}.{route}": max(diffs.values()) <= MAX_REL[route]
                for m, body in measures.items() for route, diffs in body["routes"].items()}
    other = {f"{m}.models_match": body["models_match"] for m, body in measures.items()}
    other |= {f"{m}.A.per_model_exact": all(body["routes"]["A"][field] == 0.0 for field in PER_MODEL)
              for m, body in measures.items()}
    other |= {f"{m}.clean_norms.{route}": diff <= MAX_REL[route]
              for m, body in measures.items() for route, diff in body["clean_norms"].items()}
    other |= {f"{m}.csv_normalized_vs_file": body["csv_normalized_vs_file"] == 0.0 for m, body in measures.items()}
    other |= {f"{m}.every_number_reached": not body["unreached"] for m, body in measures.items()}
    other |= {"c1_consistency": all(c["difference"] <= c["limit"] for c in consistency),
              "decision_py_is_merged_version": provenance["same_as_merge"] and provenance["working_tree_clean"],
              "level": level == decision.LEVEL}
    checks = route_ok | other
    return {"checks": checks, "agree": all(checks.values())}


def fmt_interval(d: dict) -> str:
    return f"{d['estimate']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}]"


def markdown(result: dict, c4_primary: dict) -> str:
    """The report: C4's outcomes, whether every route agrees, and what was read."""
    word = "agree" if result["agree"] else "DIFFER"
    intro = ("decision.py rerun on C's committed per-model values (scripts/set_b/week4_b2/b2_recheck.py). "
             "Route A: C4's input file through decision.py. Route B: the inputs rebuilt from C1's values file, "
             "then decision.py. Route C: route B's inputs with the slopes from scipy.stats.linregress. "
             "Each cell is the largest relative difference from C4's file over every number in that measure.")
    lines = [f"# Week 4 B2: the primary at three runs, rechecked (T4 baseline): B2 and C4 {word}", "", intro, "",
             "| Measure | R_P | R_G | Δ | Norm ratio | Outcome (C4) | A | B | C |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for measure, body in result["measures"].items():
        r = c4_primary["measures"][measure]
        worst = {route: max(diffs.values()) for route, diffs in body["routes"].items()}
        lines.append(f"| {r['measure']} | {fmt_interval(r['r_p'])} | {fmt_interval(r['r_g'])} | "
                     f"{fmt_interval(r['delta'])} | {r['norm_ratio']:.4f} | {r['outcome']} | "
                     f"{worst['A']:.1e} | {worst['B']:.1e} | {worst['C']:.1e} |")
    failed = [name for name, ok in result["verdicts"]["checks"].items() if not ok]
    worst_c1 = max(c["difference"] / c["limit"] for c in result["c1_consistency"])
    total = len(result["verdicts"]["checks"])
    allowed = (f"Allowed: A exact per model and {MAX_REL['A']:.0e} for the slopes (the machine's BLAS sums in its "
               f"own order; see the script's docstring), B {MAX_REL['B']:.0e}, C {MAX_REL['C']:.0e}. "
               f"Checks passed: {total - len(failed)} of {total}"
               + (f"; failed: {', '.join(failed)}." if failed else "."))
    c1_line = (f"C1's file is consistent with itself ({len(result['c1_consistency'])} checks; the largest difference "
               f"is {worst_c1:.2f} of its limit).")
    adversarial = [f"The {c4_primary['measures'][m]['measure']}'s adversarial-input norm ratio: "
                   f"{c4_primary['measures'][m]['norm_ratio_adversarial']:.4f}, reached by routes A, B and C "
                   f"with its {len(c4_primary['measures'][m]['adversarial_mean_norms'])} per-model norms."
                   for m in ADVERSARIAL_RATIO if "norm_ratio_adversarial" in c4_primary["measures"][m]]
    lines += ["", *adversarial, *([""] if adversarial else []), allowed, c1_line, "", "**Read:**", ""]
    for item in result["inputs"]:
        lines.append(f"- `{item['path']}` at `{item['commit'][:7]}`, SHA-256 `{item['sha256'][:16]}…`")
    prov = result["decision_py"]
    lines.append(f"- `{prov['path']}` at `{prov['head_commit'][:7]}` (blob `{prov['blob'][:7]}`; same as its merge "
                 f"`{prov['merge_commit']}`: {prov['same_as_merge']}; working tree clean: {prov['working_tree_clean']})")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--c4-ref", default=C4_REF)
    parser.add_argument("--c1-ref", default=C1_REF)
    parser.add_argument("--out-dir", type=Path, default=HERE)
    args = parser.parse_args()
    try:
        c4_values, c4_values_id = git_file(args.c4_ref, C4_VALUES)
        c4_text, c4_primary_id = git_file(args.c4_ref, C4_PRIMARY)
        c1_values, c1_values_id = git_file(args.c1_ref, C1_VALUES)
    except subprocess.CalledProcessError as error:
        sys.exit(f"cannot read C's files ({error}); run: git fetch origin pull/42/head pull/43/head")
    c4_primary, c1_rows = json.loads(c4_text), rows_of(c1_values)
    provenance = decision_provenance()
    measures = recheck(rows_of(c4_values), c4_primary, c1_rows)
    consistency = c1_consistency(c1_rows)
    result = {"task": "B2", "week": 4, "stage": STAGE, "reference": REFERENCE,
              "inputs": [c4_values_id, c4_primary_id, c1_values_id], "decision_py": provenance,
              "max_relative_difference_allowed": MAX_REL, "measures": measures, "c1_consistency": consistency,
              "verdicts": verdicts(measures, consistency, provenance, c4_primary["level"])}
    result["agree"] = result["verdicts"]["agree"]
    (args.out_dir / "b2_recheck_t4_ref.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    report = markdown(result, c4_primary)
    (args.out_dir / "b2_recheck_t4_ref.md").write_text(report, encoding="utf-8")
    print(report)
    return 0 if result["agree"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
