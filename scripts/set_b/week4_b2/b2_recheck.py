"""Week 4 and week 5 B2: the second check of the primary (C4, C5). decision.py rerun on C's committed values.

Written by team iuha (Track B). Confirms every number in each of C's primary files. C's files are read through git at
pinned commits, so the output names exactly what was checked, and the check runs from any clean checkout that has the
commits. Five versions (VERSIONS below):

  t4_ref             week 4: the primary at three runs, T4 baseline (#43, C1 from #42)
  ncsa_ref           week 4: A7's NCSA baseline, the nonzero-ε models' P values from the registered run (#64)
  ncsa_ref_same_run  week 4: the same, with P and G both from the NCSA-reference run (#64)
  t4x5_ref           week 5: the registered primary at five runs, twenty models (#69, C1 from #68)
  ncsax5_ref         week 5: the NCSA baseline at five runs, reported beside the registered outcome (#79)

Each number in C's primary file is reached three ways:

  A  C4's own input file, c4_values_*.csv, through decision.activation_outcome (the recheck in C4's README);
  B  decision.py's inputs rebuilt from C1's values files, not through c4_primary.py (which reads C1's Hugging Face
     files), then decision.activation_outcome. Each model's P value comes from the C1 file the version names for its
     group, and its G value and its norms from the version's G file;
  C  route B's inputs, normalized here, with each slope and interval from scipy.stats.linregress rather than
     decision.slope_interval, and the outcome from decision.classify_activation.

The count's adversarial-input norm ratio, which C4 reports beside the clean-input one, and its per-model adversarial
norms go through the same three routes. A number in C's file that no route reaches fails the recheck, so a field C4
adds later cannot pass unchecked.

Route A must match C4's per-model numbers exactly (same floats, same code). Its slopes and interval ends may differ in
the last place or two (MAX_REL below): numpy's dot products go through the machine's BLAS, whose summation order is
the machine's. On November 7 this Mac (Accelerate) and C4's Colab run each landed within one unit in the last place of
the exact rational slope, neither always the closer. B and C are allowed float rounding too: C1's file and C4's norms
come from different writers, and C sums in another order.

C1's files are also checked for consistency: each model's count is the mean of its clean-input and adversarial-input
counts, each of those the mean of its two fits (printed to four places); the rescale's reference norm is the mean of
the reference group's ε = 0 clean norms, as the file the version names records them; and each model's scale is that
reference over its own norm. Where P and G come from different runs, the two runs' clean norms are compared too
(the activations are extracted again in each run, so they agree only to float precision).

  uv run python scripts/set_b/week4_b2/b2_recheck.py                  # all five versions
  uv run python scripts/set_b/week4_b2/b2_recheck.py --versions t4x5_ref

Writes b2_recheck_<version>.json and .md beside this script and exits 1 if any check fails. No GPU, no network.
"""

import argparse
import csv
import hashlib
import io
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import stats

from iuha import decision

HERE = Path(__file__).resolve().parent
DECISION_MERGE = "03b4077"  # decision.py's latest merge (#63, set (c)'s comparison), recorded in docs/prereg.md
DECISION_PY = "src/iuha/decision.py"
STAGE = "layer4.1"
C4_WEEK4 = "ee29c7af1aadc9feff04ee9123407fb720372238"  # PR #43's final head, merged as 90ed4ef on November 8
C1_WEEK4 = "2281ce8a6bb44a6bfbe1070c283e8e7c087f8ce1"  # PR #42's head, approved by Monica
NCSA = "03b43bc2b41958c9124491a920039ac85c405bf8"      # PR #64's merge: A7's NCSA baseline and C1's NCSA files
C5 = "f989fe80408741df23117702dbc38e95392d5054"        # PR #69's merge: the primary at five runs
C4_WEEK5 = "170db18f6c6e428c4111f38dab41b6b6a959c770"  # PR #68's merge: C1 on runs 3 and 4, and the five-run reference
NCSA_FIVE = "76035a5e6885ba3b809b61b80f8b88b2f4e80220"  # PR #79's head (open on November 17): the NCSA baseline at five runs


@dataclass(frozen=True)
class Source:
    """One of C1's values files at a commit, and the reference its rows are labelled with."""
    path: str
    ref: str
    reference: str


@dataclass(frozen=True)
class Version:
    """One of C's primary files, and the C1 files its numbers come from."""
    name: str
    title: str
    week: int
    c4_ref: str
    c4_values: str
    c4_primary: str
    p_sources: tuple  # (group, Source) pairs: the C1 file each group's P values come from
    g_source: Source  # every model's G value and norms
    reference_group: str  # the group whose ε = 0 models the rescale's reference averages
    reference_source: Source  # the file whose clean norms that average reads

    def groups(self) -> tuple:
        return tuple(group for group, _ in self.p_sources)

    def sources(self) -> tuple:
        """Every C1 file the version reads, each once."""
        return tuple(dict.fromkeys([source for _, source in self.p_sources] + [self.g_source, self.reference_source]))


_W4, _W5 = "scripts/set_b/week4_c1/", "scripts/set_b/week5_c4/"
_T4_WEEK4 = Source(_W4 + "c1_values_t4_ref.csv", C1_WEEK4, "t4")
_T4_NCSA = Source(_W4 + "c1_values_t4_ref.csv", NCSA, "t4")
_NCSA = Source(_W4 + "c1_values_ncsa_ref.csv", NCSA, "ncsa")
_T4_FIVE = Source(_W5 + "c1_values_t4_ref.csv", C4_WEEK5, "t4")
_T4X5 = Source(_W5 + "c1_values_t4x5_ref.csv", C4_WEEK5, "t4x5")
_NCSA_FIVE = Source(_W5 + "c1_values_ncsa_ref.csv", NCSA_FIVE, "ncsa")
_NCSAX5 = Source(_W5 + "c1_values_ncsax5_ref.csv", NCSA_FIVE, "ncsax5")
_C4, _C5 = "scripts/set_b/week4_c4/", "scripts/set_b/week5_c5/"
VERSIONS = {v.name: v for v in (
    Version("t4_ref", "the primary at three runs (T4 baseline)", 4, C4_WEEK4, _C4 + "c4_values_t4_ref.csv",
            _C4 + "c4_primary_t4_ref.json", (("t4", _T4_WEEK4), ("adversarial", _T4_WEEK4)), _T4_WEEK4, "t4",
            _T4_WEEK4),
    Version("ncsa_ref", "A7's NCSA baseline (registered P values)", 4, NCSA, _C4 + "c4_values_ncsa_ref.csv",
            _C4 + "c4_primary_ncsa_ref.json", (("ncsa", _NCSA), ("adversarial", _T4_NCSA)), _NCSA, "ncsa", _NCSA),
    Version("ncsa_ref_same_run", "A7's NCSA baseline (P and G from the NCSA-reference run)", 4, NCSA,
            _C4 + "c4_values_ncsa_ref_same_run.csv", _C4 + "c4_primary_ncsa_ref_same_run.json",
            (("ncsa", _NCSA), ("adversarial", _NCSA)), _NCSA, "ncsa", _NCSA),
    Version("t4x5_ref", "the primary at five runs (T4 baseline, five-run reference)", 5, C5,
            _C5 + "c4_values_t4x5_ref.csv", _C5 + "c4_primary_t4x5_ref.json",
            (("t4", _T4_FIVE), ("adversarial", _T4_FIVE)), _T4X5, "t4", _T4_FIVE),
    Version("ncsax5_ref", "the NCSA baseline at five runs (five-run NCSA reference)", 5, NCSA_FIVE,
            _C5 + "c4_values_ncsax5_ref.csv", _C5 + "c4_primary_ncsax5_ref.json",
            (("ncsa", _NCSA_FIVE), ("adversarial", _T4_FIVE)), _NCSAX5, "ncsa", _NCSA_FIVE),
)}
# measure -> (P's condition, G's condition, C1's column)
MEASURES = {"count": ("raw", "rescale", "count"), "topk": ("standardize", "rescale", "topk_k16")}
MAX_REL = {"A": 1e-15, "B": 1e-12, "C": 1e-9}
PER_MODEL = ("epsilons", "p_values", "g_values", "p_normalized", "g_normalized")  # exact on route A
ADVERSARIAL_RATIO = ("count",)  # measures whose adversarial-input norm ratio C4 reports (week 4, B5)
FIT_PLACES = 5e-5  # C1's fit_counts column prints each fit to four places
CONSISTENCY_REL = 1e-12
REMEASURED_REL = 1e-6  # two runs' clean norms of one model: the activations are extracted again in each run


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


def cells(rows: list[dict], source: Source, groups: tuple) -> dict:
    """{(group, ε, run, condition): row} of a C1 file's rows at the stage, for one reference and these groups."""
    return {(r["group"], float(r["epsilon"]), int(r["run"]), r["condition"]): r for r in rows
            if r["stage"] == STAGE and r["reference"] == source.reference and r["group"] in groups}


def inputs_from_c1(rows_of_source: dict, version: Version, measure: str) -> dict:
    """Route B: the same inputs rebuilt from C1's per-model values, in the primary file's order (the reference
    group first, then by ε and run). P comes from each group's own file; G and both norms from the G file."""
    p_cond, g_cond, column = MEASURES[measure]
    g = cells(rows_of_source[version.g_source], version.g_source, version.groups())
    p = {}
    for group, source in version.p_sources:
        p |= cells(rows_of_source[source], source, (group,))
    models = sorted({key[:3] for key in g}, key=lambda m: (m[0] != version.reference_group, m[1], m[2]))
    return {"models": models,
            "epsilons": [m[1] for m in models],
            "p_values": [float(p[(*m, p_cond)][column]) for m in models],
            "g_values": [float(g[(*m, g_cond)][column]) for m in models],
            "clean_norms": [float(g[(*m, g_cond)]["mean_norm_clean"]) for m in models],
            "adversarial_norms": [float(g[(*m, g_cond)]["mean_norm_adversarial"]) for m in models]}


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


def count_consistency(rows: list[dict]) -> list[dict]:
    """Each row's count against its own parts; rows without a count (a condition that run did not fit) are skipped."""
    checks = []
    for r in (r for r in rows if r["count"]):
        fits = [float(f) for f in r["fit_counts"].split("/")]
        clean, adv, count = float(r["count_clean"]), float(r["count_adversarial"]), float(r["count"])
        row = f"{r['reference']}/{r['group']}/{r['epsilon']}/{r['run']}/{r['condition']}"
        checks.append({"check": "count = mean(clean, adversarial)", "row": row,
                       "difference": abs(count - (clean + adv) / 2) / count, "limit": CONSISTENCY_REL})
        checks.append({"check": "clean and adversarial = mean of their two fits", "row": row,
                       "difference": max(abs(np.mean(fits[:2]) - clean), abs(np.mean(fits[2:]) - adv)),
                       "limit": FIT_PLACES})
    return checks


def c1_consistency(rows_of_source: dict, version: Version) -> list[dict]:
    """C1's values files against themselves: the count's averages, the global rescale's reference and scales, and,
    where P and G come from different runs, the two runs' clean norms."""
    checks = []
    for source in dict.fromkeys([s for _, s in version.p_sources] + [version.g_source]):
        groups = tuple(g for g, s in version.p_sources if s == source) if source != version.g_source \
            else version.groups()
        checks += count_consistency(list(cells(rows_of_source[source], source, groups).values()))
    ref_rows = cells(rows_of_source[version.reference_source], version.reference_source,
                     (version.reference_group,))
    zero = {key[2]: float(r["mean_norm_clean"]) for key, r in ref_rows.items() if key[1] == 0}
    reference = float(np.mean(list(zero.values())))
    g = cells(rows_of_source[version.g_source], version.g_source, version.groups())
    for key, r in g.items():
        if not r["reference_norm_clean"]:
            continue
        scale = reference / float(r["mean_norm_clean"])
        checks.append({"check": "reference norm = mean of the ε = 0 clean norms; scale = reference / norm",
                       "row": f"{r['reference']}/{key[0]}/{key[1]}/{key[2]}/{key[3]}",
                       "difference": max(abs(float(r["reference_norm_clean"]) - reference) / reference,
                                         abs(float(r["scale_clean"]) - scale) / scale),
                       "limit": CONSISTENCY_REL})
    for group, source in version.p_sources:
        if source == version.g_source:
            continue
        for key, r in cells(rows_of_source[source], source, (group,)).items():
            if key in g and r["mean_norm_clean"] and g[key]["mean_norm_clean"]:
                mine, theirs = float(r["mean_norm_clean"]), float(g[key]["mean_norm_clean"])
                checks.append({"check": "the P run's and the G run's clean norms agree",
                               "row": f"{group}/{key[1]}/{key[2]}/{key[3]}",
                               "difference": abs(mine - theirs) / theirs, "limit": REMEASURED_REL})
    return checks


def recheck(c4_rows: list[dict], c4_primary: dict, rows_of_source: dict, version: Version) -> dict:
    """Every route against C4's file, per measure, with the model lists and the file's top-level numbers."""
    measures = {}
    for measure in MEASURES:
        expected = c4_primary["measures"][measure]
        a_in, b_in = inputs_from_c4(c4_rows, measure), inputs_from_c1(rows_of_source, version, measure)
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
    version = VERSIONS[result["version"]]
    intro = ("decision.py rerun on C's committed per-model values (scripts/set_b/week4_b2/b2_recheck.py). "
             "Route A: C4's input file through decision.py. Route B: the inputs rebuilt from C1's values files, "
             "then decision.py. Route C: route B's inputs with the slopes from scipy.stats.linregress. "
             "Each cell is the largest relative difference from C4's file over every number in that measure.")
    lines = [f"# Week {version.week} B2: {version.title}, rechecked: B2 and C4 {word}", "", intro, "",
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
    c1_line = (f"C1's files are consistent with themselves ({len(result['c1_consistency'])} checks; the largest difference "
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


def run(version: Version, out_dir: Path) -> bool:
    """One version: read C's files at their pinned commits, recheck, and write the JSON and the report."""
    c4_values, c4_values_id = git_file(version.c4_ref, version.c4_values)
    c4_text, c4_primary_id = git_file(version.c4_ref, version.c4_primary)
    read = {source: git_file(source.ref, source.path) for source in version.sources()}
    rows_of_source = {source: rows_of(text) for source, (text, _) in read.items()}
    c4_primary = json.loads(c4_text)
    provenance = decision_provenance()
    measures = recheck(rows_of(c4_values), c4_primary, rows_of_source, version)
    consistency = c1_consistency(rows_of_source, version)
    result = {"task": "B2", "week": version.week, "stage": STAGE, "version": version.name,
              "inputs": [c4_values_id, c4_primary_id, *(identity for _, identity in read.values())],
              "decision_py": provenance, "max_relative_difference_allowed": MAX_REL, "measures": measures,
              "c1_consistency": consistency,
              "verdicts": verdicts(measures, consistency, provenance, c4_primary["level"])}
    result["agree"] = result["verdicts"]["agree"]
    (out_dir / f"b2_recheck_{version.name}.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    report = markdown(result, c4_primary)
    (out_dir / f"b2_recheck_{version.name}.md").write_text(report, encoding="utf-8")
    print(report)
    return result["agree"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--versions", nargs="+", choices=list(VERSIONS), default=list(VERSIONS))
    parser.add_argument("--out-dir", type=Path, default=HERE)
    args = parser.parse_args()
    try:
        agreed = [run(VERSIONS[name], args.out_dir) for name in args.versions]
    except subprocess.CalledProcessError as error:
        sys.exit(f"cannot read C's files ({error}); run: git fetch origin, and for ncsax5_ref while #79 is open: "
                 "git fetch origin pull/79/head")
    return 0 if all(agreed) else 1


if __name__ == "__main__":
    raise SystemExit(main())
