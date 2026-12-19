"""Week 9 B1: the second check of the comparisons' outcomes, each recomputed from the committed files.

Written by team iuha (Track B). The comparisons are Ashlesha's (week 7 Z3, #96): the eight sign calls between model
series, registered on December 5, 2026 (docs/prereg.md, week 6 A3). This recomputes them with its own arithmetic and
compares every number with the committed one. It does not import decision.py or sign_calls.py.

What is recomputed, for the three series (ResNet-50 l2, ResNet-18 l2, ResNet-18 l-inf):
  * each model's value from the deepest committed source: the two seeds' mean (ResNet-50, per-seed file), the
    per-model records (ResNet-18 l2), or the series' CSV (ResNet-18 l-inf, which has no per-seed file);
  * each response: the least-squares slope across epsilon of the values normalized by the epsilon = 0 model, with its
    95 percent t interval on two degrees of freedom, for P, for G and for P - G;
  * the norm ratio, the within-series outcome and, beside "remains", the share;
  * each series' sign, the eight calls and their tally;
  * the l-inf series' late-decline check, from its recorded per-seed declines.

Everything is read with `git show` at pinned merge commits, so nothing is downloaded or refitted.

From the repository root (no GPU, no token):
  uv run python scripts/set_a/week9_b1/b1_comparisons_recheck.py

Writes b1_comparisons_recheck.json and .md beside this script. Exits 1 if any check fails.
"""

import csv
import hashlib
import io
import json
import math
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REF_54 = "6f114882c939cd8967d2959703a283539da6fb3c"  # PR #54's merge (week 3 C6, ResNet-50 l2)
REF_78 = "727144b9255bf49fc3029a28e062f5bdee516033"  # PR #78's merge (ResNet-18 l2)
REF_96 = "39f96fc4efb1768305da903dd5b76fa0e1fe056f"  # PR #96's merge (week 7 Z1 to Z3, ResNet-18 l-inf and the calls)
SERIES = {
    "resnet50_l2": ("ResNet-50 ℓ2", REF_54, "scripts/set_a/week3_c6/set_a_c6_resnet50.json", (0, 1, 3, 5)),
    "resnet18_l2": ("ResNet-18 ℓ2", REF_78, "scripts/set_a/week5_resnet18/outcome.json", (0, 1, 3, 5)),
    "resnet18_linf": ("ResNet-18 ℓ∞", REF_96, "scripts/set_a/week7_linf/set_a_c6_resnet18_linf.json", (0, 1, 4, 8)),
}
PER_SEED_50 = "scripts/set_a/week3_c6/set_a_c6_resnet50_per_seed.csv"
RECORDS_18 = "scripts/set_a/week5_resnet18/records/eps_{eps}/layer4/{name}.json"
CSV_LINF = "scripts/set_a/week7_linf/set_a_c6_resnet18_linf.csv"
SIGN_CALLS = "scripts/set_a/week7_linf/sign_calls.json"
SIGN_CALLS_MD = "scripts/set_a/week7_linf/sign_calls.md"
LATE_DECLINE = "scripts/set_a/week7_linf/linf_late_decline.json"
PAIRS = (("capacity", "resnet18_l2", "resnet50_l2"), ("perturbation model", "resnet18_linf", "resnet18_l2"))
# Each measure's P and G values, and its published sign: the count rises with epsilon, the TopK error falls.
MEASURES = {"count": ("count_raw", "count_rescale", 1), "topk": ("topk_standardize_k16", "topk_rescale_k16", -1)}
CONDITIONS = (("P", "r_p"), ("G", "r_g"))
LATE_CONDITIONS = {"standardize": "r_p", "rescale": "r_g"}  # each TopK condition and the interval it is read with
VALUE_KEYS = tuple(f"count_{c}" for c in ("raw", "rescale", "standardize")) + tuple(
    f"topk_{c}_k{k}" for c in ("standardize", "rescale") for k in ("8", "16", "32"))
KS = ("8", "16", "32")
ABS_TOL, REL_TOL = 1e-12, 1e-9
NOT_CHECKED = (
    "The ResNet-18 ℓ∞ series has no committed per-seed file, so its model values are checked against its CSV only.",
    "No per-epoch loss is committed for the ℓ∞ fits, so the late-decline check starts from the recorded declines.",
    "Each model's value is taken as committed: no checkpoint is loaded and no autoencoder is refitted.",
)


def git_show(ref: str, path: str) -> bytes:
    """A committed file's bytes at a pinned commit."""
    try:
        return subprocess.run(["git", "show", f"{ref}:{path}"], cwd=ROOT, check=True, capture_output=True).stdout
    except subprocess.CalledProcessError as error:
        raise FileNotFoundError(f"{path} is not readable at {ref[:7]}: {error.stderr.decode().strip()}") from error


def t_975_two_df() -> float:
    """The 97.5 percent point of Student's t on two degrees of freedom, from its closed-form CDF
    F(t) = 1/2 + t / (2 sqrt(2 + t^2)): t = u sqrt(2 / (1 - u^2)) with u = 2 x 0.975 - 1."""
    u = 2 * 0.975 - 1
    return u * math.sqrt(2 / (1 - u * u))


def normalized(values, epsilons) -> tuple:
    """Each model's value over the epsilon = 0 model's."""
    zero = [v for v, e in zip(values, epsilons, strict=True) if e == 0]
    if len(zero) != 1 or not zero[0] > 0:
        raise ValueError(f"a series needs exactly one positive epsilon = 0 value, got {zero}")
    return tuple(v / zero[0] for v in values)


def slope_interval(epsilons, y) -> dict:
    """The least-squares slope of y on epsilon with its 95 percent t interval, for four models (two degrees of
    freedom), from the sums of squares."""
    x, y = [float(e) for e in epsilons], [float(v) for v in y]
    if len(x) != 4 or len(y) != 4 or len(set(x)) != 4:
        raise ValueError(f"the check covers four models at four distinct epsilons, got {epsilons}")
    x_mean, y_mean = math.fsum(x) / 4, math.fsum(y) / 4
    sxx = math.fsum((a - x_mean) ** 2 for a in x)
    slope = math.fsum((a - x_mean) * (b - y_mean) for a, b in zip(x, y, strict=True)) / sxx
    ssr = math.fsum((b - y_mean - slope * (a - x_mean)) ** 2 for a, b in zip(x, y, strict=True))
    half = t_975_two_df() * math.sqrt(ssr / 2 / sxx)
    return {"estimate": slope, "low": slope - half, "high": slope + half}


def sign_of(interval: dict) -> str:
    """Supported only if the whole interval lies on one side of zero."""
    if interval["low"] > 0:
        return "positive"
    return "negative" if interval["high"] < 0 else "unresolved"


def call_of(sign_a: str, sign_b: str) -> str:
    """The registered call for a pair of series."""
    if "unresolved" in (sign_a, sign_b):
        return "unresolved"
    return "matching" if sign_a == sign_b else "opposite"


def within_series_outcome(r_p: dict, r_g: dict, delta: dict, published_sign: int) -> str:
    """The registered outcome of an activation measure within one series."""
    published = "positive" if published_sign > 0 else "negative"
    if sign_of(r_p) != published:
        return "not reproduced"
    if sign_of(r_g) == published:
        return "remains"
    if sign_of(delta) != "unresolved":
        return "changes under the control"
    if sign_of(r_g) == "unresolved":
        return "inconclusive"
    raise ValueError("R_P reproduces the sign, R_G lies opposite and Δ includes zero: the rule does not cover this")


def seed_means(per_seed_csv: str) -> dict:
    """{(value key, epsilon): mean over the model's two seeds} from set (a)'s per-seed file."""
    groups = {}
    for row in csv.DictReader(io.StringIO(per_seed_csv)):
        key = f"{row['measure']}_{row['condition']}" + (f"_k{row['k']}" if row["k"] else "")
        groups.setdefault((key, int(row["l2_epsilon"])), {})[row["seed"]] = float(row["value"])
    for key, seeds in groups.items():
        if len(seeds) != 2:
            raise ValueError(f"{key} needs exactly two seeds, got {sorted(seeds)}")
    return {key: math.fsum(seeds.values()) / 2 for key, seeds in groups.items()}


def check(group: str, name: str, recomputed, recorded) -> dict:
    """One comparison of a recomputed value with the committed one."""
    numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (recomputed, recorded))
    if numeric:
        diff = abs(recomputed - recorded)
        return {"group": group, "name": name, "recomputed": recomputed, "recorded": recorded, "abs_diff": diff,
                "ok": diff <= ABS_TOL + REL_TOL * abs(recorded)}
    return {"group": group, "name": name, "recomputed": recomputed, "recorded": recorded, "ok": recomputed == recorded}


def recomputed_model_values(key: str, series: dict) -> dict:
    """{(value key, epsilon): value} from the deepest committed source of one series."""
    if key == "resnet50_l2":
        return seed_means(series["per_seed_csv"])
    if key == "resnet18_l2":
        out = {}
        for eps, records in series["records"].items():
            for condition in ("raw", "rescale", "standardize"):
                out[(f"count_{condition}", eps)] = records[f"count_{condition}"]["count"]
            for condition in ("standardize", "rescale"):
                for k in KS:
                    out[(f"topk_{condition}_k{k}", eps)] = records[f"topk_{condition}"]["error"][k]
        return out
    rows = list(csv.DictReader(io.StringIO(series["csv"])))
    return {(name, int(row["linf_epsilon"])): float(row[name]) for row in rows for name in series["result"]["values"]}


def series_checks(key: str, series: dict) -> tuple:
    """One series' recomputed intervals and outcomes, with their checks against its committed result."""
    result, eps, label = series["result"], series["epsilons"], series["label"]
    values = recomputed_model_values(key, series)
    expected = {(name, e) for name in VALUE_KEYS for e in eps}
    if set(values) != expected or set(result["values"]) != set(VALUE_KEYS):
        raise ValueError(f"{label}: the committed sources do not hold exactly the {len(expected)} model values; "
                         f"missing {sorted(expected - set(values))}, extra {sorted(set(values) - expected)}")
    checks = [check("model values", f"{label} {name} at ε = {e}", value, result["values"][name][eps.index(e)])
              for (name, e), value in sorted(values.items())]
    norms = result.get("clean_mean_norms") or result["mean_norms"]
    ratio = norms[eps.index(max(eps))] / norms[eps.index(0)]
    summary = {"label": label, "epsilons": list(eps), "norm_ratio": ratio, "measures": {}}
    for measure, (p_key, g_key, published_sign) in MEASURES.items():
        recorded = result["outcomes"][measure]
        p, g = normalized(result["values"][p_key], eps), normalized(result["values"][g_key], eps)
        mine = {"r_p": slope_interval(eps, p), "r_g": slope_interval(eps, g),
                "delta": slope_interval(eps, [a - b for a, b in zip(p, g, strict=True)])}
        checks += [check("interval", f"{label} {measure} {which} {part}", mine[which][part], recorded[which][part])
                   for which in ("r_p", "r_g", "delta") for part in ("estimate", "low", "high")]
        outcome = within_series_outcome(mine["r_p"], mine["r_g"], mine["delta"], published_sign)
        share = mine["delta"]["estimate"] / mine["r_p"]["estimate"] if outcome == "remains" else None
        checks.append(check("norm ratio", f"{label} {measure} norm ratio", ratio, recorded["norm_ratio"]))
        checks.append(check("within-series outcome", f"{label} {measure} outcome", outcome, recorded["outcome"]))
        checks.append(check("within-series outcome", f"{label} {measure} share", share, recorded["share"]))
        summary["measures"][measure] = {**mine, "outcome": outcome, "share": share}
    return summary, checks


def call_checks(summaries: dict, recorded_calls: list, published: dict) -> tuple:
    """The eight calls from the recomputed intervals, with their checks against sign_calls.json."""
    calls, checks = [], []
    recorded = {(c["comparison"], c["measure"], c["condition"]): c for c in recorded_calls}
    for comparison, a, b in PAIRS:
        for measure in MEASURES:
            for condition, which in CONDITIONS:
                intervals = [summaries[s]["measures"][measure][which] for s in (a, b)]
                signs = [sign_of(i) for i in intervals]
                mine = {"comparison": comparison, "measure": measure, "condition": condition,
                        "series": [{"series": s, "interval": i, "sign": g}
                                   for s, i, g in zip((a, b), intervals, signs, strict=True)],
                        "call": call_of(*signs)}
                theirs = recorded.get((comparison, measure, condition), {"series": [{}, {}], "call": None})
                name = f"{comparison}, {measure}, {condition}"
                checks.append(check("calls file", f"{name}: series order", [a, b],
                                    [s.get("series") for s in theirs["series"]]))
                checks += [check("calls file", f"{name}: {s} interval {part}", i[part],
                                 s_theirs.get("interval", {}).get(part))
                           for s, i, s_theirs in zip((a, b), intervals, theirs["series"], strict=True)
                           for part in ("estimate", "low", "high")]
                checks += [check("sign", f"{name}: {s}", g, t.get("sign"))
                           for s, g, t in zip((a, b), signs, theirs["series"], strict=True)]
                checks.append(check("call", name, mine["call"], theirs["call"]))
                calls.append(mine)
    tally = {kind: sum(c["call"] == kind for c in calls) for kind in ("opposite", "matching", "unresolved")}
    if len(recorded_calls) != len(calls):
        raise ValueError(f"sign_calls.json holds {len(recorded_calls)} calls, expected {len(calls)}")
    return calls, tally, [*checks, check("tally", "opposite / matching / unresolved, of 8", tally, published)]


def late_decline_row(entry: dict, epsilons: list, interval: dict) -> dict:
    """One condition's late-decline diagnostic from its recorded per-seed declines and the recomputed interval."""
    if sorted(entry["declines"]) != sorted(epsilons):
        raise ValueError(f"{entry['condition']}: declines at {sorted(entry['declines'])}, expected {sorted(epsilons)}")
    seeds = {eps: list(entry["declines"][eps]["seeds"].values()) for eps in epsilons}
    if any(len(values) != 2 for values in seeds.values()):
        raise ValueError(f"{entry['condition']}: every model needs exactly two seeds")
    means = {eps: math.fsum(values) / 2 for eps, values in seeds.items()}
    spread = math.fsum(abs(a - b) for a, b in seeds.values()) / len(seeds)
    difference = means[epsilons[0]] - means[epsilons[-1]]
    # The fits that decline more would lose more error with longer training. A positive difference (the epsilon = 0
    # fits decline more) raises the slope, which could cross zero only if the interval reaches below zero.
    could_cross = (difference > 0 and interval["low"] < 0) or (difference < 0 and interval["high"] > 0)
    exceeds = abs(difference) > spread
    return {"condition": entry["condition"], "means": means, "interval": interval, "seed_spread_mean": spread,
            "endpoint_difference": difference, "endpoint_over_seed_spread": abs(difference) / spread,
            "exceeds_seed_spread": exceeds,
            "longer_training_moves_slope": "up" if difference > 0 else "down" if difference < 0 else "nowhere",
            "direction_could_cross_zero": could_cross, "refit": exceeds and could_cross}


def late_decline_checks(recorded: dict, summary: dict) -> tuple:
    """The l-inf series' late-decline check, recomputed from its recorded per-seed declines."""
    entries = {entry["condition"]: entry for entry in recorded["checks"]}
    if sorted(entries) != sorted(LATE_CONDITIONS) or len(entries) != len(recorded["checks"]):
        raise ValueError(f"late-decline conditions {[e['condition'] for e in recorded['checks']]}, expected "
                         f"{sorted(LATE_CONDITIONS)} once each")
    epsilons = [str(e) for e in summary["epsilons"]]
    rows, checks = [], []
    for condition, which in LATE_CONDITIONS.items():
        entry = entries[condition]
        mine = late_decline_row(entry, epsilons, summary["measures"]["topk"][which])
        checks += [check("late decline", f"ℓ∞ {condition} mean decline at ε = {eps}", value,
                         entry["declines"][eps]["mean"]) for eps, value in mine["means"].items()]
        checks += [check("late decline", f"ℓ∞ {condition} interval {part}", mine["interval"][part],
                         entry["interval"][part]) for part in ("estimate", "low", "high")]
        checks += [check("late decline", f"ℓ∞ {condition} {name}", mine[name], entry[name])
                   for name in list(mine)[3:]]
        rows.append(mine)
    refit = any(r["refit"] for r in rows)
    return rows, [*checks, check("late decline", "ℓ∞ refit needed", refit, recorded["refit_needed"])]


def published_tally(sign_calls_md: str) -> dict:
    """The tally as sign_calls.md prints it."""
    found = re.search(r"(\d+) opposite, (\d+) matching, (\d+) unresolved, of 8", sign_calls_md)
    if not found:
        raise ValueError("sign_calls.md prints no tally of the eight calls")
    return dict(zip(("opposite", "matching", "unresolved"), map(int, found.groups()), strict=True))


def recheck(inputs: dict) -> dict:
    """Every recomputed value beside its committed one. Pure: `inputs` is what load_inputs returns."""
    summaries, checks = {}, []
    for key, series in inputs["series"].items():
        summaries[key], series_result = series_checks(key, series)
        checks += series_result
    checks += [check("calls file", f"{series['label']} input SHA-256", inputs["sources"][SERIES[key][2]]["sha256"],
                     inputs["sign_calls"]["series"][key]["sha256"]) for key, series in inputs["series"].items()]
    calls, tally, call_result = call_checks(summaries, inputs["sign_calls"]["calls"],
                                            published_tally(inputs["sign_calls_md"]))
    late, late_result = late_decline_checks(inputs["late_decline"], summaries["resnet18_linf"])
    checks += call_result + late_result
    passed = sum(c["ok"] for c in checks)
    return {"task": "week 9 B1, second check of the comparisons' outcomes",
            "rule": "docs/prereg.md, December 5, 2026 (week 6 A3)", "inputs": inputs["sources"],
            "tolerance": {"absolute": ABS_TOL, "relative": REL_TOL}, "t_975_two_df": t_975_two_df(),
            "series": summaries, "calls": calls, "tally": tally, "late_decline": late, "not_checked": list(NOT_CHECKED),
            "checks": checks, "passed": passed, "total": len(checks), "ok": passed == len(checks)}


def load_inputs() -> dict:
    """The committed files at their pinned commits, with each file's SHA-256."""
    sources = {}

    def read(ref: str, path: str) -> str:
        data = git_show(ref, path)
        sources[path] = {"commit": ref, "sha256": hashlib.sha256(data).hexdigest()}
        return data.decode("utf-8")

    series = {}
    for key, (label, ref, path, epsilons) in SERIES.items():
        series[key] = {"label": label, "epsilons": epsilons, "result": json.loads(read(ref, path))}
    series["resnet50_l2"]["per_seed_csv"] = read(REF_54, PER_SEED_50)
    names = ("count_raw", "count_rescale", "count_standardize", "topk_standardize", "topk_rescale")
    series["resnet18_l2"]["records"] = {
        eps: {name: json.loads(read(REF_78, RECORDS_18.format(eps=eps, name=name))) for name in names}
        for eps in SERIES["resnet18_l2"][3]}
    series["resnet18_linf"]["csv"] = read(REF_96, CSV_LINF)
    return {"series": series, "sign_calls": json.loads(read(REF_96, SIGN_CALLS)),
            "sign_calls_md": read(REF_96, SIGN_CALLS_MD),
            "late_decline": json.loads(read(REF_96, LATE_DECLINE)), "sources": sources}


def fmt(interval: dict) -> str:
    return f"{interval['estimate']:+.4f} [{interval['low']:+.4f}, {interval['high']:+.4f}]"


def render_md(report: dict) -> str:
    """The report as Markdown: the eight calls, the checks by group, and what is not checked."""
    summary = (f"{report['passed']} of {report['total']} checks pass. Each value is recomputed from the committed "
               "files with this script's own arithmetic and compared with the committed one "
               f"(tolerance {ABS_TOL:g} + {REL_TOL:g} × the committed value).")
    lines = ["# Week 9 B1: second check of the comparisons' outcomes", "", summary, "",
             "| comparison | measure | condition | series A | series B | call |", "| --- | --- | --- | --- | --- | --- |"]
    for call in report["calls"]:
        a, b = ({**s, "label": report["series"][s["series"]]["label"]} for s in call["series"])
        lines.append(f"| {call['comparison']} | {call['measure']} | {call['condition']} | "
                     f"{a['label']}: {fmt(a['interval'])} ({a['sign']}) | "
                     f"{b['label']}: {fmt(b['interval'])} ({b['sign']}) | **{call['call']}** |")
    tally = report["tally"]
    lines += ["", f"{tally['opposite']} opposite, {tally['matching']} matching, {tally['unresolved']} unresolved, of 8.",
              "", "| what is checked | checks | pass |", "| --- | --- | --- |"]
    for group in dict.fromkeys(c["group"] for c in report["checks"]):
        rows = [c for c in report["checks"] if c["group"] == group]
        lines.append(f"| {group} | {len(rows)} | {sum(c['ok'] for c in rows)} |")
    largest = max((c["abs_diff"] for c in report["checks"] if "abs_diff" in c), default=0.0)
    lines += ["", f"Largest numerical difference: {largest:.3g}.", "", "Not checked:", ""]
    lines += [f"- {item}" for item in report["not_checked"]]
    failed = [c for c in report["checks"] if not c["ok"]]
    if failed:
        lines += ["", "Failed:", ""] + [f"- {c['name']}: recomputed {c['recomputed']}, committed {c['recorded']}"
                                        for c in failed]
    return "\n".join(lines) + "\n"


def main() -> int:
    report = recheck(load_inputs())
    (HERE / "b1_comparisons_recheck.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n",
                                                      encoding="utf-8")
    (HERE / "b1_comparisons_recheck.md").write_text(render_md(report), encoding="utf-8")
    print(f"{report['passed']} of {report['total']} checks pass")
    for failed in (c for c in report["checks"] if not c["ok"]):
        print(f"FAILED {failed['name']}: recomputed {failed['recomputed']}, committed {failed['recorded']}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
