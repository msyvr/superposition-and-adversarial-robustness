"""Week 10 F, Track Z: replay of the numbers the paper prints from weeks 7 to 9 Z (Ashlesha's sections).

Recomputes each number from its committed result file and checks it against the value printed in
sections/comparison.tex and sections/real-networks.tex (copied below as PAPER). Runs no fit and reads no checkpoint;
numpy and scipy only. Writes verification.json beside this script and exits nonzero if any check fails.

    uv run python scripts/exact/week10_f_track_z/verify.py

Checks:
  1. The l-inf ResNet-18 series (#96): R_P, R_G and Delta for the count and the k = 16 TopK error, recomputed by least
     squares from the per-model values (an independent regression, not decision.py), against the outcome file and the
     paper; the clean-norm ratio.
  2. The eight sign calls (#96): each series' interval classified from its own outcome file and each call derived by
     the December 5 rule, against sign_calls.json and the paper's table.
  3. The l-inf late-decline check (#96): the endpoint difference over the seed spread, standardized and rescaled.
  4. The CIFAR-10 ResNet-50s' clean accuracies (#101) against their published values.
  5. Set (b)'s earlier stages (#41): the count's R_P, R_G and Delta and the norm ratios in the paper's stage table.
  6. Set (b)'s layer3.1 TopK error at k = 16 (#103): skipped, and reported as skipped, until #103 is on the branch.
  7. December 22 claim text checked against toy contrasts, stages, refits and X6 records.
  8. X6 training budget (#123). Replay all 36 trajectories and check both gaps and ratios against the tables.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent

LINF = ROOT / "scripts/set_a/week7_linf/set_a_c6_resnet18_linf.json"
SIGN_CALLS = ROOT / "scripts/set_a/week7_linf/sign_calls.json"
LATE = ROOT / "scripts/set_a/week7_linf/linf_late_decline.json"
R18_L2 = ROOT / "scripts/set_a/week5_resnet18/outcome.json"
R50_L2 = ROOT / "scripts/set_a/week3_c6/set_a_c6_resnet50.json"
CIFAR = ROOT / "scripts/set_a/week9_cifar10_resnet50/accuracy.json"
STAGE = ROOT / "scripts/set_b/week4_c5/c5_primary_{}_t4_ref.json"
LAYER3_TOPK = ROOT / "scripts/set_b/week9_c5_layer3_topk/summary.json"

# Values as the paper prints them (comparison.tex, real-networks.tex, December 14).
PAPER = {
    "linf": {"count": {"r_p": (0.0003, -0.0109, 0.0115), "r_g": (0.0002, -0.0145, 0.0149)},
             "topk": {"r_p": (-0.0249, -0.0302, -0.0195), "r_g": (-0.0265, -0.0328, -0.0202)},
             "norm_ratio": 0.752},
    "r18_l2": {"count": {"r_p": (0.0002, -0.0220, 0.0224), "r_g": (0.0013, -0.0173, 0.0199)},
               "topk": {"r_p": (-0.0249, -0.0473, -0.0025), "r_g": (-0.0263, -0.0463, -0.0063)},
               "norm_ratio": 0.817},
    "r50_l2": {"count": {"r_p": (0.0444, -0.0186, 0.1074), "r_g": (0.0572, 0.0183, 0.0961)},
               "topk": {"r_p": (-0.0057, -0.0463, 0.0348), "r_g": (-0.0042, -0.0462, 0.0377)}},
    "calls": {("capacity", "count", "P"): "unresolved", ("capacity", "count", "G"): "unresolved",
              ("capacity", "topk", "P"): "unresolved", ("capacity", "topk", "G"): "unresolved",
              ("perturbation model", "count", "P"): "unresolved", ("perturbation model", "count", "G"): "unresolved",
              ("perturbation model", "topk", "P"): "matching", ("perturbation model", "topk", "G"): "matching"},
    "late_decline_multiples": {"standardize": 5.3, "rescale": 14.1},
    "cifar_top1": {"0": 95.25, "0.25": 92.77, "0.5": 90.83, "1.0": 81.62},
    "stages": {"relu": ((15.55, 11.02, 20.09), (8.73, 4.89, 12.58), (6.82, 4.90, 8.74)),
               "layer1.1": ((-1.42, -5.45, 2.61), (-3.84, -9.24, 1.57), (2.41, 0.25, 4.58)),
               "layer2.1": ((0.22, -1.06, 1.50), (-0.79, -2.43, 0.84), (1.01, 0.39, 1.64)),
               "layer3.1": ((2.02, 1.07, 2.96), (3.36, 2.01, 4.72), (-1.35, -1.97, -0.72))},
    "stage_norm_ratio_range": (1.56, 1.99),
    "layer3_topk_k16": {"standardize": (10.20, 6.99, 13.40), "rescale": (10.14, 6.99, 13.29),
                        "paired_standardize_minus_rescale": (0.06, -0.35, 0.47)},
}

results = []


def check(name, ok, detail):
    results.append({"check": name, "passes": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def slope(x, y):
    """Least-squares slope and its 95% t interval (n - 2 degrees of freedom)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    b, a = np.polyfit(x, y, 1)
    resid = y - (a + b * x)
    se = np.sqrt(resid @ resid / (len(x) - 2) / ((x - x.mean()) @ (x - x.mean())))
    t = stats.t.ppf(0.975, len(x) - 2)
    return b, b - t * se, b + t * se


def interval(d):
    return d["estimate"], d["low"], d["high"]


def rounded(values, places):
    return tuple(float(round(v, places)) for v in values)


def sign(iv):
    _, low, high = iv
    return "positive" if low > 0 else "negative" if high < 0 else "unresolved"


def call(a, b):
    sa, sb = sign(a), sign(b)
    if "unresolved" in (sa, sb):
        return "unresolved"
    return "matching" if sa == sb else "opposite"


def series_outcomes():
    return {"linf": load(LINF)["outcomes"], "r18_l2": load(R18_L2)["outcomes"], "r50_l2": load(R50_L2)["outcomes"]}


def check_linf():
    d = load(LINF)
    eps, v = d["epsilons"], d["values"]
    pairs = {"count": (v["count_raw"], v["count_rescale"]), "topk": (v["topk_standardize_k16"], v["topk_rescale_k16"])}
    for measure, (p_vals, g_vals) in pairs.items():
        p = np.asarray(p_vals) / p_vals[0]
        g = np.asarray(g_vals) / g_vals[0]
        mine = {"r_p": slope(eps, p), "r_g": slope(eps, g), "delta": slope(eps, p - g)}
        for key, iv in mine.items():
            stored = interval(d["outcomes"][measure][key])
            gap = max(abs(a - b) for a, b in zip(iv, stored))
            check(f"l-inf {measure} {key} recomputed", gap < 1e-9, f"max difference from the outcome file {gap:.2e}")
        for key in ("r_p", "r_g"):
            printed = PAPER["linf"][measure][key]
            check(f"l-inf {measure} {key} as printed", rounded(mine[key], 4) == printed,
                  f"recomputed {rounded(mine[key], 4)}, paper {printed}")
    norms = d["clean_mean_norms"]
    ratio = norms[-1] / norms[0]
    check("l-inf norm ratio", round(ratio, 3) == PAPER["linf"]["norm_ratio"], f"{ratio:.4f}")
    r18 = load(R18_L2)["mean_norms"]
    check("l2 ResNet-18 norm ratio", round(r18[-1] / r18[0], 3) == PAPER["r18_l2"]["norm_ratio"],
          f"{r18[-1] / r18[0]:.4f}")


def check_sign_calls():
    outcomes = series_outcomes()
    for series in ("linf", "r18_l2", "r50_l2"):
        for measure in ("count", "topk"):
            for key in ("r_p", "r_g"):
                got = rounded(interval(outcomes[series][measure][key]), 4)
                printed = PAPER[series][measure][key]
                check(f"{series} {measure} {key} as printed", got == printed, f"file {got}, paper {printed}")
    pairs = {"capacity": ("r18_l2", "r50_l2"), "perturbation model": ("linf", "r18_l2")}
    recorded = {(c["comparison"], c["measure"], c["condition"]): c["call"] for c in load(SIGN_CALLS)["calls"]}
    for (comparison, measure, condition), printed in PAPER["calls"].items():
        a, b = pairs[comparison]
        key = "r_p" if condition == "P" else "r_g"
        derived = call(interval(outcomes[a][measure][key]), interval(outcomes[b][measure][key]))
        stored = recorded.get((comparison, measure, condition))
        check(f"call {comparison} {measure} {condition}", derived == stored == printed,
              f"derived {derived}, sign_calls.json {stored}, paper {printed}")
    tally = {c: list(PAPER["calls"].values()).count(c) for c in ("opposite", "matching", "unresolved")}
    check("call tally", tally == {"opposite": 0, "matching": 2, "unresolved": 6}, str(tally))


def check_late_decline():
    for c in load(LATE)["checks"]:
        multiple = abs(c["endpoint_difference"]) / c["seed_spread_mean"]
        printed = PAPER["late_decline_multiples"][c["condition"]]
        check(f"late decline {c['condition']}", round(multiple, 1) == printed, f"{multiple:.2f} x the seed spread")


def check_cifar():
    for row in load(CIFAR)["models"]:
        printed = PAPER["cifar_top1"][row["epsilon_l2"]]
        ok = round(row["clean_top1"], 2) == printed == row["published_clean_top1"] and row["passes"]
        check(f"CIFAR-10 ResNet-50 eps {row['epsilon_l2']}", ok,
              f"measured {row['clean_top1']:.2f}, published {row['published_clean_top1']:.2f}")


def check_stages():
    ratios = []
    for stage, printed in PAPER["stages"].items():
        d = load(Path(str(STAGE).format(stage)))["measures"]["count"]
        got = tuple(rounded(interval(d[k]), 2) for k in ("r_p", "r_g", "delta"))
        check(f"stage {stage} count", got == printed, f"file {got}")
        ratios.append(d["norm_ratio"])
    low, high = PAPER["stage_norm_ratio_range"]
    check("stage norm ratios", round(min(ratios), 2) == low and round(max(ratios), 2) == high,
          f"{min(ratios):.4f} to {max(ratios):.4f}")


def check_layer3_topk():
    if not LAYER3_TOPK.exists():
        print("SKIP  layer3.1 TopK: #103's summary.json is not on this branch yet")
        return
    summaries = {s["condition"]: s["slope"] for s in load(LAYER3_TOPK)["summaries"] if s["k"] == 16}
    for condition, printed in PAPER["layer3_topk_k16"].items():
        got = rounded(interval(summaries[condition]), 2)
        check(f"layer3.1 TopK k16 {condition}", got == printed, f"file {got}, paper {printed}")


def check_december22():
    """Recompute the numeric text in the December 22 claims and the refit table."""
    from statistics import mean

    doc = (ROOT / 'docs/claims.md').read_text(encoding='utf-8')
    b = ROOT / 'scripts/set_b'
    toy = ROOT / 'scripts/exact/week9_toy_wording_review'
    evidence = load(toy / 'wording_evidence.json')
    absolute = load(toy/'toy_absolute_errors.json')['adversarial_minus_penalty_welch']
    def text_ci(x, fmt):
        a, l, h = (format(x[k], fmt) for k in ('estimate','low','high'))
        return f'{a} [{l}, {h}]'.replace('-', '−')
    def row(label, key, terms):
        lines = [s for s in doc.splitlines() if s.startswith('| '+key)]
        check(label, len(lines)==1 and all(t in lines[0] for t in terms), ' / '.join(terms))

    toy_terms = [text_ci(evidence['vulnerability_adversarial_minus_penalty'], '+.4f'),
                 text_ci(absolute['attacked_error'], '+.6f')]
    row('toy reversal', 'Toy, adversarial minus penalty.', toy_terms)
    for stage, folder in [('ReLU', 'week10_relu_topk'), ('layer1.1','week9_c5_layer1_topk'),
                          ('layer2.1','week9_c5_layer2_topk'), ('layer3.1','week9_c5_layer3_topk')]:
        vals = [v for v in load(b/folder/'summary.json')['summaries'] if v['k']==16 and v['condition'] in ('standardize','rescale')]
        by = {v['condition']:v for v in vals}
        if len(vals)!=2 or set(by)!={'standardize','rescale'}:
            raise ValueError(stage)
        terms=[name+' '+text_ci(by[k]['slope'],'.2f') for name,k in
               [('standardized','standardize'),('rescaled','rescale')]]
        if stage=='ReLU':
            terms += [' and '.join(f"{by[k]['epsilon_zero_score_mean']:.6f}" for k in ('standardize','rescale'))]
        row('earlier '+stage, ('Set (b)\'s layer3.1 TopK' if stage=='layer3.1' else stage+','),terms)

    refit = b/'week10_c5_layer3_refit'
    table = (refit/'README.md').read_text(encoding='utf-8')
    records = [load(path) for path in (refit/'records').glob('*.json')]
    if len(records)!=24 or len({x['identity']['key'] for x in records})!=24:
        raise ValueError('refit grid')
    for condition,name in [('standardize','Standardized'),('rescale','Rescaled')]:
        groups = [[v['fit'] for v in records if v['identity']['key'].split('/')[1]==eps
                   and v['fit']['condition']==condition] for eps in ('eps_0.0','eps_0.03')]
        if any(len(group)!=6 for group in groups):
            raise ValueError('endpoints')
        low=groups[0]
        curves = [[mean(t) for t in zip(*(f['epoch_errors'] for f in group), strict=True)] for group in groups]
        ratios = [hi/lo for lo,hi in zip(*curves,strict=True)]
        if len(ratios)!=150:
            raise ValueError('epochs')
        vals=[f'{ratios[i-1]:.4f}' for i in (50,75,100,125,150)]
        limits=f'{min(ratios[100:]):.4f}–{max(ratios[100:]):.4f}'
        expected = '| ' + ' | '.join([name,*vals,limits])+' |'
        check(name+' refit table',expected in table.splitlines(),expected)
        terms=[f"{name if name=='Standardized' else name.lower()} {vals[0]} to {vals[-1]}",limits.replace("–"," to ")]
        if condition=='rescale':
            rises=sum(t['epoch_losses'][149]>t['epoch_losses'][140] for t in low)
            check('rescaled zero increases',rises==3,str(rises))
            terms.append('Three of six rescaled zero-radius losses rose')
        row(name+' endpoint ratios','Layer3.1, ε',terms)
    terms=[]
    for condition,name in [('standardize','standardized'),('rescale','rescaled')]:
        sides=[]
        for arm in ('CL','NCL'):
            payload=load(ROOT/f'scripts/set_c/week10_x6/records/{arm}_{condition}_topk.json')
            vals=[t for t in payload['fits'] if t['k']==16]
            if sorted(t['seed'] for t in vals)!=[1001,1002]:
                raise ValueError('X6 seed grid')
            sides.append({v['seed']:v['error'] for v in vals})
        diffs=[sides[1][s]-sides[0][s] for s in [1001,1002]]
        check('X6 signs '+name,min(diffs)>0,str(diffs))
        terms.append(f'{mean(diffs):+.5f} {name}')
    row('X6 registered differences','X6, normalized TopK error',terms)


def check_x6_budget():
    """Use the archived trajectory replay to check both unrounded means and ratios."""
    import subprocess
    from statistics import mean

    folder = ROOT / "scripts/set_c/week10_x6_budget"
    subprocess.run([sys.executable, "-B", str(folder / "replay.py")],
                   check=True, stdout=subprocess.DEVNULL)
    rows = load(folder / "verified.json")["individual"]
    doc = (ROOT / "docs/claims.md").read_text(encoding="utf-8")
    readme = (folder / "README.md").read_text(encoding="utf-8").splitlines()
    check("X6 budget epoch 50 replay", len(rows) == 36 and all(
        r["registered"] == r["at50"]["error"] for r in rows
    ), "36 refit trajectories")

    for condition, label in (("standardize", "Standardized"), ("rescale", "Globally rescaled")):
        selected = [r for r in rows if r["condition"] == condition and r["k"] == 16]
        values = {(r["model"], r["seed"]): r for r in selected}
        if len(selected) != 4 or set(values) != {
            (m, s) for m in ("CL", "NCL") for s in (1001, 1002)
        }:
            raise ValueError("X6 budget seed grid")
        gaps, ratios = [], []
        for epoch in (50, 150):
            cl, ncl = [[values[m, s][f"at{epoch}"]["error"] for s in (1001, 1002)]
                       for m in ("CL", "NCL")]
            a, b = mean(cl), mean(ncl)
            gaps.append(b - a)
            ratios.append(b / a)
            printed = f"| {label} | {epoch} | {a:.5f} | {b:.5f} | {b - a:+.5f} | {b / a:.3f} |"
            check(f"X6 {label} epoch {epoch}", readme.count(printed) == 1 and
                  all(y > x for x, y in zip(cl, ncl, strict=True)), printed)
        text = (f"{label} NCL minus CL fell from {gaps[0]:+.5f} to {gaps[1]:+.5f} "
                f"while NCL/CL rose from {ratios[0]:.3f} to {ratios[1]:.3f}.")
        check(f"X6 {label} gap and ratio", doc.count(text) == 1 and
              gaps[0] > 2 * gaps[1] > 0 and ratios[1] > ratios[0], text)


def main():
    check_linf()
    check_sign_calls()
    check_late_decline()
    check_cifar()
    check_stages()
    check_layer3_topk()
    check_december22()
    check_x6_budget()
    failed = [r for r in results if not r["passes"]]
    out = {"task": "week 10 F, Track Z", "checks": len(results), "failed": len(failed), "results": results}
    (HERE / "verification.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"\n{len(results) - len(failed)}/{len(results)} checks pass; wrote verification.json")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
