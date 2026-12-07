"""Week 4 C4: the primary at three runs. decision.py on set (b) at layer4.1.

Measures (decision.activation_outcome, one model set, the twelve models' per-model values):
  count  raw (the authors' condition, P) against global rescale (G); published sign +1 (it rises with epsilon);
  topk   the TopK error at k = 16, standardized (P) against global rescale (G); published sign -1. Its values come from
         C1's TopK stage (c1_measure.py --topk, topk.py v2, PR #37); until they exist this measure is reported as
         not yet measured.
Each model's value is C1's model value: for the count, the mean of its clean-input and adversarial-input means; for
the TopK error, its clean-input error (topk.py fits and scores clean inputs), the mean of seeds s1 and s2.
decision.py divides each condition by its own epsilon = 0 mean, takes the slopes on epsilon (R_P, R_G) and the slope
of the paired difference (Delta), with 95 percent t intervals on models minus two degrees of freedom, and classifies
the outcome. norm_ratio uses each model's clean-input mean activation norm (C1's stats_all.json); for the count, which
also reads adversarial inputs, the adversarial-input norm ratio is reported beside it (preregistration section 3),
from the adversarial mean norm count_rescale.json records for each model.

The TopK outcome is marked pending until B2's convergence check is posted (week 4 B2); --topk-convergence-posted
drops the mark once it is.

--reference t4 (default) is the registered outcome: the T4 models are the epsilon = 0 baseline, the reference for the
normalization and the global rescale. --reference ncsa is A7's computation (added November 3): the three NCSA epsilon
= 0 models as the baseline, with the global rescale to their mean norm (C1's ncsa_ref results); it is reported beside
the registered outcome, not instead of it. Its P values (--p-source, the mentor's decision of November 10): by default
("registered") the nine epsilon > 0 models' P values are C1's registered ones (t4_ref; A7's dated section keeps the
nonzero-epsilon models fixed, and their P conditions do not depend on the baseline), the NCSA models' P values their
own fits, and every model's G value from the NCSA-reference run. "same-run" takes P and G both from the
NCSA-reference run (files *_ncsa_ref_same_run.*), reported beside it.

The endpoints rule: nothing is computed unless all three epsilon = 0 and all three epsilon = 0.03 models have values;
every one of the twelve is required here. The outcomes are posted only once B2 confirms them.

Reads C1's results from Hugging Face (no GPU). Writes, next to this script, for each reference:
  c4_values_<reference>_ref.csv     every model's P and G values for each measure, raw and normalized
  c4_primary_<reference>_ref.json   the intervals, norm ratio, outcome and share for each measure
  c4_primary_<reference>_ref.md     the same, as a table
  c4_slopes_<reference>_ref.png     per measure, the normalized P and G values against epsilon with both fitted slopes

--five-run (week 5 C5) is the registered five-run computation: the twenty models (runs 0-4), P from the
reference's own files (t4_ref, which hold runs 0-4's raw and standardized values: they do not depend on the
reference) and G from the five-run reference's (t4x5_ref, the global rescale to the mean of the five epsilon = 0
models; the mentor, November 10). decision.py normalizes by the five epsilon = 0 models' mean. Files go to
scripts/set_b/week5_c5/ as c4_*_t4x5_ref.*. With --reference ncsa it needs ncsax5_ref (the NCSA pair added).

--stage repeats the computation at one of C5's stages (relu, layer1.1, layer2.1, layer3.1), as secondary results:
the count reports slopes and intervals without registered directional outcome or scale-share labels (PR #41 review).
the files are then c5_*_<stage>_<reference>_ref.* in scripts/set_b/week4_c5/.

From the repository root, HF_TOKEN set:
  uv run --with huggingface_hub --with matplotlib --with scipy python scripts/set_b/week4_c4/c4_primary.py
  (A7, once the NCSA controls are measured: add --reference ncsa; C5: add --stage layer3.1, and so on)
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
HF_REPO = "algoverse-iua/week2-c1-checkpoints"
STAGES = ("layer4.1", "layer3.1", "layer2.1", "layer1.1", "relu")   # C4's stage, then C5's
RUNS = (0, 1, 2)
FIVE_RUNS = (0, 1, 2, 3, 4)
ADV_EPSILONS = (0.01, 0.02, 0.03)
TOPK_K = "16"
# measure -> (P condition, G condition, published-sign key in decision.PUBLISHED_SIGN, label)
MEASURES = {
    "count": ("raw", "rescale", "count", "count"),
    "topk": ("standardize", "rescale", "topk", f"TopK error, k = {TOPK_K}"),
}


def hf_token() -> str:
    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("set HF_TOKEN in the environment")
    return token


def models(reference: str, runs=RUNS) -> list[tuple[str, float, int]]:
    """The (group, epsilon, run): the reference's epsilon = 0 models, then the adversarial models, at `runs`."""
    return [(reference, 0.0, r) for r in runs] + [("adversarial", e, r) for e in ADV_EPSILONS for r in runs]


def model_dir(reference: str, group: str, eps: float, run: int, stage: str) -> str:
    """c1_measure.py's result folder."""
    return f"week4_c1/{reference}_ref/{group}/eps_{eps}/run_{run}/{stage}"


def value_file(measure: str, condition: str) -> str:
    """The C1 result file holding a measure in a condition."""
    return f"count_{condition}.json" if measure == "count" else f"topk_{condition}.json"


def value_of(measure: str, record: dict) -> float:
    """The model's value from its C1 result file: the count, or the TopK error at k = 16."""
    return record["count"] if measure == "count" else record["error"][TOPK_K]


def adversarial_norm(record: dict) -> float:
    """The model's adversarial-input mean activation norm, as its count_rescale.json records it."""
    fit = next((f for f in record.get("fits", []) if f.get("input") == "adversarial"), None)
    if fit is None or "mean_activation_norm" not in fit.get("transform", {}):
        sys.exit("count_rescale.json has no adversarial fit with a recorded mean_activation_norm")
    return fit["transform"]["mean_activation_norm"]


def task_name(stage: str) -> str:
    """C4 at layer4.1; C5 (secondary) at the other stages."""
    return "C4" if stage == STAGES[0] else "C5 (secondary)"


def effect_summary(p, g, epsilons, sign, clean_norms, stage, measure="count"):
    """The count has a registered sign only at the deepest stage; keep TopK's contract."""
    from iuha import decision

    uncovered = None
    if stage == STAGES[0] or measure == "topk":
        try:
            res = decision.activation_outcome(p, g, epsilons, sign, clean_norms)
            return {"r_p": vars(res.r_p), "r_g": vars(res.r_g), "delta": vars(res.delta),
                    "norm_ratio": res.norm_ratio, "outcome": res.outcome, "share": res.share, "models": res.models}
        except decision.UncoveredOutcome as err:
            uncovered = str(err)
    pn, gn = decision.normalize(p, epsilons), decision.normalize(g, epsilons)
    body = {"r_p": vars(decision.slope_interval(epsilons, pn)),
            "r_g": vars(decision.slope_interval(epsilons, gn)),
            "delta": vars(decision.slope_interval(epsilons, [x - y for x, y in zip(pn, gn, strict=True)])),
            "norm_ratio": decision.norm_ratio(clean_norms, epsilons), "models": len(epsilons)}
    if uncovered is not None:
        body.update(outcome="uncovered", uncovered_reason=uncovered, share=None)
    return body


def table_lines(results, stage):
    """Never assign a direction to the earlier count; preserve any TopK outcomes."""
    classified = stage == STAGES[0] or any("outcome" in r for r in results.values())
    columns = ("| outcome | share Δ/R_P |", "| --- | --- |") if classified else ("| availability |", "| --- |")
    has_adversarial_ratio = any("norm_ratio_adversarial" in r for r in results.values())
    norm_header = ("norm ratio, clean (adversarial)" if stage == STAGES[0] or has_adversarial_ratio
                   else "norm ratio, clean")
    lines = ["| measure | P | G | R_P | R_G | Δ | " + norm_header + " " + columns[0],
             "| --- | --- | --- | --- | --- | --- | --- " + columns[1]]

    def iv(d):
        return f"{d['estimate']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}]"

    for r in results.values():
        if r["status"] != "computed":
            suffix = f"{r['status']} | |" if classified else f"{r['status']} |"
            lines.append(f"| {r['measure']} | {r['p_condition']} | {r['g_condition']} | | | | | {suffix}")
            continue
        ratio = f"{r['norm_ratio']:.4f}" + (f" ({r['norm_ratio_adversarial']:.4f})"
                                            if "norm_ratio_adversarial" in r else "")
        if "outcome" in r:
            share = "" if r["share"] is None else f"{r['share']:.3f}"
            outcome = f"**{r['outcome']}**" + (" (pending: B2's convergence check)" if r.get("pending") else "")
            suffix = f"{outcome} | {share} |"
        elif classified:
            suffix = "not registered for this count stage | |"
        else:
            suffix = "computed |"
        lines.append(f"| {r['measure']} | {r['p_condition']} | {r['g_condition']} | {iv(r['r_p'])} | "
                     f"{iv(r['r_g'])} | {iv(r['delta'])} | {ratio} | {suffix}")
    return lines


def plot(path: Path, results: dict, reference: str, stage: str, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    measured = [m for m in MEASURES if results[m]["status"] == "computed"]
    fig, axes = plt.subplots(1, max(1, len(measured)), figsize=(5.5 * max(1, len(measured)), 4.2), squeeze=False)
    for ax, m in zip(axes[0], measured, strict=False):
        r = results[m]
        eps = np.array(r["epsilons"])
        for cond, key, colour, marker in ((r["p_condition"], "p_normalized", "#1f6feb", "o"),
                                          (r["g_condition"], "g_normalized", "#d4762c", "s")):
            y = np.array(r[key])
            slope = r["r_p" if key == "p_normalized" else "r_g"]
            ax.scatter(eps, y, color=colour, marker=marker, s=28, alpha=0.8,
                       label=f"{cond}: slope {slope['estimate']:.1f} [{slope['low']:.1f}, {slope['high']:.1f}]")
            xs = np.linspace(0, eps.max(), 50)
            ax.plot(xs, y.mean() + slope["estimate"] * (xs - eps.mean()), color=colour, lw=1.6)
        ax.axhline(1, color="#888", lw=0.8, ls=":")
        ax.set_xlabel("training ε (L-infinity)")
        ax.set_ylabel("value / mean of the ε = 0 models")
        ax.set_title(f"{MEASURES[m][3]}: {r.get('outcome', 'secondary slopes')}" + (" (pending B2)" if r.get("pending") else ""),
                     fontsize=10)
        ax.legend(fontsize=8, frameon=False)
    if not measured:
        axes[0][0].text(0.5, 0.5, "no measure computed yet", ha="center", va="center")
        axes[0][0].set_axis_off()
    fig.suptitle(f"{title}: set (b), {stage}, ε = 0 baseline: {reference} models", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", choices=("t4", "ncsa"), default="t4",
                    help="the epsilon = 0 baseline: t4 (registered) or ncsa (A7, reported beside it)")
    ap.add_argument("--stage", choices=STAGES, default=STAGES[0],
                    help="layer4.1 is C4's primary; the other stages are C5's secondary results")
    ap.add_argument("--topk-convergence-posted", action="store_true",
                    help="B2's TopK convergence check has been posted: drop the pending mark on TopK's outcome")
    ap.add_argument("--p-source", choices=("registered", "same-run"), default="registered",
                    help="with --reference ncsa: P for the epsilon > 0 models from C1's registered (t4_ref) values "
                         "(default) or from the NCSA-reference run, with G")
    ap.add_argument("--five-run", action="store_true",
                    help="week 5 C5: runs 0-4, P from <reference>_ref and G from the five-run <reference>x5_ref")
    ap.add_argument("--b2-confirmed", metavar="COMMIT", default=None,
                    help="B2 has rechecked these numbers against COMMIT: the status line says so")
    ap.add_argument("--out", type=Path, default=None,
                    help="default: next to this script for layer4.1, scripts/set_b/week4_c5 for the other stages")
    a = ap.parse_args()
    if a.five_run and (a.stage != STAGES[0] or a.p_source == "same-run"):
        sys.exit("--five-run is the primary at layer4.1 with registered P values (no --stage, no same-run)")
    if a.out is None:
        a.out = (ROOT / "scripts/set_b/week5_c5" if a.five_run
                 else HERE if a.stage == STAGES[0] else ROOT / "scripts/set_b/week4_c5")
    title = "Week 5 C5" if a.five_run else f"Week 4 {task_name(a.stage)}"

    sys.path.insert(0, str(ROOT / "src"))
    from huggingface_hub import HfApi, hf_hub_download

    from iuha import decision
    token = hf_token()
    files = set(HfApi(token=token).list_repo_files(HF_REPO))

    def read(path):
        return json.loads(Path(hf_hub_download(HF_REPO, path, token=token)).read_text(encoding="utf-8"))

    group = models(a.reference, FIVE_RUNS if a.five_run else RUNS)
    g_ref = f"{a.reference}x5" if a.five_run else a.reference          # whose rescale G is
    dirs = [model_dir(g_ref, g, e, r, a.stage) for g, e, r in group]
    mixed = a.reference == "ncsa" and a.p_source == "registered"
    # P's folders: for the NCSA baseline by default, the epsilon > 0 models' registered (t4_ref) values
    p_dirs = [model_dir("t4" if mixed and g == "adversarial" else a.reference, g, e, r, a.stage) for g, e, r in group]
    epsilons = [e for _, e, _ in group]

    # the endpoints rule, and the clean-input norms every measure's norm ratio uses
    missing = [f"{d}/stats_all.json" for d in dirs if f"{d}/stats_all.json" not in files]
    missing += [f"{d}/count_raw.json" for d in p_dirs if f"{d}/count_raw.json" not in files]
    if missing:
        sys.exit("C1's results are incomplete for this reference (the endpoints rule needs every epsilon = 0 and "
                 "epsilon = 0.03 run; the slopes use all twelve):\n  " + "\n  ".join(missing))
    stats = [read(f"{d}/stats_all.json") for d in dirs]
    clean_norms = [s["clean"]["mean_norm"] for s in stats]
    gpus = sorted({s.get("gpu") for s in stats if s.get("gpu")})

    results, rows = {}, []
    for m, (pc, gc, sign_key, label) in MEASURES.items():
        need = [f"{d}/{value_file(m, pc)}" for d in p_dirs] + [f"{d}/{value_file(m, gc)}" for d in dirs]
        absent = [p for p in need if p not in files]
        if absent:
            results[m] = {"measure": label, "status": "not yet measured", "missing_files": len(absent),
                          "p_condition": pc, "g_condition": gc}
            continue
        p = [value_of(m, read(f"{d}/{value_file(m, pc)}")) for d in p_dirs]
        g = [value_of(m, read(f"{d}/{value_file(m, gc)}")) for d in dirs]
        sign = decision.PUBLISHED_SIGN[sign_key]
        pn, gn = decision.normalize(p, epsilons), decision.normalize(g, epsilons)
        body = effect_summary(p, g, epsilons, sign, clean_norms, a.stage, m)
        adv_norms = None
        if m == "count":
            adv_norms = [adversarial_norm(read(f"{d}/count_rescale.json")) for d in dirs]
            body["norm_ratio_adversarial"] = decision.norm_ratio(adv_norms, epsilons)
            body["adversarial_mean_norms"] = adv_norms
        if m == "topk" and not a.topk_convergence_posted:
            body["pending"] = f"B2's convergence check (week {5 if a.five_run else 4} B2) not yet posted"
        results[m] = {"measure": label, "status": "computed",
                      **({"published_sign": sign} if a.stage == STAGES[0] or m == "topk" else {}), "p_condition": pc,
                      "g_condition": gc, "epsilons": epsilons, "p_values": p, "g_values": g,
                      "p_normalized": list(pn), "g_normalized": list(gn), **body}
        rows += [{"measure": m, "group": grp, "epsilon": e, "run": r, "training_seed": 42 + r,
                  "p_condition": pc, "p_value": pv, "p_normalized": pnv,
                  "g_condition": gc, "g_value": gv, "g_normalized": gnv, "clean_mean_norm": n,
                  "adversarial_mean_norm": "" if adv_norms is None else adv_norms[i]}
                 for i, ((grp, e, r), pv, pnv, gv, gnv, n) in enumerate(zip(group, p, pn, g, gn, clean_norms,
                                                                             strict=True))]

    prefix = "c4" if a.stage == STAGES[0] else "c5"
    tag = f"{g_ref}_ref" if a.stage == STAGES[0] else f"{a.stage}_{a.reference}_ref"
    if a.reference == "ncsa" and a.p_source == "same-run":
        tag += "_same_run"
    p_source = ("P for the epsilon > 0 models from C1's registered values (t4_ref), P for the NCSA models from their "
                f"own fits, G from the {'NCSA' if g_ref == 'ncsa' else g_ref}-reference run" if mixed
                else f"P from the {a.reference}-reference run, G from the five-run {g_ref}-reference run"
                if a.five_run else f"P and G from the {a.reference}-reference run")
    show_source = a.reference == "ncsa" or a.five_run
    a.out.mkdir(parents=True, exist_ok=True)
    summary = {"stage": a.stage, "task": "week 5 C5" if a.five_run else task_name(a.stage), "reference": a.reference,
               **({"g_reference": g_ref, "runs": list(FIVE_RUNS)} if a.five_run else {}),
               "role": (("registered outcome" + (" (five runs)" if a.five_run else "") if a.reference == "t4"
                         else "A7: reported beside the registered outcome")
                        if a.stage == STAGES[0] else "C5: secondary result"),
               "models": [{"group": g, "epsilon": e, "run": r, "dir": d} for (g, e, r), d in zip(group, dirs,
                                                                                                  strict=True)],
               "clean_mean_norms": clean_norms, "gpus": gpus, "level": decision.LEVEL,
               **({"p_source": p_source, "p_dirs": p_dirs} if show_source else {}),
               "status": ("secondary (B2 rechecks the primary only)" if a.stage != STAGES[0]
                          else f"B2 confirmed (against {a.b2_confirmed})" if a.b2_confirmed and a.five_run
                          else f"B2 confirmed (week 4 B2, against {a.b2_confirmed})" if a.b2_confirmed
                          else "to be posted once B2 confirms"),
               **({"count_directional_outcome_registered": False} if a.stage != STAGES[0] else {}), "measures": results}
    (a.out / f"{prefix}_primary_{tag}.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    if rows:
        with (a.out / f"{prefix}_values_{tag}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    plot(a.out / f"{prefix}_slopes_{tag}.png", results, a.reference, a.stage, title)

    lines = [(f"# {title}: decision.py on set (b), {a.stage} "
              f"(ε = 0 baseline: {a.reference} models)"), "",
             f"Role: {summary['role']}. Status: {summary['status']}.", "",
             *([f"Values: {p_source}.", ""] if show_source else []),
             ("Slopes on ε of each condition's values normalized by its own ε = 0 mean; 95% t intervals, "
              f"{len(dirs) - 2} degrees of freedom. Δ is the slope of the per-model difference P - G."), "",
             *(["No directional outcome or scale-share classification is registered for the count at these earlier stages.", ""]
               if a.stage != STAGES[0] else []), *table_lines(results, a.stage)]
    for r in results.values():
        if r.get("outcome") == "uncovered":
            lines += ["", f"**{r['measure']}:** {r['uncovered_reason']}"]
    lines += ["", (f"GPU: {', '.join(gpus) or 'not recorded'}. Figure: {prefix}_slopes_{tag}.png. "
                   f"Per-model values: {prefix}_values_{tag}.csv.")]
    (a.out / f"{prefix}_primary_{tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
