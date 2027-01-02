"""Week 5 C3: the report for set (a)'s earlier stages (layer3, layer2, layer1), with descriptive slopes.

The December 15 section of docs/prereg.md registers no direction at these stages, so their decision.py slopes are
descriptions of the series, not within-series outcomes: this report gives R_P, R_G, Δ and the norm ratio, and assigns
no outcome. It reads the same Hugging Face records as `set_a_measure.py --report --stage ...` and writes the same files
(set_a_<arch>_<stage>[_rows<N>].{json,md,csv} in this folder), with the outcome, its share and models left out.

set_a_measure.py is left unchanged: it is one of the sources the full-ε execution code is pinned on (#104), so the
earlier-stage report lives here instead. Layer4 (week 3 C6) and the l-inf series keep set_a_measure.py's report.

From the repository root, HF_TOKEN set (reads only):
  python scripts/set_a/week5_c3/stage_report.py --stage layer3 --topk-rows 490000
"""

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "set_a" / "week3_c6"))
sys.path.insert(0, str(ROOT / "src"))

import set_a_measure as sam

STAGES = ("layer3", "layer2", "layer1")
READING = ("a description: four models, one per epsilon; no direction is registered at this stage "
           "(docs/prereg.md, December 15), so no outcome is assigned")


def report(a, hub) -> None:
    from iuha import decision
    stage = a.stage
    if stage not in STAGES:
        raise ValueError(f"{stage}: this report covers the earlier stages {STAGES}; layer4 uses set_a_measure.py")
    series = sam.series_epsilons("l2")
    missing = [p for eps in series for p in sam.files_for(a.arch, eps, stage, a.topk_rows) if p not in hub.files]
    if missing:
        sys.exit("results missing:\n  " + "\n  ".join(missing))
    rec = {eps: {Path(p).stem.split("_rows")[0]: hub.read_json(p)
                 for p in sam.files_for(a.arch, eps, stage, a.topk_rows)} for eps in series}
    eps = list(series)
    norms = [rec[e]["stats"]["clean"]["mean_norm"] for e in eps]
    values = {f"count_{c}": [rec[e][f"count_{c}"]["count"] for e in eps] for c in sam.COUNT_CONDITIONS}
    for c in sam.TOPK_CONDITIONS:
        for k in ("8", "16", "32"):
            values[f"topk_{c}_k{k}"] = [rec[e][f"topk_{c}"]["error"][k] for e in eps]

    outcomes = {}
    for name, p_key, g_key, sign_key in (("count", "count_raw", "count_rescale", "count"),
                                         ("topk", "topk_standardize_k16", "topk_rescale_k16", "topk")):
        try:
            r = decision.activation_outcome(values[p_key], values[g_key], eps, decision.PUBLISHED_SIGN[sign_key],
                                            norms)
            outcomes[name] = {"p": p_key, "g": g_key, "r_p": vars(r.r_p), "r_g": vars(r.r_g),
                              "delta": vars(r.delta), "norm_ratio": r.norm_ratio}
        except decision.UncoveredOutcome as err:   # the slopes themselves are still unavailable then
            outcomes[name] = {"p": p_key, "g": g_key, "uncovered": str(err)}

    summary = {"arch": a.arch, "stage": stage, "epsilons": eps, "reading": READING,
               **({"topk_rows": a.topk_rows} if a.topk_rows else {}),
               "clean_mean_norms": norms, "top1_accuracy": [rec[e]["stats"]["top1_accuracy"] for e in eps],
               "values": values, "outcomes": outcomes, "gpus": sorted({rec[e]["stats"]["gpu"] for e in eps})}
    out = a.out or HERE
    name = f"set_a_{a.arch}_{stage}" + (f"_rows{a.topk_rows}" if a.topk_rows is not None else "")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    with (out / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["l2_epsilon", "top1_accuracy", "clean_mean_norm", *values])
        for i, e in enumerate(eps):
            w.writerow([e, summary["top1_accuracy"][i], norms[i], *(v[i] for v in values.values())])

    def iv(d):
        return f"{d['estimate']:+.4f} [{d['low']:+.4f}, {d['high']:+.4f}]"
    lines = [f"# Set (a), {a.arch}, stage {stage}: week 5 C3", "",
             ("| l2 ε | top-1 % | mean norm | count raw | count rescale | count standardize | "
              "TopK std k=8 / 16 / 32 | TopK rescale k=8 / 16 / 32 |"),
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for i, e in enumerate(eps):
        ts = " / ".join(f"{values[f'topk_standardize_k{k}'][i]:.4f}" for k in ("8", "16", "32"))
        tr = " / ".join(f"{values[f'topk_rescale_k{k}'][i]:.4f}" for k in ("8", "16", "32"))
        lines.append(f"| {e} | {summary['top1_accuracy'][i]:.2f} | {norms[i]:.4f} | {values['count_raw'][i]:.2f} | "
                     f"{values['count_rescale'][i]:.2f} | {values['count_standardize'][i]:.2f} | {ts} | {tr} |")
    lines += ["", "## decision.py slopes (four models and no seeds: descriptions)", "",
              ("No direction is registered at this stage (docs/prereg.md, December 15), so these slopes describe "
               "the series; they are not within-series outcomes."), "",
              "| measure | P | G | R_P | R_G | Δ | norm ratio |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for measure, o in outcomes.items():
        if "uncovered" in o:
            lines.append(f"| {measure} | {o['p']} | {o['g']} | uncovered: {o['uncovered']} | | | |")
        else:
            lines.append(f"| {measure} | {o['p']} | {o['g']} | {iv(o['r_p'])} | {iv(o['r_g'])} | {iv(o['delta'])} | "
                         f"{o['norm_ratio']:.4f} |")
    lines += ["", f"GPU: {', '.join(summary['gpus'])}. Two seeds per value (config.toml [seeds] autoencoder s1, s2)."]
    (out / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", choices=("resnet50", "resnet18"), default="resnet50")
    ap.add_argument("--stage", choices=STAGES, required=True)
    ap.add_argument("--topk-rows", type=int, default=490000, help="the TopK row sample the stage was measured with")
    ap.add_argument("--out", type=Path, default=None, help="default: this folder")
    ap.add_argument("--work", type=Path, default=Path.home() / "set_a_work")
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    report(a, sam.Hub(sam.base.hf_token(), a.work))


if __name__ == "__main__":
    main()
