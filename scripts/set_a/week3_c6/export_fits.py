"""Week 3 C6: copy set (a)'s per-seed values and the TopK fits' per-epoch losses from Hugging Face into the repository.

set_a_measure.py uploads one file per model, measure and condition to algoverse-iua/week2-c1-checkpoints under
set_a_c6/<arch>/eps_<e>/<stage>/; its --report keeps only the two-seed means. This script writes, next to the report:
  * set_a_c6_<arch>_per_seed.csv: every fit's value (the count per seed and condition; the TopK error per seed,
    condition and k, with the epochs run, the 1 percent rule's epoch and the dead latents);
  * set_a_c6_<arch>_topk_k16_epochs.json: the k = 16 fits' per-epoch reconstruction and auxiliary losses, dead
    latents and scores, per model, condition and seed (the late-decline check, week 5 B2).
Nothing is recomputed: the values are copied from the uploaded files, and each two-seed mean is checked against the
file's own mean. --stage writes set_a_<arch>_<stage>_* to scripts/set_a/week5_c3/ instead (week 5 C3).

From the repository root, HF_TOKEN set (no GPU):
  uv run --with huggingface_hub python scripts/set_a/week3_c6/export_fits.py
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS_REPO = "algoverse-iua/week2-c1-checkpoints"
EPSILONS = (0, 1, 3, 5)
COUNT_CONDITIONS = ("raw", "rescale", "standardize")
TOPK_CONDITIONS = ("standardize", "rescale")
EPOCH_KEYS = ("epochs_run", "rule_epoch", "epoch_losses", "epoch_aux_losses", "epoch_dead_latents", "epoch_scores")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", choices=("resnet50", "resnet18"), default="resnet50")
    ap.add_argument("--stage", default="layer4")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("set HF_TOKEN")
    from huggingface_hub import hf_hub_download

    def read(path):
        return json.loads(Path(hf_hub_download(RESULTS_REPO, path, repo_type="model", token=token))
                          .read_text(encoding="utf-8"))

    if a.stage == "layer4":
        out, stem = a.out or HERE, f"set_a_c6_{a.arch}"
    else:
        out, stem = a.out or ROOT / "scripts" / "set_a" / "week5_c3", f"set_a_{a.arch}_{a.stage}"

    rows, epochs = [], {}
    for eps in EPSILONS:
        d = f"set_a_c6/{a.arch}/eps_{eps}/{a.stage}"
        for cond in COUNT_CONDITIONS:
            r = read(f"{d}/count_{cond}.json")
            if len(r["fit_counts"]) != len(r["seeds"]):
                sys.exit(f"{d}/count_{cond}.json: {len(r['fit_counts'])} counts for {len(r['seeds'])} seeds")
            if abs(sum(r["fit_counts"]) / len(r["fit_counts"]) - r["count"]) > 1e-9 * max(1.0, abs(r["count"])):
                sys.exit(f"{d}/count_{cond}.json: the per-seed counts do not average to its count")
            rows += [{"l2_epsilon": eps, "measure": "count", "condition": cond, "k": "", "seed": s, "value": v,
                      "epochs_run": "", "rule_epoch": "", "dead_latents": ""}
                     for s, v in zip(r["seeds"], r["fit_counts"], strict=True)]
        for cond in TOPK_CONDITIONS:
            r = read(f"{d}/topk_{cond}.json")
            for k, mean in r["error"].items():
                fits = [f for f in r["fits"] if str(f["k"]) == k]
                if abs(sum(f["error"] for f in fits) / len(fits) - mean) > 1e-12:
                    sys.exit(f"{d}/topk_{cond}.json: the k = {k} fits do not average to its error")
            for f in r["fits"]:
                fit = f.get("fit", {})
                rows.append({"l2_epsilon": eps, "measure": "topk", "condition": cond, "k": f["k"], "seed": f["seed"],
                             "value": f["error"], "epochs_run": fit.get("epochs_run", ""),
                             "rule_epoch": "" if fit.get("rule_epoch") is None else fit["rule_epoch"],
                             "dead_latents": f.get("dead_latents", "")})
                if str(f["k"]) == "16":
                    epochs.setdefault(f"eps_{eps}", {}).setdefault(cond, {})[str(f["seed"])] = {
                        key: fit.get(key) for key in EPOCH_KEYS}
        print(f"eps {eps}: read", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    with (out / f"{stem}_per_seed.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / f"{stem}_topk_k16_epochs.json").write_text(json.dumps(
        {"arch": a.arch, "stage": a.stage, "source": f"{RESULTS_REPO}: set_a_c6/{a.arch}/eps_<e>/{a.stage}/topk_*.json",
         "models": epochs}, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {stem}_per_seed.csv ({len(rows)} fits) and {stem}_topk_k16_epochs.json in {out}")


if __name__ == "__main__":
    main()
