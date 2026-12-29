"""Week 10 M: the 150-epoch TopK refits of the CIFAR-10 ResNet-50s at epsilon = 0 and epsilon = 1.0, run only if
late_decline.py (this folder) finds that both conditions of the late-decline rule hold (docs/prereg.md, December 22,
using the December 5 check).

As set (a)'s stage refits (week 5 C3, part 2): one k = 16 TopK fit of 150 epochs per model, condition and seed, scored
on every row after every epoch (topk.fit_topk's track_error), so the same fit gives its error at epoch 50 and at epoch
150, on one platform. The inputs are measure.py's: the same images, pinned loading, layer4 extraction and all 160,000
rows, the condition applied as model_topk applies it, and the rescale's reference norm read from the epsilon = 0
model's stats.json. topk.py v2 with max_epochs = 150 and every other setting at its default.

Reported per condition: the ratio of the epsilon = 1.0 error to the epsilon = 0 error (the form the normalized slopes
read) and the difference, at epoch 50 and at 150, each the mean over the two seeds; and each fit's epoch-50 error
beside the 50-epoch run's fit at the same seed, as a check on the platform and the inputs.

On the registered platform (Colab NVIDIA A100-SXM4-40GB, torch 2.11.0+cu130, TF32 off), from the repository root, with
HF_TOKEN set:
  python scripts/set_a/week10_m_cifar10_resnet50/refit.py --model-dir <folder> --out-dir <a folder that survives a
      disconnect> --commit <the commit the run uses>
Writes refit.json to --out-dir after each fit (a rerun skips finished fits), and refit.md once all eight are done.
--report-only rebuilds the .md from the .json. Nothing is written to the Hub.
"""

import argparse
import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "set_a" / "week3_c6"))
sys.path.insert(0, str(ROOT / "src"))

_spec = importlib.util.spec_from_file_location("week10_m_measure", HERE / "measure.py")
m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m)

MODELS = ("0", "1.0")                # l2 epsilon: the series' lowest and highest
CONDITIONS = ("standardize", "rescale")
SEEDS = (1001, 1002)
K = 16
EPOCHS = 150
COMPARE_AT = (50, EPOCHS)


def fit_key(eps: str, condition: str, seed: int) -> str:
    return f"eps{eps}_{condition}_s{seed}"


def one_fit(acts, condition: str, reference_norm, seed: int, device) -> dict:
    """One k = 16 fit on every row of acts [images, channels, positions], the condition applied as model_topk does."""
    from iuha.measures import topk
    from iuha.measures.count import apply_condition, to_rows
    xc, info = apply_condition(acts, condition, reference_norm if condition == "rescale" else None)
    rows = to_rows(xc)
    del xc
    cfg = topk.TopKConfig(max_epochs=EPOCHS)
    _, rec = topk.fit_topk(rows, K, seed, cfg, device, track_error=True)
    errors = [s["error"] for s in rec["epoch_scores"]]
    if len(errors) != EPOCHS:
        raise RuntimeError(f"expected {EPOCHS} scored epochs, got {len(errors)}")
    return {"k": K, "seed": seed, "condition": condition, "transform": info, "rows": rows.shape[0],
            "topk_version": topk.VERSION, "config": {"max_epochs": EPOCHS, "stop_early": cfg.stop_early},
            "error_at": {str(e): errors[e - 1] for e in COMPARE_AT}, "epoch_errors": errors,
            "epoch_losses": rec["epoch_losses"], "epoch_dead_latents": rec["epoch_dead_latents"],
            "seconds": rec["seconds"]}


def run_epoch50_errors(read) -> dict:
    """The 50-epoch run's k = 16 error per fit, {eps: {condition: {seed: error}}}, for the platform check."""
    out = {}
    for eps in MODELS:
        out[eps] = {}
        for c in CONDITIONS:
            rec = read(f"{m.result_dir(eps)}/topk_{c}.json")
            out[eps][c] = {str(f["seed"]): f["error"] for f in rec["fits"] if f["k"] == K}
    return out


def summarize(state: dict) -> dict:
    """Per condition: the epsilon 1.0 / epsilon 0 ratio and difference at epochs 50 and 150 (means over seeds)."""
    fits = state["fits"]
    lo, hi = MODELS
    rows = []
    for c in CONDITIONS:
        def mean_at(eps, epoch, c=c):
            return statistics.mean(fits[fit_key(eps, c, s)]["error_at"][str(epoch)] for s in SEEDS)
        at = {e: {"low": mean_at(lo, e), "high": mean_at(hi, e)} for e in COMPARE_AT}
        for e in COMPARE_AT:
            at[e]["ratio"] = at[e]["high"] / at[e]["low"]
            at[e]["difference"] = at[e]["high"] - at[e]["low"]
        checks = {f"eps{eps}_s{s}": {"refit_epoch50": fits[fit_key(eps, c, s)]["error_at"]["50"],
                                     "run_epoch50": state["run_epoch50"][eps][c][str(s)]}
                  for eps in MODELS for s in SEEDS}
        for v in checks.values():
            v["relative_difference"] = (v["refit_epoch50"] - v["run_epoch50"]) / v["run_epoch50"]
        rows.append({"condition": c, "at": {str(e): v for e, v in at.items()},
                     "ratio_change": at[EPOCHS]["ratio"] - at[50]["ratio"],
                     "ratio_moved": ("down" if at[EPOCHS]["ratio"] < at[50]["ratio"] else
                                     "up" if at[EPOCHS]["ratio"] > at[50]["ratio"] else "not at all"),
                     "epoch50_check": checks})
    return {"conditions": rows}


def markdown(summary: dict, state: dict) -> str:
    lines = ["# Week 10 M: the CIFAR-10 ResNet-50s at layer4, the 150-epoch TopK refits (k = 16)", "",
             ("ε = 0 and ε = 1.0, both conditions, seeds 1001 and 1002, on all 160,000 rows; each fit scored on every "
              "row after every epoch. The ratio is ε = 1.0's error over ε = 0's, the form the normalized slopes read; "
              "values are means over the two seeds. Run because the late-decline check's two conditions hold "
              "(late_decline.md)."), "",
             ("| condition | ε = 0, epoch 50 | ε = 1.0, epoch 50 | ratio, 50 | ε = 0, epoch 150 | ε = 1.0, epoch 150 | "
              "ratio, 150 | ratio moved |"),
             "| --- " * 8 + "|"]
    for r in summary["conditions"]:
        a, b = r["at"]["50"], r["at"][str(EPOCHS)]
        lines.append(f"| {r['condition']} | {a['low']:.5f} | {a['high']:.5f} | {a['ratio']:.4f} | {b['low']:.5f} | "
                     f"{b['high']:.5f} | {b['ratio']:.4f} | {r['ratio_moved']} ({r['ratio_change']:+.4f}) |")
    lines += ["", ("Check: each refit's error at epoch 50 beside the 50-epoch run's fit at the same model, condition and "
                   "seed (relative difference)."), "",
              "| condition | " + " | ".join(f"ε {e}, seed {sd}" for e in MODELS for sd in SEEDS) + " |",
              "| --- " * 5 + "|"]
    for r in summary["conditions"]:
        lines.append(f"| {r['condition']} | " + " | ".join(
            f"{v['refit_epoch50']:.5f} vs {v['run_epoch50']:.5f} ({v['relative_difference']:+.2%})"
            for v in r["epoch50_check"].values()) + " |")
    p = state["platform"]
    lines += ["", f"Platform: {p['gpu']}, torch {p['torch']}, TF32 off; code at {p.get('commit') or 'see the PR'}.",
              ""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path, help="the folder holding the four pinned .pt files")
    ap.add_argument("--cifar-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--work", type=Path, default=Path.home() / "set_a_work")
    ap.add_argument("--commit", default=None, help="the repository commit the run uses, for the record")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    out = a.out_dir / "refit.json"
    state = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {"fits": {}}
    todo = [(e, c, s) for e in MODELS for c in CONDITIONS for s in SEEDS if fit_key(e, c, s) not in state["fits"]]

    if not a.report_only and todo:
        if a.model_dir is None:
            ap.error("--model-dir is needed to fit")
        import set_a_measure as sam
        import torch

        from iuha.measures import count
        if not torch.cuda.is_available():
            sys.exit("no GPU")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        gpu = torch.cuda.get_device_name(0)
        m.check_platform(gpu, torch.__version__)
        device = torch.device("cuda")
        loader = m._loader()
        hub = sam.Hub(sam.base.hf_token(), a.work)
        platform = {"gpu": gpu, "torch": torch.__version__, "allow_tf32": False, "commit": a.commit}
        state["platform"] = platform
        state["run_epoch50"] = run_epoch50_errors(hub.read_json)
        reference = hub.read_json(f"{m.result_dir('0')}/stats.json")["clean"]["mean_norm"]
        state["reference_norm"] = reference
        print(f"{gpu}; torch {platform['torch']}; TF32 off; reference mean norm {reference:.4f}; "
              f"{len(todo)} fits to run", flush=True)
        images, _labels = loader.load_test_set(a.cifar_dir, a.work)
        t0 = time.perf_counter()
        for eps in MODELS:
            mine = [(c, s) for e, c, s in todo if e == eps]
            if not mine:
                continue
            model, info = loader.load_model(a.model_dir, eps)       # size and SHA-256 checked before unpickling
            wrapped = count.load_for_measurement(m.normalized(model, loader).to(device))
            acts = count.extract_activations(wrapped, images, f"net.{m.STAGE}", batch_size=100)
            m.check_rows(acts)
            del wrapped, model
            torch.cuda.empty_cache()
            for c, s in mine:
                print(f"eps {eps} | {c} | seed {s} | {EPOCHS} epochs", flush=True)
                state["fits"][fit_key(eps, c, s)] = {"l2_epsilon": eps, "checkpoint": info,
                                                     **one_fit(acts, c, reference, s, device)}
                a.out_dir.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8")
                f = state["fits"][fit_key(eps, c, s)]
                print(f"  error at 50 {f['error_at']['50']:.5f}, at 150 {f['error_at'][str(EPOCHS)]:.5f} | "
                      f"{(time.perf_counter() - t0) / 60:.0f} min", flush=True)
            del acts

    missing = [fit_key(e, c, s) for e in MODELS for c in CONDITIONS for s in SEEDS
               if fit_key(e, c, s) not in state["fits"]]
    if missing:
        print(f"not all fits done ({len(missing)} missing); rerun to finish")
        return 1
    summary = summarize(state)
    state["summary"] = summary
    out.write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8")
    md = markdown(summary, state)
    (a.out_dir / "refit.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
