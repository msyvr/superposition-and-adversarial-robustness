"""Week 5 C3, part 2: the 150-epoch TopK refits of set (a)'s epsilon = 0 and epsilon = 5 ResNet-50s at the earlier stages.

The late-decline check (stage_late_decline.py) found, at every stage, that the two models' k = 16 declines over epochs
41 to 50 differ by more than the seed spread and that the direction could move the interval across zero, so the rule
of docs/prereg.md, December 5, 2026 (applied by the December 15 section, #105) calls for these refits. Monica
(December 16, Slack): run them at all three stages, both conditions, both seeds, k = 16, and report them beside the
50-epoch readings, with the checks and the chronology disclosed.

As week 4 B2's set (b) refit (scripts/set_b/week4_b2/b2_topk_refit.py, #52): one k = 16 TopK fit of 150 epochs per
model, condition and seed, scored on every row after every epoch (topk.fit_topk's track_error), so the same fit gives
its error at epoch 50 and at epoch 150, on one platform. The inputs are set_a_measure.py's own: the same images,
model loading, stage extraction and 490,000-row sample (seed 0), the condition applied to the sample as model_topk
applies it, and the rescale's reference norm read from the epsilon = 0 model's stats.json. topk.py v2 with
max_epochs = 150 and every other setting at its default.

Reported per stage and condition: the ratio of the epsilon = 5 error to the epsilon = 0 error (the form the normalized
slopes read) and the difference, at epoch 50 and at 150, each the mean over the two seeds; and each fit's epoch-50
error beside the 50-epoch run's fit at the same seed, as a check on the platform and the inputs.

Run on the registered platform (Colab NVIDIA A100-SXM4-40GB, torch 2.11.0+cu130, TF32 off), from the repository
root, with HF_TOKEN set:
  python scripts/set_a/week5_c3/stage_refit.py --stage layer3 --out-dir <a folder that survives a disconnect>
Writes stage_refit_<stage>.json to --out-dir after each fit (a rerun skips finished fits), and stage_refit_<stage>.md
once all eight are done. --report-only rebuilds the .md from the .json. Nothing is written to the Hub.
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "set_a" / "week3_c6"))
sys.path.insert(0, str(ROOT / "src"))

ARCH = "resnet50"
STAGES = ("layer3", "layer2", "layer1")
MODELS = (0, 5)                      # l2 epsilon: the series' lowest and highest
CONDITIONS = ("standardize", "rescale")
SEEDS = (1001, 1002)
K = 16
ROWS = 490000
EPOCHS = 150
COMPARE_AT = (50, EPOCHS)


def fit_key(eps: int, condition: str, seed: int) -> str:
    return f"eps{eps}_{condition}_s{seed}"


def one_fit(x, condition: str, reference_norm, seed: int, device) -> dict:
    """One k = 16 fit on the sampled rows x [n, channels, 1], the condition applied as model_topk applies it."""
    from iuha.measures import topk
    from iuha.measures.count import apply_condition, to_rows
    xc, info = apply_condition(x, condition, reference_norm if condition == "rescale" else None)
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


def run_epoch50_errors(hub, stage: str) -> dict:
    """The 50-epoch run's k = 16 error per fit, {eps: {condition: {seed: error}}}, for the platform check."""
    import set_a_measure as sam
    out = {}
    for eps in MODELS:
        d = sam.result_dir(ARCH, eps, stage)
        out[eps] = {}
        for c in CONDITIONS:
            rec = hub.read_json(f"{d}/{sam.topk_file(c, ROWS)}")
            out[eps][c] = {f["seed"]: f["error"] for f in rec["fits"] if f["k"] == K}
    return out


def summarize(state: dict) -> dict:
    """Per condition: the epsilon 5 / epsilon 0 ratio and difference at epochs 50 and 150 (means over seeds)."""
    fits = state["fits"]
    rows = []
    for c in CONDITIONS:
        def mean_at(eps, epoch, c=c):
            return statistics.mean(fits[fit_key(eps, c, s)]["error_at"][str(epoch)] for s in SEEDS)
        at = {e: {"eps0": mean_at(0, e), "eps5": mean_at(5, e)} for e in COMPARE_AT}
        for e in COMPARE_AT:
            at[e]["ratio"] = at[e]["eps5"] / at[e]["eps0"]
            at[e]["difference"] = at[e]["eps5"] - at[e]["eps0"]
        checks = {f"eps{eps}_s{s}": {"refit_epoch50": fits[fit_key(eps, c, s)]["error_at"]["50"],
                                     "run_epoch50": state["run_epoch50"][str(eps)][c][str(s)]}
                  for eps in MODELS for s in SEEDS}
        for v in checks.values():
            v["relative_difference"] = (v["refit_epoch50"] - v["run_epoch50"]) / v["run_epoch50"]
        rows.append({"condition": c, "at": {str(e): v for e, v in at.items()},
                     "ratio_change": at[EPOCHS]["ratio"] - at[50]["ratio"],
                     "ratio_moved": ("down" if at[EPOCHS]["ratio"] < at[50]["ratio"] else
                                     "up" if at[EPOCHS]["ratio"] > at[50]["ratio"] else "not at all"),
                     "epoch50_check": checks})
    return {"stage": state["stage"], "conditions": rows}


def markdown(summary: dict, state: dict) -> str:
    s = summary["stage"]
    lines = [f"# Week 5 C3, part 2: set (a)'s ResNet-50s at {s}, the 150-epoch TopK refits (k = 16)", "",
             (f"ε = 0 and ε = 5, both conditions, seeds 1001 and 1002, on the {ROWS:,}-row sample; each fit scored on "
              "every sampled row after every epoch. The ratio is ε = 5's error over ε = 0's, the form the normalized "
              "slopes read; values are means over the two seeds. Run because the late-decline check's two conditions "
              f"hold (stage_late_decline_{s}.md); Monica, December 16."), "",
             ("| condition | ε = 0, epoch 50 | ε = 5, epoch 50 | ratio, 50 | ε = 0, epoch 150 | ε = 5, epoch 150 | "
             "ratio, 150 | ratio moved |"),
             "| --- " * 8 + "|"]
    for r in summary["conditions"]:
        a, b = r["at"]["50"], r["at"][str(EPOCHS)]
        lines.append(f"| {r['condition']} | {a['eps0']:.5f} | {a['eps5']:.5f} | {a['ratio']:.4f} | {b['eps0']:.5f} | "
                     f"{b['eps5']:.5f} | {b['ratio']:.4f} | {r['ratio_moved']} ({r['ratio_change']:+.4f}) |")
    lines += ["", ("Check: each refit's error at epoch 50 beside the 50-epoch run's fit at the same model, condition and "
              "seed (relative difference)."), "", "| condition | " +
              " | ".join(f"ε {e}, seed {sd}" for e in MODELS for sd in SEEDS) + " |", "| --- " * 5 + "|"]
    for r in summary["conditions"]:
        lines.append(f"| {r['condition']} | " + " | ".join(
            f"{v['refit_epoch50']:.5f} vs {v['run_epoch50']:.5f} ({v['relative_difference']:+.2%})"
            for v in r["epoch50_check"].values()) + " |")
    p = state["platform"]
    lines += ["", f"Platform: {p['gpu']}, torch {p['torch']}, TF32 off; code at {p.get('commit', 'see the PR')}.", ""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=STAGES)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--work", type=Path, default=Path.home() / "set_a_work")
    ap.add_argument("--commit", default=None, help="the repository commit the run uses, for the record")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    out = a.out_dir / f"stage_refit_{a.stage}.json"
    state = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {"stage": a.stage, "fits": {}}
    todo = [(e, c, s) for e in MODELS for c in CONDITIONS for s in SEEDS if fit_key(e, c, s) not in state["fits"]]

    if not a.report_only and todo:
        import set_a_measure as sam
        import torch

        from iuha.measures import count
        if not torch.cuda.is_available():
            sys.exit("no GPU")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        device = torch.device("cuda")
        token = sam.base.hf_token()
        hub = sam.Hub(token, a.work)
        platform = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "allow_tf32": False,
                    "commit": a.commit}
        if state.get("platform") and state["platform"]["gpu"] != platform["gpu"]:
            sys.exit(f"earlier fits ran on {state['platform']['gpu']}, this machine is {platform['gpu']}")
        state["platform"] = platform
        state["run_epoch50"] = {str(e): {c: {str(s): v for s, v in d.items()} for c, d in cs.items()}
                                for e, cs in run_epoch50_errors(hub, a.stage).items()}
        reference = hub.read_json(f"{sam.result_dir(ARCH, 0, a.stage)}/stats.json")["clean"]["mean_norm"]
        state["reference_norm"] = reference
        print(f"{platform['gpu']}; torch {platform['torch']}; TF32 off; stage {a.stage}; "
              f"reference mean norm {reference:.4f}; {len(todo)} fits to run", flush=True)
        images, _labels, _ids = sam.base.load_subset_images(token, a.work)
        t0 = time.perf_counter()
        for eps in MODELS:
            mine = [(c, s) for e, c, s in todo if e == eps]
            if not mine:
                continue
            model, info = sam.base.load_model(token, ARCH, eps, a.work)
            wrapped = count.load_for_measurement(sam.normalized(model).to(device))
            acts = count.extract_activations(wrapped, images, f"net.{a.stage}", batch_size=100)
            del wrapped, model
            torch.cuda.empty_cache()
            x, sampled = sam.sample_rows(acts, ROWS)
            del acts
            state["row_sample"] = sampled
            for c, s in mine:
                print(f"eps {eps} | {c} | seed {s} | {EPOCHS} epochs", flush=True)
                state["fits"][fit_key(eps, c, s)] = {"l2_epsilon": eps, "checkpoint": info,
                                                     **one_fit(x, c, reference, s, device)}
                a.out_dir.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8")
                f = state["fits"][fit_key(eps, c, s)]
                print(f"  error at 50 {f['error_at']['50']:.5f}, at 150 {f['error_at'][str(EPOCHS)]:.5f} | "
                      f"{(time.perf_counter() - t0) / 60:.0f} min", flush=True)
            del x

    missing = [fit_key(e, c, s) for e in MODELS for c in CONDITIONS for s in SEEDS
               if fit_key(e, c, s) not in state["fits"]]
    if missing:
        print(f"not all fits done ({len(missing)} missing); rerun to finish")
        return 1
    summary = summarize(state)
    state["summary"] = summary
    out.write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8")
    md = markdown(summary, state)
    (a.out_dir / f"stage_refit_{a.stage}.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
