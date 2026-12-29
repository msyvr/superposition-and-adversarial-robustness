"""Week 10 M: MadryLab's CIFAR-10 ResNet-50s (l2 epsilon 0, 0.25, 0.5, 1.0), measured as docs/prereg.md's December 22
section registers them (week 9 B0, part 1, #113).

Set (a)'s settings at the deepest stage, on clean inputs, exactly as set_a_measure.py (scripts/set_a/week3_c6) applies
them to the ImageNet series; its functions are reused here, not copied:
  * the 10,000 CIFAR-10 test images, all of them, preprocessed as #101's loader does (the library's CIFAR-10 mean and
    std, no resizing);
  * the stage is layer4: 2,048 channels at 4 x 4 positions, 160,000 rows, all used by both measures;
  * the count (count.py v2) raw, under the global rescale and standardized, and the TopK error (topk.py v2) at k = 8,
    16 and 32, standardized and under the global rescale, every fit running all 50 epochs;
  * two autoencoder seeds (config.toml [seeds] autoencoder, s1 and s2);
  * the global rescale's reference is this series' own epsilon = 0 mean norm;
  * clean top-1 beside each model.

Each checkpoint goes through #101's loader: its size and SHA-256 are checked against checkpoints.json before it is
unpickled. Before any model is measured, every model's clean top-1 is checked against its published value (within 1
point, week 7's convention); a failure stops the run with nothing written. The section fixes one platform: an NVIDIA A100-SXM4-40GB with
PyTorch 2.11.0+cu130 and TF32 off. The run stops before loading anything on any other GPU or PyTorch.

Results go to Hugging Face (algoverse-iua/week2-c1-checkpoints) under set_a_c6/cifar10_resnet50/eps_<e>/layer4/ as they
finish, and a rerun skips finished files. Then, with no GPU:
  late_decline.py (this folder) runs the TopK late-decline check before the TopK reading;
  --report writes cifar10_resnet50_layer4.json, .md and .csv beside this script: each measure's R_P, R_G and Δ with
  their 95 percent t intervals and each interval's side, for the sign-call rule of the December 5 section.

From the repository root (Colab: see README.md), HF_TOKEN set to a token that can write to algoverse-iua:
  python scripts/set_a/week10_m_cifar10_resnet50/measure.py --model-dir <folder with the four .pt files>
  python scripts/set_a/week10_m_cifar10_resnet50/measure.py --report
"""

import argparse
import csv
import importlib.util
import json
import sys
import time
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "set_a" / "week3_c6"))
sys.path.insert(0, str(ROOT / "src"))

SERIES = "cifar10_resnet50"
STAGE = "layer4"
LABELS = ("0", "0.25", "0.5", "1.0")             # #101's epsilon labels, epsilon = 0 first
GPU = "NVIDIA A100-SXM4-40GB"                     # the December 22 section's one platform
TORCH = "2.11.0+cu130"
ROWS = 10_000 * 16
COUNT_CONDITIONS = ("raw", "rescale", "standardize")
TOPK_CONDITIONS = ("standardize", "rescale")
SECTION = "docs/prereg.md, December 22, 2026 (week 9 B0, part 1, #113)"


def _loader():
    """#101's loader, loaded by path under its own module name."""
    spec = importlib.util.spec_from_file_location(
        "cifar10_resnet50_loader", ROOT / "scripts" / "set_a" / "week9_cifar10_resnet50" / "cifar10_resnet50.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def result_dir(label: str) -> str:
    if label not in LABELS:
        raise ValueError(f"unknown epsilon label {label!r}; use one of {LABELS}")
    return f"set_a_c6/{SERIES}/eps_{label}/{STAGE}"


def files_for(label: str) -> list[str]:
    d = result_dir(label)
    return ([f"{d}/stats.json"] + [f"{d}/count_{c}.json" for c in COUNT_CONDITIONS]
            + [f"{d}/topk_{c}.json" for c in TOPK_CONDITIONS])


def check_platform(gpu: str, torch_version: str) -> None:
    """The registered platform, or stop before anything is loaded."""
    if gpu != GPU:
        sys.exit(f"GPU is {gpu!r}; the December 22 section measures this series on {GPU!r} only "
                 "(disconnect and reconnect for another card)")
    if torch_version != TORCH:
        sys.exit(f"PyTorch is {torch_version}; the section registers {TORCH}")


def check_rows(acts) -> None:
    if tuple(acts.shape) != (10_000, 2048, 16):
        raise ValueError(f"layer4 activations are {tuple(acts.shape)}, expected (10000, 2048, 16)")


def normalized(model, loader):
    """The classifier with #101's CIFAR-10 normalizer in front, taking uint8 images; the stage is net.layer4."""
    from torch import nn

    class Normalized(nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, x):
            return self.net(loader.normalize(x))

    return Normalized(model)


def check_accuracies(a, hub, loader, images, labels, device) -> dict:
    """The loader check, for every model not yet measured, before any of them is: clean top-1 within 1 point of the
    published value. A model that fails stops the run with nothing written, so the series is not measured until its
    loader is fixed (the December 22 section)."""
    import set_a_measure as sam
    import torch
    out, failed = {}, []
    for label in LABELS:
        if f"{result_dir(label)}/stats.json" in hub.files:
            continue
        model, _ = loader.load_model(a.model_dir, label)
        top1 = sam.accuracy(normalized(model, loader).to(device).eval(), images, labels, device)
        published = loader.MODELS[label][1]
        out[label] = (top1, published)
        ok = loader.accuracy_gate(top1, published)
        print(f"eps {label}: clean top-1 {top1:.2f}% (published {published:.2f}%, {top1 - published:+.2f} points)"
              f"{'' if ok else '  FAILS the 1-point check'}", flush=True)
        if not ok:
            failed.append(label)
        del model
        torch.cuda.empty_cache()
    if failed:
        sys.exit(f"eps {', '.join(failed)} failed the loader check: nothing written; post it, and fix the loader "
                 "before this series is measured")
    return out


def measure(a, hub, seeds) -> None:
    import set_a_measure as sam
    import torch

    from iuha.measures import count
    loader = _loader()
    topk = sam.load_topk()
    if not torch.cuda.is_available():
        sys.exit("no GPU")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    gpu = torch.cuda.get_device_name(0)
    check_platform(gpu, torch.__version__)
    device = torch.device("cuda")
    print(f"GPU: {gpu}; torch {torch.__version__}; TF32 off; count {count.VERSION}; topk {topk.VERSION}; "
          f"seeds {seeds}; stage {STAGE}", flush=True)
    images, labels = loader.load_test_set(a.cifar_dir, a.work)
    if len(images) != 10_000:
        sys.exit(f"{len(images)} test images, expected 10,000")
    accuracies = check_accuracies(a, hub, loader, images, labels, device)
    s1, s2 = seeds
    reference = None
    t0 = time.perf_counter()
    for label in LABELS:                          # epsilon = 0 first: its mean norm is the rescale's reference
        d = result_dir(label)
        todo = [p for p in files_for(label) if p not in hub.files]
        if not todo:
            if label == "0":
                reference = hub.read_json(f"{d}/stats.json")["clean"]["mean_norm"]
            print(f"eps {label}: all done", flush=True)
            continue
        print(f"\n=== {SERIES} l2 eps {label}, {STAGE} ===", flush=True)
        model, info = loader.load_model(a.model_dir, label)     # size and SHA-256 checked before unpickling
        wrapped = count.load_for_measurement(normalized(model, loader).to(device))
        record = {"series": SERIES, "arch": "resnet50 (CIFAR)", "l2_epsilon": label, "stage": STAGE,
                  "checkpoint": info, "images": len(images), "dataset": "CIFAR-10 test set (10,000 images)",
                  "gpu": gpu, "torch": torch.__version__, "allow_tf32": False, "count_version": count.VERSION,
                  "topk_version": topk.VERSION, "protocol": SECTION}
        acts = count.extract_activations(wrapped, images, f"net.{STAGE}", batch_size=100)
        check_rows(acts)
        if f"{d}/stats.json" in todo:
            st = sam.activation_stats(acts)
            top1, published = accuracies[label]
            check = {"published_top1": published, "tolerance_points": loader.ACCURACY_TOLERANCE,
                     "gap_points": top1 - published, "within": True}
            hub.write_json({**record, "top1_accuracy": top1, "accuracy_check": check, "clean": st}, f"{d}/stats.json")
            own_norm = st["mean_norm"]
        else:
            own_norm = hub.read_json(f"{d}/stats.json")["clean"]["mean_norm"]
        del wrapped, model
        torch.cuda.empty_cache()
        if label == "0":
            reference = own_norm
        if reference is None:
            sys.exit("the epsilon = 0 model's mean norm is needed first")
        print(f"mean norm {own_norm:.4f}; reference (eps 0) {reference:.4f}", flush=True)

        for cond in COUNT_CONDITIONS:
            path = f"{d}/count_{cond}.json"
            if path not in todo:
                continue
            ref = reference if cond == "rescale" else None
            fits = []
            for s in (s1, s2):
                print(f"count | {cond} | seed {s}", flush=True)
                fits.append(count.measure_count(acts, s, cond, ref))
            value = sum(f["count"] for f in fits) / len(fits)
            hub.write_json({**record, "condition": cond, "count": value, "fit_counts": [f["count"] for f in fits],
                            "seeds": [s1, s2], "reference_norm": ref, "fits": fits}, path)
            print(f"  count {cond}: {value:.3f} | {(time.perf_counter() - t0) / 60:.0f} min", flush=True)
        for cond in TOPK_CONDITIONS:
            path = f"{d}/topk_{cond}.json"
            if path not in todo:
                continue
            ref = reference if cond == "rescale" else None
            r = topk.model_topk(acts, (s1, s2), topk.K_VALUES, cond, ref, device=device)
            hub.write_json({**record, "condition": cond, "row_sample": None,
                            "error": {str(k): v for k, v in r["error"].items()}, "seeds": [s1, s2],
                            "reference_norm": ref, "rows": r["rows"], "transform": r["transform"],
                            "topk_config": r["config"], "fits": r["fits"]}, path)
            print(f"  topk {cond}: done | {(time.perf_counter() - t0) / 60:.0f} min", flush=True)
        del acts
    print("\ndone; run late_decline.py, then --report", flush=True)


def side(interval: dict) -> str:
    if interval["low"] > 0:
        return "positive"
    if interval["high"] < 0:
        return "negative"
    return "unresolved"


def build_report(read) -> dict:
    """The series' values and, per measure, R_P, R_G and Δ (decision.py), from the saved records."""
    from iuha import decision
    rec = {e: {Path(p).stem: read(p) for p in files_for(e)} for e in LABELS}
    for e in LABELS:
        st = rec[e]["stats"]
        if st["gpu"] != GPU or st["torch"] != TORCH or st["allow_tf32"] is not False:
            raise ValueError(f"eps {e} was measured on {st['gpu']}, torch {st['torch']}: not the registered platform")
    eps = [float(e) for e in LABELS]
    norms = [rec[e]["stats"]["clean"]["mean_norm"] for e in LABELS]
    values = {f"count_{c}": [rec[e][f"count_{c}"]["count"] for e in LABELS] for c in COUNT_CONDITIONS}
    for c in TOPK_CONDITIONS:
        for k in ("8", "16", "32"):
            values[f"topk_{c}_k{k}"] = [rec[e][f"topk_{c}"]["error"][k] for e in LABELS]
    responses = {}
    for name, p_key, g_key in (("count", "count_raw", "count_rescale"),
                               ("topk", "topk_standardize_k16", "topk_rescale_k16")):
        p = decision.normalize(values[p_key], eps)
        g = decision.normalize(values[g_key], eps)
        r_p, r_g = vars(decision.slope_interval(eps, p)), vars(decision.slope_interval(eps, g))
        delta = vars(decision.slope_interval(eps, [x - y for x, y in zip(p, g, strict=True)]))
        responses[name] = {"p": p_key, "g": g_key, "r_p": {**r_p, "side": side(r_p)},
                           "r_g": {**r_g, "side": side(r_g)}, "delta": {**delta, "side": side(delta)},
                           "norm_ratio": decision.norm_ratio(norms, eps)}
    return {"series": SERIES, "stage": STAGE, "epsilons_l2": list(LABELS), "protocol": SECTION,
            "reading": "four models, one per epsilon; each interval's side feeds the December 5 sign-call rule",
            "top1_accuracy": [rec[e]["stats"]["top1_accuracy"] for e in LABELS],
            "published_top1_accuracy": [rec[e]["stats"]["accuracy_check"]["published_top1"] for e in LABELS],
            "clean_mean_norms": norms, "values": values, "responses": responses,
            "gpus": sorted({rec[e]["stats"]["gpu"] for e in LABELS}),
            "torch": sorted({rec[e]["stats"]["torch"] for e in LABELS})}


def markdown(summary: dict) -> str:
    v = summary["values"]

    def iv(d):
        return f"{d['estimate']:+.4f} [{d['low']:+.4f}, {d['high']:+.4f}] ({d['side']})"

    lines = ["# Week 10 M: MadryLab's CIFAR-10 ResNet-50s, layer4 (2,048 channels × 16 positions, 160,000 rows)", "",
             f"Registered in {summary['protocol']}. Clean inputs, the 10,000 CIFAR-10 test images.", "",
             ("| l2 ε | top-1 % (published) | mean norm | count raw | count rescale | count standardize | "
              "TopK std k=8 / 16 / 32 | TopK rescale k=8 / 16 / 32 |"),
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for i, e in enumerate(summary["epsilons_l2"]):
        ts = " / ".join(f"{v[f'topk_standardize_k{k}'][i]:.4f}" for k in ("8", "16", "32"))
        tr = " / ".join(f"{v[f'topk_rescale_k{k}'][i]:.4f}" for k in ("8", "16", "32"))
        lines.append(f"| {e} | {summary['top1_accuracy'][i]:.2f} ({summary['published_top1_accuracy'][i]:.2f}) | "
                     f"{summary['clean_mean_norms'][i]:.4f} | {v['count_raw'][i]:.2f} | {v['count_rescale'][i]:.2f} | "
                     f"{v['count_standardize'][i]:.2f} | {ts} | {tr} |")
    lines += ["", "## Normalized slopes with 95 percent t intervals (two degrees of freedom)", "",
              "| measure | P | G | R_P | R_G | Δ | norm ratio |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for name, r in summary["responses"].items():
        lines.append(f"| {name} | {r['p']} | {r['g']} | {iv(r['r_p'])} | {iv(r['r_g'])} | {iv(r['delta'])} | "
                     f"{r['norm_ratio']:.4f} |")
    lines += ["", ("A side is positive or negative only when the whole interval lies above or below zero. The sign calls "
                   "against set (a)'s ImageNet series are made with the December 5 rule, not here."), "",
              (f"GPU: {', '.join(summary['gpus'])}; torch {', '.join(summary['torch'])}; TF32 off. "
              "Two seeds per value (config.toml [seeds] autoencoder s1, s2).")]
    return "\n".join(lines) + "\n"


def report(hub, out: Path) -> None:
    missing = [p for e in LABELS for p in files_for(e) if p not in hub.files]
    if missing:
        sys.exit("results missing:\n  " + "\n  ".join(missing))
    summary = build_report(hub.read_json)
    out.mkdir(parents=True, exist_ok=True)
    name = f"{SERIES}_{STAGE}"
    (out / f"{name}.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    with (out / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["l2_epsilon", "top1_accuracy", "clean_mean_norm", *summary["values"]])
        for i, e in enumerate(LABELS):
            w.writerow([e, summary["top1_accuracy"][i], summary["clean_mean_norms"][i],
                        *(col[i] for col in summary["values"].values())])
    md = markdown(summary)
    (out / f"{name}.md").write_text(md, encoding="utf-8")
    print(md)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path, help="the folder holding the four pinned .pt files")
    ap.add_argument("--cifar-dir", type=Path, default=None,
                    help="a local cifar-10-batches-py folder (default: the team's copy on Hugging Face)")
    ap.add_argument("--report", action="store_true", help="collect the results and write the report (no GPU)")
    ap.add_argument("--out", type=Path, default=HERE)
    ap.add_argument("--work", type=Path, default=Path.home() / "set_a_work")
    a = ap.parse_args()
    if not a.report and a.model_dir is None:
        ap.error("--model-dir is needed to measure")
    import set_a_measure as sam
    a.work.mkdir(parents=True, exist_ok=True)
    hub = sam.Hub(sam.base.hf_token(), a.work)
    if a.report:
        report(hub, a.out)
        return
    seeds = tuple(tomllib.loads((ROOT / "config.toml").read_text(encoding="utf-8"))["seeds"]["autoencoder"])[:2]
    measure(a, hub, seeds)


if __name__ == "__main__":
    main()
