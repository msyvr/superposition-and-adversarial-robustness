"""Week 3 C6 (moved to early week 4): set (a), four models, deepest stage.

The four released MadryLab ImageNet models (l2 epsilon 0, 1, 3, 5), on the 10,000-image validation subset (week 3
C5), at the deepest stage (layer4's output, [images, 2048, 7 x 7] for ResNet-50):
  * activation statistics (mean norm, per-channel mean and std, zeros, dead channels) and top-1 accuracy;
  * the count (count.py) in all three conditions (raw, global rescale, standardize), the global rescale to the
    epsilon = 0 model's mean norm;
  * the TopK error (topk.py v2, PR #37) at k = 8, 16 and 32, standardized and globally rescaled;
  * two seeds each (config.toml [seeds] autoencoder, s1 and s2), averaged.
All on clean inputs. Loading and preprocessing as set_a_stats.py (this folder): torchvision's architecture with the
checkpoint's module.model. weights, resize 256, center crop 224, ImageNet's mean and std.

Then --report applies decision.py: the count (raw against global rescale) and the TopK error at k = 16
(standardized against global rescale). Four models and no seeds, so the outcome is read as a trend.

Results go to Hugging Face (algoverse-iua/week2-c1-checkpoints) under set_a_c6/<arch>/eps_<e>/<stage>/ as they
finish; a rerun skips finished files. --report writes set_a_c6_<arch>.json, .md and .csv next to this script. --arch
resnet18 is C7's repeat on the released ResNet-18s.

--stage (week 5 C3) measures an earlier stage the same way: layer3, layer2 or layer1 (each stage's output, after its
last block's ReLU; ResNet-50: [images, 1024, 14 x 14], [images, 512, 28 x 28], [images, 256, 56 x 56]). The global
rescale's reference is the epsilon = 0 model's mean norm at that stage. Its --report writes
set_a_<arch>_<stage>.json, .md and .csv to scripts/set_a/week5_c3/ (or --out). The default, layer4, is C6 unchanged.
Memory: the activations are held in CPU memory as float32, about 4 GB at layer4, 8 GB at layer3, 16 GB at layer2 and
32 GB at layer1, before the fits' own copies.

From the repository root, on a GPU with plenty of CPU memory (Colab A100, High-RAM), HF_TOKEN set (a token that can
write to algoverse-iua/week2-c1-checkpoints) and, if that token's account has not accepted the ImageNet terms,
HF_TOKEN_IMAGENET (a read token that has; used only to read ImageNet and MadryLab's models):
  uv run --with torchvision --with huggingface_hub --with pyarrow --with pillow --with scipy \\
      python scripts/set_a/week3_c6/set_a_measure.py
  uv run --with huggingface_hub --with scipy python scripts/set_a/week3_c6/set_a_measure.py --report
Week 5 C3, an earlier stage: add --stage layer3 (or layer2, layer1) to both commands.
Week 7 Z1, the l-inf series (the perturbation-model comparison, docs/prereg.md, December 5, 2026): add
--arch resnet18 --norm linf to both commands. It measures MadryLab's ResNet-18s trained at l-inf epsilon 0, 1, 4 and
8 (in units of 1/255) the same way, at the deepest stage, loading each checkpoint through week 8's pinned loader
(scripts/set_a/week8_full_epsilon_loading, #89: SHA-256 and size checked before unpickling). Results go under
set_a_c6/resnet18_linf/; --report writes set_a_c6_resnet18_linf.* to scripts/set_a/week7_linf/ (or --out). Before
anything is written for an epsilon > 0 model, its clean top-1 accuracy on the subset is checked against the model card's
published value: a gap of more than 1 point stops the run (week 7's "if you observe X, do Y").
For one-model jobs, add --epsilons 0 first, then --epsilons 1 (or 3, 5) once the same architecture/stage's
stats.json for epsilon zero is saved. Nonzero-only jobs check that reference before loading images or models.
The default still measures all four models in order. --report always uses all four and rejects --epsilons.
"""

import argparse
import csv
import json
import math
import os
import sys
import time
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))
import set_a_stats as base

RESULTS_REPO = "algoverse-iua/week2-c1-checkpoints"
EPSILONS = (0, 1, 3, 5)
STAGES = ("layer4", "layer3", "layer2", "layer1")   # layer4 is C6's deepest stage; the others are week 5 C3's
WEEK5_C3 = ROOT / "scripts" / "set_a" / "week5_c3"
COUNT_CONDITIONS = ("raw", "rescale", "standardize")
TOPK_CONDITIONS = ("standardize", "rescale")
TOPK_MIN_VERSION = 2
TOPK_ROW_SEED = 0          # --topk-rows: the sampled image x position rows, the same for every model at a stage
NORMS = ("l2", "linf")
LINF_EPSILONS = (0, 1, 4, 8)   # week 7 Z1: l-inf radii in units of 1/255 (docs/prereg.md, December 5, 2026)
WEEK7_LINF = ROOT / "scripts" / "set_a" / "week7_linf"
# Published clean top-1 % of the l-inf ResNet-18s, from the model card at the pinned revision
# (scripts/set_a/week8_full_epsilon_protocol/model_card_source.json, "Standard Accuracy of Linf-Robust ImageNet
# Models"). The card lists no l-inf epsilon = 0 value, so that model's accuracy is recorded, not checked.
LINF_PUBLISHED_ACCURACY = {1: 63.46, 4: 52.49, 8: 42.11}
ACCURACY_TOLERANCE = 1.0   # points; week 7's convention


def result_dir(arch: str, eps: int, stage: str, norm: str = "l2") -> str:
    """l2 keeps C6's paths; the l-inf series gets its own namespace, so no l2 file is read or replaced."""
    return f"set_a_c6/{arch}/eps_{eps}/{stage}" if norm == "l2" else f"set_a_c6/{arch}_{norm}/eps_{eps}/{stage}"


def series_epsilons(norm: str = "l2") -> tuple[int, ...]:
    """The registered four models of a series: l2 0, 1, 3, 5; l-inf 0, 1, 4, 8 (units of 1/255)."""
    if norm == "l2":
        return EPSILONS
    if norm == "linf":
        return LINF_EPSILONS
    raise ValueError(f"norm must be l2 or linf, got {norm!r}")


def measurement_epsilons(requested, norm: str = "l2") -> tuple[int, ...]:
    """Select released models in registered order, keeping epsilon zero first."""
    series = EPSILONS if norm == "l2" else series_epsilons(norm)
    if requested is None:
        return series
    requested = tuple(requested)
    if not requested or any(e not in series for e in requested):
        raise ValueError(f"epsilons must be a nonempty selection from {series}")
    return tuple(e for e in series if e in requested)


def reference_for_selection(arch: str, stage: str, epsilons, hub, norm: str = "l2"):
    """Nonzero-only jobs need the saved same-architecture, same-norm, same-stage zero norm."""
    if 0 in epsilons:
        return None  # The existing epsilon-zero measurement supplies the reference.
    path = f"{result_dir(arch, 0, stage, norm)}/stats.json"
    if path not in hub.files:
        sys.exit(f"epsilon = 0 reference missing: {path}; measure epsilon 0 at this stage first")
    try:
        norm = hub.read_json(path)["clean"]["mean_norm"]
        if isinstance(norm, bool) or not isinstance(norm, (int, float)) or not math.isfinite(norm) or norm <= 0:
            raise ValueError("expected a finite positive mean norm")
    except (KeyError, TypeError, ValueError) as err:
        sys.exit(f"invalid epsilon = 0 reference in {path}: {err}")
    return norm


def topk_file(cond: str, rows) -> str:
    """TopK's result file: topk_<cond>.json on every row; topk_<cond>_rows<n>.json on a row sample, so a sampled fit
    never takes the place of (or is skipped because of) an every-row fit at the same stage."""
    return f"topk_{cond}.json" if rows is None else f"topk_{cond}_rows{rows}.json"


def files_for(arch: str, eps: int, stage: str, rows=None, norm: str = "l2") -> list[str]:
    d = result_dir(arch, eps, stage, norm)
    return ([f"{d}/stats.json"] + [f"{d}/count_{c}.json" for c in COUNT_CONDITIONS]
            + [f"{d}/{topk_file(c, rows)}" for c in TOPK_CONDITIONS])


def sample_rows(acts, n):
    """[images, channels, positions] -> n image x position rows drawn uniformly without replacement (fixed seed,
    the same rows for every model with this shape), as [n, channels, 1]; all rows if n is None or not smaller."""
    import torch
    total = acts.shape[0] * acts.shape[2]
    if n is None or n >= total:
        return acts, None
    idx = torch.randperm(total, generator=torch.Generator().manual_seed(TOPK_ROW_SEED))[:n].sort().values
    rows = acts.permute(0, 2, 1).reshape(total, acts.shape[1])[idx]
    return rows.unsqueeze(-1).contiguous(), {"rows_total": total, "rows_sampled": n, "row_seed": TOPK_ROW_SEED,
                                             "rule": "uniform without replacement over image x position rows"}


def load_topk():
    from iuha.measures import topk
    version = getattr(topk, "VERSION", "")
    last = version.split()[-1] if version else ""
    number = int(last[1:]) if last[:1] == "v" and last[1:].isdigit() else 0
    if number < TOPK_MIN_VERSION:
        sys.exit(f"topk.py is {version or 'unversioned'!r}; C6 needs v{TOPK_MIN_VERSION} or later (PR #37), "
                 "since it starts once both measures are merged.")
    return topk


def load_linf_model(token: str, arch: str, eps: int, work: Path):
    """An l-inf checkpoint through week 8's pinned loader (#89): the file is resolved from its exact label (eps / 255)
    and its SHA-256 and size are checked against the pinned inventory before it is unpickled. The four registered
    l-inf models are measured under the December 5 dated section; the helper's opt-in flag is its own name for any
    file beyond C6's integer l2 names."""
    import importlib.util
    path = ROOT / "scripts" / "set_a" / "week8_full_epsilon_loading" / "checkpoints.py"
    spec = importlib.util.spec_from_file_location("week8_checkpoints", path)
    ckpts = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ckpts)
    entry = ckpts.resolve(arch, "linf", str(eps), allow_extension=True)
    return ckpts.load_model(token, entry, work, allow_extension=True)


def accuracy_check(norm: str, eps: int, measured: float):
    """Week 7: an l-inf model whose clean accuracy is more than 1 point from its published value is not measured."""
    if norm != "linf":
        return None
    published = LINF_PUBLISHED_ACCURACY.get(eps)
    check = {"published_top1": published, "tolerance_points": ACCURACY_TOLERANCE,
             "source": "model card at the pinned revision (week8_full_epsilon_protocol/model_card_source.json)"}
    if published is None:
        return {**check, "gap_points": None, "within": None, "note": "the model card lists no l-inf epsilon = 0 value"}
    gap = measured - published
    if abs(gap) > ACCURACY_TOLERANCE:
        sys.exit(f"l-inf eps {eps}/255: clean top-1 {measured:.2f}% against the published {published:.2f}% "
                 f"({gap:+.2f} points, more than {ACCURACY_TOLERANCE:g}): nothing written; post it and fix the loader "
                 "before this series is measured")
    return {**check, "gap_points": gap, "within": True}


class Hub:
    def __init__(self, token: str, work: Path):
        from huggingface_hub import HfApi
        self.token, self.work = token, work
        self.api = HfApi(token=token)
        self.files = set(self.api.list_repo_files(RESULTS_REPO))

    def read_json(self, path: str):
        from huggingface_hub import hf_hub_download
        return json.loads(Path(hf_hub_download(RESULTS_REPO, path, repo_type="model", token=self.token))
                          .read_text(encoding="utf-8"))

    def write_json(self, obj, path: str) -> None:
        local = self.work / "results" / path
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")
        self.api.upload_file(path_or_fileobj=str(local), path_in_repo=path, repo_id=RESULTS_REPO, repo_type="model",
                             commit_message=f"set (a) C6 {path}")
        self.files.add(path)


def normalized(model):
    """The classifier with ImageNet's normalization in front, taking uint8 images; stage layerN is net.layerN."""
    import torch
    from torch import nn

    class Normalized(nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net
            self.register_buffer("mean", torch.tensor(base.MEAN).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor(base.STD).view(1, 3, 1, 1))

        def forward(self, x):
            return self.net((x.float() / 255 - self.mean) / self.std)

    return Normalized(model)


def accuracy(model, images, labels, device, batch: int = 100) -> float:
    import torch
    correct = 0
    with torch.no_grad():
        for i in range(0, len(images), batch):
            correct += int((model(images[i:i + batch].to(device)).argmax(1).cpu() == labels[i:i + batch]).sum())
    return 100.0 * correct / len(images)


def activation_stats(acts, chunk: int = 500) -> dict:
    import torch

    from iuha.measures import count
    mean_c, std_c = count.channel_stats(acts, chunk)
    zeros, total, ch_max = 0, 0, None
    for i in range(0, acts.shape[0], chunk):
        a = acts[i:i + chunk]
        zeros += int((a == 0).sum())
        total += a.numel()
        m = a.amax(dim=(0, 2))
        ch_max = m if ch_max is None else torch.maximum(ch_max, m)
    return {"channels": acts.shape[1], "positions": acts.shape[2], "rows": acts.shape[0] * acts.shape[2],
            "mean": float(mean_c.mean()), "mean_norm": count.mean_activation_norm(acts, chunk),
            "per_channel_mean": mean_c.tolist(), "per_channel_std": std_c.tolist(),
            "fraction_zero": zeros / total, "dead_channels": int((ch_max <= 0).sum())}


def measure(a, hub: Hub, token: str, seeds) -> None:
    norm = getattr(a, "norm", "l2")
    epsilons = measurement_epsilons(a.epsilons, norm)
    reference = reference_for_selection(a.arch, a.stage, epsilons, hub, norm)
    import torch

    from iuha.measures import count
    topk = load_topk()
    if not torch.cuda.is_available():
        sys.exit("no GPU")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    gpu = torch.cuda.get_device_name(0)
    stage = a.stage
    print(f"GPU: {gpu}; torch {torch.__version__}; TF32 off; count {count.VERSION}; topk {topk.VERSION}; "
          f"seeds {seeds}; stage {stage}", flush=True)
    images, labels, ids = base.load_subset_images(token, a.work)
    s1, s2 = seeds
    t0 = time.perf_counter()
    for eps in epsilons:                         # epsilon = 0 first: its mean norm is the rescale's reference
        d = result_dir(a.arch, eps, stage, norm)
        todo = [p for p in files_for(a.arch, eps, stage, a.topk_rows, norm) if p not in hub.files]
        if not todo and eps != 0:
            print(f"{a.arch} eps {eps}: all done", flush=True)
            continue
        if not todo:                             # epsilon = 0 done: read its reference norm
            reference = hub.read_json(f"{d}/stats.json")["clean"]["mean_norm"]
            print(f"{a.arch} eps 0: all done; reference mean norm {reference:.4f}", flush=True)
            continue
        print(f"\n=== {a.arch} {norm} eps {eps}{'/255' if norm == 'linf' else ''}, {stage} ===", flush=True)
        if norm == "linf":
            model, info = load_linf_model(token, a.arch, eps, a.work)
        else:
            model, info = base.load_model(token, a.arch, eps, a.work)
        wrapped = count.load_for_measurement(normalized(model).to(device))
        acts = count.extract_activations(wrapped, images, f"net.{stage}", batch_size=100)
        series = ({"l2_epsilon": eps} if norm == "l2" else
                  {"norm": "linf", "linf_epsilon": eps, "epsilon_units": "1/255", "epsilon_pixel": f"{eps}/255"})
        record = {"arch": a.arch, **series, "stage": stage, "checkpoint": info,
                  "models_repo": base.MODELS_REPO, "models_revision": base.MODELS_REVISION, "images": len(ids),
                  "gpu": gpu, "torch": torch.__version__, "allow_tf32": False, "count_version": count.VERSION,
                  "topk_version": topk.VERSION}
        if f"{d}/stats.json" in todo:
            top1 = accuracy(wrapped, images, labels, device)
            check = accuracy_check(norm, eps, top1)          # stops here, before any write, on a > 1 point gap
            print(f"clean top-1 {top1:.2f}%" + (f" (published {check['published_top1']:.2f}%, "
                  f"{check['gap_points']:+.2f} points)" if check and check["published_top1"] is not None else ""),
                  flush=True)
            st = activation_stats(acts)
            hub.write_json({**record, "top1_accuracy": top1, **({"accuracy_check": check} if check else {}),
                            "clean": st}, f"{d}/stats.json")
            own_norm = st["mean_norm"]
        else:
            own_norm = hub.read_json(f"{d}/stats.json")["clean"]["mean_norm"]
        del wrapped, model
        torch.cuda.empty_cache()
        if eps == 0:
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
            path = f"{d}/{topk_file(cond, a.topk_rows)}"
            if path not in todo:
                continue
            ref = reference if cond == "rescale" else None
            x, sampled = sample_rows(acts, a.topk_rows)
            r = topk.model_topk(x, (s1, s2), topk.K_VALUES, cond, ref, device=device)
            del x
            hub.write_json({**record, "condition": cond, "row_sample": sampled,
                            "error": {str(k): v for k, v in r["error"].items()}, "seeds": [s1, s2],
                            "reference_norm": ref, "rows": r["rows"], "transform": r["transform"],
                            "topk_config": r["config"], "fits": r["fits"]}, path)
            print(f"  topk {cond}: k=16 {r['error'][16]:.5f} | {(time.perf_counter() - t0) / 60:.0f} min",
                  flush=True)
        del acts
    print("\ndone; run with --report", flush=True)


def report(a, hub: Hub) -> None:
    from iuha import decision
    stage = a.stage
    norm = getattr(a, "norm", "l2")
    series = series_epsilons(norm)
    missing = [p for eps in series for p in files_for(a.arch, eps, stage, a.topk_rows, norm) if p not in hub.files]
    if missing:
        sys.exit("results missing:\n  " + "\n  ".join(missing))
    rec = {eps: {Path(p).stem.split("_rows")[0]: hub.read_json(p)
                 for p in files_for(a.arch, eps, stage, a.topk_rows, norm)} for eps in series}
    eps = list(series)
    norms = [rec[e]["stats"]["clean"]["mean_norm"] for e in eps]
    values = {f"count_{c}": [rec[e][f"count_{c}"]["count"] for e in eps] for c in COUNT_CONDITIONS}
    for c in TOPK_CONDITIONS:
        for k in ("8", "16", "32"):
            values[f"topk_{c}_k{k}"] = [rec[e][f"topk_{c}"]["error"][k] for e in eps]

    # The December 15 section registers no direction at the earlier stages: their slopes are descriptions, so no
    # within-series outcome is assigned there (layer4, C6, and the l-inf series keep theirs).
    described = stage != "layer4"
    outcomes = {}
    for name, p_key, g_key, sign_key in (("count", "count_raw", "count_rescale", "count"),
                                         ("topk", "topk_standardize_k16", "topk_rescale_k16", "topk")):
        try:
            r = decision.activation_outcome(values[p_key], values[g_key], eps, decision.PUBLISHED_SIGN[sign_key],
                                            norms)
            outcomes[name] = {"p": p_key, "g": g_key, "r_p": vars(r.r_p), "r_g": vars(r.r_g),
                              "delta": vars(r.delta), "norm_ratio": r.norm_ratio}
            if not described:
                outcomes[name].update({"outcome": r.outcome, "share": r.share, "models": r.models})
        except decision.UncoveredOutcome as err:
            outcomes[name] = {"p": p_key, "g": g_key, "outcome": "uncovered", "reason": str(err)}

    summary = {"arch": a.arch, **({} if norm == "l2" else {"norm": norm, "epsilon_units": "1/255"}),
               "stage": stage, "epsilons": eps,
               "reading": ("a description: four models, one per epsilon; no direction is registered at this stage "
                           "(docs/prereg.md, December 15), so no outcome is assigned" if described else
                           "a trend: four models, one per epsilon"),
               **({"topk_rows": a.topk_rows} if a.topk_rows else {}),
               "clean_mean_norms": norms, "top1_accuracy": [rec[e]["stats"]["top1_accuracy"] for e in eps],
               "values": values, "outcomes": outcomes, "gpus": sorted({rec[e]["stats"]["gpu"] for e in eps})}
    if norm == "linf":
        summary["published_top1_accuracy"] = [LINF_PUBLISHED_ACCURACY.get(e) for e in eps]
        out, name, title = a.out or WEEK7_LINF, f"set_a_c6_{a.arch}_linf", "week 7 Z2, the l-inf series"
    elif stage == "layer4":                   # C6's files, unchanged
        out, name, title = a.out or HERE, f"set_a_c6_{a.arch}", "week 3 C6"
    else:
        out, name, title = a.out or WEEK5_C3, f"set_a_{a.arch}_{stage}", "week 5 C3"
    if a.topk_rows is not None:              # a sampled TopK report never overwrites an every-row one
        name += f"_rows{a.topk_rows}"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    with (out / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([f"{norm}_epsilon", "top1_accuracy", "clean_mean_norm", *values])
        for i, e in enumerate(eps):
            w.writerow([e, summary["top1_accuracy"][i], norms[i], *(v[i] for v in values.values())])

    def iv(d):
        return f"{d['estimate']:+.4f} [{d['low']:+.4f}, {d['high']:+.4f}]"
    where = f"deepest stage ({stage})" if stage == "layer4" else f"stage {stage}"
    lines = [f"# Set (a), {a.arch}, {where}: {title}", "",
             (f"| {'l2 ε' if norm == 'l2' else 'l∞ ε (/255)'} | top-1 % | mean norm | count raw | count rescale | count standardize | "
              "TopK std k=8 / 16 / 32 | TopK rescale k=8 / 16 / 32 |"),
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for i, e in enumerate(eps):
        ts = " / ".join(f"{values[f'topk_standardize_k{k}'][i]:.4f}" for k in ("8", "16", "32"))
        tr = " / ".join(f"{values[f'topk_rescale_k{k}'][i]:.4f}" for k in ("8", "16", "32"))
        lines.append(f"| {e} | {summary['top1_accuracy'][i]:.2f} | {norms[i]:.4f} | {values['count_raw'][i]:.2f} | "
                     f"{values['count_rescale'][i]:.2f} | {values['count_standardize'][i]:.2f} | {ts} | {tr} |")
    if described:
        lines += ["", "## decision.py slopes (four models and no seeds: descriptions)", "",
                  ("No direction is registered at this stage (docs/prereg.md, December 15), so these slopes describe "
                   "the series; they are not within-series outcomes."), "",
                  "| measure | P | G | R_P | R_G | Δ | norm ratio |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
    else:
        lines += ["", "## decision.py (four models and no seeds: read as a trend)", "",
                  "| measure | P | G | R_P | R_G | Δ | norm ratio | outcome |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for measure, o in outcomes.items():   # not `name`, which names the report's files
        if o.get("outcome") == "uncovered":
            lines.append(f"| {measure} | {o['p']} | {o['g']} | | | | | uncovered: {o['reason']} |")
        else:
            row = (f"| {measure} | {o['p']} | {o['g']} | {iv(o['r_p'])} | {iv(o['r_g'])} | {iv(o['delta'])} | "
                   f"{o['norm_ratio']:.4f} |")
            lines.append(row if described else f"{row} {o['outcome']} (trend) |")
    lines += ["", f"GPU: {', '.join(summary['gpus'])}. Two seeds per value (config.toml [seeds] autoencoder s1, s2)."]
    (out / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", choices=("resnet50", "resnet18"), default="resnet50",
                    help="resnet50 (week 1's architecture); resnet18 is C7's repeat")
    ap.add_argument("--epsilons", nargs="+", type=int, default=None,
                    help="measure only these released epsilons (default: 0 1 3 5 for l2, 0 1 4 8 for linf, in that "
                         "order). Nonzero-only jobs require saved epsilon-zero stats for the same architecture, norm "
                         "and stage; not for --report")
    ap.add_argument("--norm", choices=("l2", "linf"), default="l2",
                    help="l2 (C6, the default) or linf (week 7 Z1: ResNet-18 only, deepest stage, eps in units of 1/255)")
    ap.add_argument("--report", action="store_true", help="collect the results and apply decision.py (no GPU)")
    ap.add_argument("--stage", choices=STAGES, default="layer4",
                    help="layer4 (C6's deepest stage, the default) or an earlier stage (week 5 C3)")
    ap.add_argument("--out", type=Path, default=None,
                    help="where --report writes (default: this folder for layer4, scripts/set_a/week5_c3 otherwise)")
    ap.add_argument("--topk-rows", type=int, default=None,
                    help="TopK on this many image x position rows, sampled with a fixed seed (the same rows for every "
                         "model at a stage); default every row. Week 5 C3's earlier stages: 490000 (docs/prereg.md). "
                         "Results go to topk_<cond>_rows<n>.json; give the same value with --report")
    ap.add_argument("--work", type=Path, default=Path.home() / "set_a_work")
    a = ap.parse_args()
    if a.report and a.epsilons is not None:
        ap.error("--epsilons selects measurements only; --report always reads all four models")
    if a.norm == "linf" and (a.arch != "resnet18" or a.stage != "layer4"):
        ap.error("--norm linf is registered for --arch resnet18 at the deepest stage (layer4) only")
    if a.norm == "linf" and a.topk_rows is not None:
        ap.error("--norm linf fits every row at layer4, as set (a)'s settings do")
    if a.epsilons is not None and any(e not in ((0, 1, 3, 5) if a.norm == "l2" else (0, 1, 4, 8)) for e in a.epsilons):
        ap.error(f"--epsilons for --norm {a.norm}: choose from {(0, 1, 3, 5) if a.norm == 'l2' else (0, 1, 4, 8)}")
    token = base.hf_token()                                   # writes the results (algoverse-iua)
    read_token = os.environ.get("HF_TOKEN_IMAGENET") or token # reads ImageNet and MadryLab's models
    a.work.mkdir(parents=True, exist_ok=True)
    hub = Hub(token, a.work)
    if a.report:
        report(a, hub)
        return
    seeds = tuple(tomllib.loads((ROOT / "config.toml").read_text(encoding="utf-8"))["seeds"]["autoencoder"])[:2]
    measure(a, hub, read_token, seeds)


if __name__ == "__main__":
    main()