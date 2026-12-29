"""Local set (b) control adapters. The caller supplies the pinned clean tensors and routines."""

import math
import statistics
from copy import deepcopy

import torch
from arm import clean_plan


def noise_accuracy(model, data, week5):
    """Same CPU noise at a fixed fraction of mean image norm as week 5 on each group."""
    if (
        data.images.device.type != "cpu"
        or tuple(week5.SIGMAS) != (0.05, 0.1, 0.2, 0.4)
        or week5.NOISE_SEED != 0
    ):
        raise ValueError("need the week 5 input, grid and seed")
    norm = week5.mean_input_norm(data.images)
    return {
        f"sigma_{s:g}": data.accuracy(
            model, data.images + week5.noise(data.images, s * norm, 0)
        )
        for s in week5.SIGMAS
    }


def recalibrated_copy(model, batches, expected=50000):
    """Proposed cumulative batch statistics on a separate clean train stream."""
    copy = deepcopy(model).eval()
    bns = [
        m
        for m in copy.modules()
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)
    ]
    if not bns or any(not m.track_running_stats for m in bns):
        raise ValueError("stored BatchNorm required")
    for bn in bns:
        bn.reset_running_stats()
        bn.momentum = None
        bn.train()
    count = 0
    dev = next(copy.parameters()).device
    with (
        torch.no_grad(),
        torch.random.fork_rng(devices=[] if dev.type == "cpu" else [dev.index]),
    ):
        for images, _ in batches:
            copy(images.to(dev))
            count += len(images)
    if count != expected or any(m.num_batches_tracked.item() == 0 for m in bns):
        raise ValueError("recalibration incomplete")
    return copy.eval()


def paired_screen(model, data, train_batches, count, comparison):
    def screen(net):
        with torch.no_grad():
            x = count.extract_activations(net, data.images, "layer4.1")
            return {
                "clean_pct": data.accuracy(net, data.images),
                "mean_norm": count.mean_activation_norm(x),
                "statistic": comparison.model_comparison(
                    x, "raw", adversarial=None, epsilon=0.0
                )["statistic"],
            }

    stored = screen(model.eval())
    recomputed = screen(recalibrated_copy(model, train_batches))
    return {"stored": stored, "recomputed": recomputed}


def level_audit(rows):
    if len(rows) != 3 or set(rows) != {42, 43, 44}:
        raise ValueError("three training seeds required")
    gauss_checks = [r["sigma_0.2"] for r in rows.values()]
    if not all(0 <= p <= 100 for p in gauss_checks):
        raise ValueError("invalid noise accuracy")
    return {
        "all_pass": all(p >= 71.2 for p in gauss_checks),
        "failed_seeds": [s for s, r in rows.items() if r["sigma_0.2"] < 71.2],
    }


def bn_audit(rows):
    if set(rows) != {42, 43, 44}:
        raise ValueError("three training seeds required")
    before, after = (
        statistics.mean(r[mode]["statistic"] for r in rows.values())
        for mode in ("stored", "recomputed")
    )
    if before <= 0 or after < 0 or not all(map(math.isfinite, (before, after))):
        raise ValueError("invalid comparison statistic")
    return {
        "relative_change": (after - before) / before,
        "repeat_count": after > 1.05 * before or after < 0.95 * before,
    }


MODES = ("stored", "recomputed")


def paired_summary(rows, reference):
    """Compare the same seeds against NCSA in the corresponding BN mode."""
    if set(rows) not in ({42}, {42, 43, 44}) or set(reference) != {42, 43, 44}:
        raise ValueError("incomplete paired screen")
    out = {}
    for mode in MODES:
        clean = [r[mode]["clean_pct"] for r in rows.values()]
        norms = [r[mode]["mean_norm"] for r in rows.values()]
        base = [r[mode]["mean_norm"] for r in reference.values()]
        if not all(0 <= x <= 100 for x in clean) or not all(
            math.isfinite(x) and x > 0 for x in norms + base
        ):
            raise ValueError("invalid paired screen")
        ratio = statistics.mean(norms) / statistics.mean(base)
        out[mode] = {
            "clean_pct": statistics.mean(clean),
            "mean_norm": statistics.mean(norms),
            "norm_ratio": ratio,
            "reaches_norm_threshold": ratio >= 1.18,
        }
    before, after = (out[mode] for mode in MODES)
    delta = after["clean_pct"] - before["clean_pct"]
    out["accuracy_change_pp"] = delta
    out["accuracy_shift"] = abs(round(delta, 10)) > 0.5
    out["norm_crossing"] = (
        before["reaches_norm_threshold"] != after["reaches_norm_threshold"]
    )
    return out


def final_audits(by_level, reference):
    items = []
    for (kind, level), rows in sorted(by_level.items()):
        flags = bn_audit(rows)
        if kind == "gaussian":
            flags.update(level_audit(rows))
        items.append(
            {"kind": kind, "level": level, **flags, **paired_summary(rows, reference)}
        )
    return items


def read_clean(run, clean, reference, ref_norm, count, topk, recalibrated=False):
    """Final models only. This route never accepts attack tensors or pilot records."""
    if not math.isfinite(ref_norm) or ref_norm <= 0:
        raise ValueError("missing reference norm")
    plan = clean_plan(run, reference, recalibrated)
    record = {"identity": plan, "reference_norm": ref_norm, "counts": {}, "topk": {}}
    for cond in plan["count_conditions"]:
        rn = ref_norm if cond == "rescale" else None
        fits = [
            count.measure_count(clean, seed, cond, rn) for seed in plan["count_seeds"]
        ]
        counts = [r["count"] for r in fits]
        if not all(math.isfinite(c) and c > 0 for c in counts):
            raise ValueError("invalid effective count")
        record["counts"][cond] = {"fits": fits, "mean": statistics.mean(counts)}
    if recalibrated:
        return record
    for cond in plan["topk_conditions"]:
        rn = ref_norm if cond == "rescale" else None
        out = topk.model_topk(clean, plan["topk_seeds"], (16,), cond, rn)
        if tuple(f["seed"] for f in out["fits"]) != plan["topk_seeds"]:
            raise ValueError("seed mismatch")
        for f in out["fits"]:
            if (
                f["k"] != 16
                or len(f["fit"]["epoch_dead_latents"]) != 50
                or not math.isfinite(f["error"])
            ):
                raise ValueError("incomplete or invalid TopK history")
        record["topk"][cond] = out
    return record
