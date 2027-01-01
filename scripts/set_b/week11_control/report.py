"""Replay model-level contrasts and the archived clean-input comparator. No fitting."""

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from arm import Run, planned_runs, welch
from execute import EXTRA, save, select
from measure import Baseline
from readout import final_audits, paired_summary
from runtime import HERE, ROOT, digest, require

sys.path.insert(0, str(ROOT / "src"))
from iuha.decision import normalize, slope_interval

METRICS = {
    "raw": "count",
    "rescale": "count",
    "standardize": "topk",
    "topk_rescale": "topk",
}


def sign(interval):
    return 1 if interval["low"] > 0 else -1 if interval["high"] < 0 else 0


def line(groups):
    xs, ys = [], []
    for level, values in groups.items():
        require(set(values) == {42, 43, 44}, "missing training seed")
        for seed in sorted(values):
            xs.append(level)
            ys.append(values[seed])
    return asdict(slope_interval(xs, normalize(ys, xs)))


def archived(ref, metric):
    require(ref in ("ncsa", "t4") and metric in METRICS, "reference or metric")
    path = HERE.parent / "week4_c1" / f"c1_values_{ref}_ref.csv"
    groups = {e: {} for e in (0.0, 0.01, 0.02, 0.03)}
    with path.open(encoding="utf8") as stream:
        for row in csv.DictReader(stream):
            if row["condition"] != metric.removeprefix("topk_") or row["group"] not in (
                ref,
                "adversarial",
            ):
                continue
            e, s = float(row["epsilon"]), int(row["training_seed"])
            require(
                row["reference"] == ref
                and row["stage"] == "layer4.1"
                and s not in groups[e]
                and ((e == 0) == (row["group"] == ref)),
                "historical key",
            )
            groups[e][s] = float(
                row["count_clean" if METRICS[metric] == "count" else "topk_k16"]
            )
    slope = line(groups)
    return {
        "interval": slope,
        "minimum_adversarial_factor": min(
            v for e, vals in groups.items() if e for v in vals.values()
        )
        / mean(groups[0].values()),
    }


def contrast(base, values):
    require(set(base) == set(values) == {42, 43, 44}, "three training runs")
    norm = mean(base.values())
    require(
        norm > 0
        and all(
            x >= 0 and math.isfinite(x) for x in (*values.values(), *base.values())
        ),
        "invalid mean",
    )

    def relative(xs):
        return [xs[s] / norm for s in (42, 43, 44)]

    delta = mean(values[s] for s in (43, 44)) - norm
    direction = "higher" if delta > 0 else "lower" if delta < 0 else "equal"
    return {
        "difference": asdict(welch(relative(values), relative(base))),
        "factor": mean(values.values()) / norm,
        "seeds_43_44_direction": direction,
    }


def reading(contrasts, trend, minimum, complete):
    if trend and trend["low"] > 0:
        return "positive trend"
    if any(x["difference"]["low"] > 0 for x in contrasts.values()):
        return "level increase only (unadjusted)"
    if (
        complete
        and contrasts
        and 1 + max(x["difference"]["high"] for x in contrasts.values()) < minimum
    ):
        return "bounded relative to observed minimum"
    return "unresolved"


def outcomes(base, levels, active, kind, metric, old, clean_pct=None):
    require(set(active) == set(levels), "manipulation keys")
    ok = all(active.values())
    contrasts = {x: contrast(base, v) for x, v in levels.items()}
    passing = sorted(x for x, passed in active.items() if passed)
    if kind == "gaussian":
        require(
            clean_pct is not None
            and set(clean_pct) == set(levels)
            and all(50 <= x <= 100 for x in clean_pct.values()),
            "Gaussian level accuracies",
        )
    trend = call = None
    if kind == "gaussian" and ok:
        require(len(levels) == 3 and all(x > 0 for x in levels), "Gaussian grid")
        trend = line({0: base, **levels})
        a, b = sign(trend), sign(old["interval"])
        call = "unresolved" if not a * b else "matching" if a == b else "opposite"
    result = {
        "noise_pass": active if kind == "gaussian" else None,
        "clean_pct": clean_pct,
        "levels": contrasts,
        "slope": trend,
        "sign_comparison": call,
    }
    if metric == "rescale" and kind in ("gaussian", "bounded"):
        # Check every level for a rise before selecting any evidence for a bound.
        rises = sorted(x for x, c in contrasts.items() if c["difference"]["low"] > 0)
        cost_ok = kind == "bounded" or any(clean_pct[x] <= 84.5 for x in passing)
        bound = {x: contrasts[x] for x in passing}
        mode = reading(contrasts, trend, old["minimum_adversarial_factor"], False)
        if mode == "unresolved" and cost_ok and bound:
            mode = reading(bound, None, old["minimum_adversarial_factor"], True)
        result["reading"] = mode
        result["rising_levels"] = rises
        result["bounded_levels"] = passing if mode.startswith("bounded") else []
        result["upper_factors"] = {
            x: 1 + contrasts[x]["difference"]["high"] for x in result["bounded_levels"]
        }
    return result


def value(record, metric):
    cond = metric.removeprefix("topk_")
    if METRICS[metric] == "count":
        return record["counts"][cond]["mean"]
    return record["topk"][cond]["error"]["16"]


def screen_report(folder, final, choice, audit):
    """Rebuild the registered decisions from paired screens, including the baseline."""

    def load(kind, level, seed):
        path = folder / "screen" / kind / str(level) / f"{seed}.json"
        row = json.loads(path.read_bytes())
        identity = row["identity"]["model"]
        require(
            (identity["kind"], identity["level"], identity["seed"])
            == (kind, level, seed),
            "screen identity",
        )
        return row["values"]

    reference = {s: load("ncsa", 0.0, s) for s in (42, 43, 44)}
    rows = {}
    for r in sorted(final, key=lambda x: x.prefix()):
        rows.setdefault((r.kind, r.level), {})[r.seed] = load(r.kind, r.level, r.seed)
    require(final_audits(rows, reference) == audit, "paired screen replay")
    gaussian = {item["level"]: item for item in audit if item["kind"] == "gaussian"}
    low, _, high = choice["levels"]
    a, b = (gaussian[s]["stored"]["clean_pct"] for s in (low, high))
    spans = a >= 84.0 and b <= 78.7
    close = 84.0 <= a <= 85.0 and 77.7 <= b <= 78.7
    return {
        "ncsa_baseline": paired_summary(reference, reference),
        "levels": audit,
        "stored_norm_ratios": [
            {
                "kind": a["kind"],
                "level": a["level"],
                "norm_ratio": a["stored"]["norm_ratio"],
            }
            for a in audit
            if a["kind"] in ("weight_decay", "double_clean", "bounded")
        ],
        "gaussian": {
            "low_clean_pct": a,
            "high_clean_pct": b,
            "covers_accuracy_range": spans,
            "high_below_tolerance": b < 77.7,
            "endpoints_within_tolerance": close,
            "comparable_cost_supported": close
            and not choice["coverage"].startswith("fallback"),
            "levels_at_norm_threshold": [
                level
                for level, item in gaussian.items()
                if item["stored"]["reaches_norm_threshold"]
            ],
        },
    }


def read_record(folder, run, recomputed, ref):
    row = json.loads(
        (folder / run.result(ref, recomputed) / "measure.json").read_bytes()
    )
    ident = row["identity"]
    require(
        ident["model"] == run.identity()
        and ident["reference"] == ref
        and ident["bn_recomputed"] == recomputed,
        "result identity",
    )
    payload = row["values"]
    require(
        payload["identity"]["arm"] == run.identity()
        and payload["identity"]["path"] == run.result(ref, recomputed),
        "measurement identity",
    )
    require(payload["reference_norm"] == ident["ref_norm"], "reference drift")
    for row in payload["counts"].values():
        require(
            [fit["fit"]["seed"] for fit in row["fits"]] == [1001, 1002, 1003, 1004]
            and all(math.isfinite(f["count"]) and f["count"] > 0 for f in row["fits"])
            and row["mean"] == mean(v["count"] for v in row["fits"]),
            "count replay",
        )
    if not recomputed:
        for row in payload["topk"].values():
            fits = row["fits"]
            require(
                [v["seed"] for v in fits] == [1001, 1002]
                and all(
                    v["k"] == 16 and len(v["fit"]["epoch_dead_latents"]) == 50
                    for v in fits
                )
                and row["error"]["16"] == sum(v["error"] for v in fits) / 2,
                "TopK replay",
            )
    return payload


def size_evidence(folder):
    """Only the six stored NCSA records can decide the follow-up."""
    counts = [{}, {}]
    files = {}
    norms = set()
    for seed in (42, 43, 44):
        for index, run in enumerate(
            (Baseline("ncsa", seed), Run("bounded", 0.03, seed))
        ):
            path = run.result("ncsa", False)
            payload = read_record(folder, run, False, "ncsa")
            norms.add(payload["reference_norm"])
            counts[index][seed] = value(payload, "rescale")
            files[path] = digest(folder / path / "measure.json")
    require(len(norms) == 1 and next(iter(norms)) > 0, "mixed reference norms")
    return files, contrast(*counts)["difference"]


def joint_reading(data):
    """A rise in either noise arm precludes the Gaussian bound."""
    gaussian, size = data["gaussian"], data["bounded"]
    if size["rising_levels"] and gaussian["bounded_levels"]:
        gaussian.update(reading="unresolved", bounded_levels=[], upper_factors={})
    return {
        "size_matched_rise": bool(size["rising_levels"]),
        "gaussian_rise_with_bounded_size_control": (
            bool(gaussian["rising_levels"] or gaussian["reading"] == "positive trend")
            and bool(size["bounded_levels"])
        ),
        "attribution": "open",
    }


def replay(folder, selection, extended=False):
    choice = select(selection["pilots"])
    require(json.loads(json.dumps(choice)) == selection["choice"], "pilot mismatch")
    _, final = planned_runs(choice)
    if extended:
        final |= EXTRA
    audit = json.loads(
        (folder / ("audits_extended.json" if extended else "audits.json")).read_bytes()
    )["values"]
    audits = {(v["kind"], v["level"]): v for v in audit}
    require(
        len(audit) == len(audits) and set(audits) == {(r.kind, r.level) for r in final},
        "level grid",
    )
    result = {"screens": screen_report(folder, final, choice, audit)}
    for ref in ("ncsa", "t4"):

        def fetch(run, recomputed, ref=ref):
            return read_record(folder, run, recomputed, ref)

        bases = {s: fetch(Baseline(ref, s), False) for s in (42, 43, 44)}
        records = {r: fetch(r, False) for r in final}
        report = {"recomputed_counts": {}}
        if ref == "ncsa":
            with (HERE.parent / "week4_c1/c1_values_ncsa_ref.csv").open(
                encoding="utf8"
            ) as stream:
                rows = {
                    r["condition"]: r
                    for r in csv.DictReader(stream)
                    if r["group"] == "ncsa" and r["run"] == "0"
                }
            report["platform_check"] = {}
            for metric, col, limit in [
                ("raw", "count", 0.02),
                ("standardize", "topk_k16", 0.01),
            ]:
                change = value(bases[42], metric) / float(rows[metric][col]) - 1
                report["platform_check"][metric] = {
                    "relative_difference": change,
                    "within_tolerance": abs(change) <= limit,
                }
        for r in sorted(final, key=lambda x: x.prefix()):
            if audits[r.kind, r.level]["repeat_count"]:
                rep = fetch(r, True)
                report["recomputed_counts"][r.prefix()] = {
                    m: [value(records[r], m), value(rep, m)] for m in ("raw", "rescale")
                }
        for metric in METRICS:
            base = {s: value(record, metric) for s, record in bases.items()}
            old = archived(ref, metric)
            data = {"archived_clean": old}
            for kind in sorted({r.kind for r in final}):
                levels = {}
                for r, row in records.items():
                    if r.kind == kind:
                        levels.setdefault(r.level, {})[r.seed] = value(row, metric)
                active = {
                    e: audits[kind, e]["all_pass"] if kind == "gaussian" else True
                    for e in levels
                }
                data[kind] = outcomes(
                    base,
                    levels,
                    active,
                    kind,
                    metric,
                    old,
                    {e: audits[kind, e]["stored"]["clean_pct"] for e in levels},
                )
            if metric == "rescale":
                data["joint"] = joint_reading(data)
                data["role"] = "primary" if ref == "ncsa" else "sensitivity"
                if ref == "ncsa":
                    files, interval = size_evidence(folder)
                    require(
                        interval == data["bounded"]["levels"][0.03]["difference"],
                        "size contrast drift",
                    )
                    data["size_first_sha256"] = files
            if extended:
                if ref == "ncsa" and metric == "rescale":
                    require(
                        data["bounded"]["levels"][0.03]["difference"]["low"] > 0,
                        "untriggered comparison",
                    )

                def group(kind, records=records, metric=metric):
                    return {
                        r.seed: value(row, metric)
                        for r, row in records.items()
                        if r.kind == kind
                    }

                data["bounded_vs_double_clean"] = contrast(
                    group("double_clean"), group("bounded")
                )
            report[metric] = data
        result[ref] = report
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path)
    p.add_argument("--selection", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--extended", action="store_true")
    a = p.parse_args()
    if a.folder is None and a.selection is None and a.out is None:
        for ref in ("ncsa", "t4"):
            print(ref, archived(ref, "rescale"))
    else:
        require(all([a.folder, a.selection, a.out]), "supply folder, selection, out")
        save(a.out, replay(a.folder, json.loads(a.selection.read_bytes()), a.extended))
