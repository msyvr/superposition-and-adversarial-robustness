"""Offline replay of #110 from the original stage reports and the 24 saved endpoint refits."""

import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import layer3_runner as runner

SOURCE = "2aea72a3e452e6050f640806d605860361c4f82a"
STAGES = {
    "relu": "week10_relu_topk",
    **{f"layer{i}.1": f"week9_c5_layer{i}_topk" for i in (1, 2, 3)},
}
CONDS = ("standardize", "rescale")
CHECKPOINTS = ("original50", "repeat50", "repeat150")

need = runner.need


def original():
    plan = json.loads(runner.PLAN.read_bytes())["fits"]
    values, checks = {}, []
    for stage, label in STAGES.items():
        path = HERE.parent / label
        report = json.loads((path / "summary.json").read_bytes())
        need(report["stage"] == stage and len(report["record_pins"]) == 24, "summary")
        declines = {}
        for pin in report["record_pins"]:
            blob = (path / "records" / pin["path"]).read_bytes()
            need(
                pin["sha256"]
                in {
                    hashlib.sha256(b).hexdigest()
                    for b in (blob, blob.replace(b"\r\n", b"\n"))
                },
                "source record",
            )
            obj = json.loads(blob)
            e, run, cond = float(obj["epsilon"]), obj["run"], obj["condition"]
            need(obj["stage"] == stage and obj["inputs"] == "clean", "stage")
            for f in obj["fits"]:
                if f["k"] != 16:
                    continue
                seed = f["seed"]
                key = (cond, e, run, seed)
                h = f["fit"]
                loss = h["epoch_losses"]
                need(
                    key not in declines
                    and h["seed"] == seed
                    and h["k"] == 16
                    and len(loss) == 50
                    and all(math.isfinite(t) and t > 0 for t in loss),
                    "history",
                )
                declines[key] = (loss[40] - loss[49]) / loss[40]
                if stage == "layer3.1" and e in (0.0, 0.03):
                    name = f"{'adversarial' if e else 't4'}/eps_{e}/run_{run}/{cond}/seed_{seed}"
                    spec = plan[name]
                    need(
                        spec["source_record"] == pin
                        and f["error"] == spec["original_50_error"]
                        and obj["model"] == spec["model"],
                        "endpoint pairing",
                    )
                    values[name] = f["error"]
        need(len(declines) == 48, "coverage")
        for cond in CONDS:
            (s,) = [
                r
                for r in report["summaries"]
                if r["condition"] == cond and r["k"] == 16
            ]
            slope = s["slope"]
            pairs = {
                (e, i): [declines[cond, e, i, j] for j in (1001, 1002)]
                for e in (0.0, 0.01, 0.02, 0.03)
                for i in range(3)
            }
            row = {"stage": stage, "condition": cond, "slope50": slope}
            for fn in (mean, median):
                ds = [
                    fn(x for i in range(3) for x in pairs[e, i])
                    for e in (0.0, 0.01, 0.02, 0.03)
                ]
                gap = ds[0] - ds[-1]
                spread = fn(abs(x - y) for x, y in pairs.values())
                need(spread > 0, "spread")
                toward = (gap > 0 and slope["low"] <= 0) or (
                    gap < 0 and slope["high"] >= 0
                )
                if fn is mean:
                    diag = s["late_decline"]
                    need(
                        abs(diag["eps0_minus_eps003"] - gap) < 1e-12
                        and abs(diag["seed_spread_mean"] - spread) < 1e-12,
                        "saved diagnostic",
                    )
                    row["trigger"] = abs(gap) > spread and toward
                    row["reason"] = (
                        "within spread"
                        if abs(gap) <= spread
                        else "toward or across zero"
                        if toward
                        else "away from zero"
                    )
                row[fn.__name__] = {
                    "declines": ds,
                    "spread": spread,
                    "signed_ratio": gap / spread,
                    "range_ratio": (max(ds) - min(ds)) / spread,
                }
            checks.append(row)
    need(set(values) == set(plan) and len(values) == 24, "original grid")
    need(
        [(r["stage"], r["condition"]) for r in checks if r["trigger"]]
        == [("layer3.1", "standardize")],
        "revisit refit scope",
    )
    return checks, values


def refits(old):
    plan = json.loads(runner.PLAN.read_bytes())
    pins = json.loads(runner.PINS.read_bytes())
    need(
        runner.sha(runner.PLAN) == pins["plan"]
        and runner.sha(HERE / "layer3_runner.py") == pins["runner"],
        "frozen plan or runner",
    )
    hashes = json.loads((HERE / "checkpoint110.json").read_bytes())
    files = json.loads((HERE / "input_hashes.json").read_bytes())
    jobs = sorted({key.rsplit("/", 2)[0] for key in old})
    expected = {
        f"work/{jobs.index(key.rsplit('/', 2)[0])}/" + key.replace("/", "_") + ".json"
        for key in old
    }
    need(len(jobs) == len(hashes) == 6 and set(files) == expected, "grid")
    need(
        {p.name for p in (HERE / "records").glob("*.json")}
        == {Path(q).name for q in expected},
        "record files",
    )
    results = []
    for name in sorted(expected):
        b = (HERE / "records" / Path(name).name).read_bytes()
        need(hashlib.sha256(b).hexdigest() == files[name], "refit hash")
        results.append(validate(json.loads(b), Path(name).name, plan, pins, hashes))
    return results


def validate(rec, filename, plan, pins, hashes):
    meta = rec["identity"]
    key = meta["key"]
    need(
        key in plan["fits"] and filename == key.replace("/", "_") + ".json", "identity"
    )
    spec = plan["fits"][key]
    platform = meta["platform"]
    need(
        meta["spec"] == spec and meta["pins"] == pins and meta["source"] == SOURCE,
        "recipe",
    )
    need(
        meta["stage"] == "layer3.1"
        and meta["model_sha256"] == hashes[spec["model"]]
        and meta["image_order"] == plan["images_fingerprint"],
        "inputs",
    )
    need(
        platform["gpu"] == plan["gpu"]
        and platform["torch"] == plan["torch"]
        and platform["tf32"] is False
        and platform["device"] == "cuda",
        "runtime",
    )
    record = (
        HERE.parent / STAGES["layer3.1"] / "records" / spec["source_record"]["path"]
    )
    previous = json.loads(record.read_bytes())
    fit = rec["fit"]
    runner.validate(fit, spec)
    need(
        len(fit["epoch_dead_latents"]) == 150
        and all(type(x) is int and 0 <= x <= 2048 for x in fit["epoch_dead_latents"]),
        "dead latents",
    )
    before = previous["transform"].copy()
    after = fit["transform"].copy()
    norm_change = after.pop("mean_activation_norm") - before.pop("mean_activation_norm")
    need(
        before == after
        and previous["topk_version"] == fit["topk_version"]
        and math.isfinite(norm_change),
        "transform or version",
    )
    return {
        "key": key,
        "norm_change": norm_change,
        "original50": spec["original_50_error"],
        "repeat50": fit["error_at"]["50"],
        "repeat150": fit["error_at"]["150"],
    }


def compare(old, records=None):
    data = {k: {"original50": v} for k, v in old.items()}
    cols = CHECKPOINTS[:1]
    if records is not None:
        need(
            len(records) == len(old) and {r["key"] for r in records} == set(old),
            "refit grid",
        )
        cols = CHECKPOINTS
        for row in records:
            key = row["key"]
            need(old[key] == row["original50"], "epoch 50 pairing")
            data[key] = {col: row[col] for col in cols}
    out = []
    for cond in CONDS:
        for col in cols:

            def endpoint(e, cond=cond, col=col):
                return [
                    data[
                        f"{'adversarial' if e else 't4'}/eps_{e}/run_{i}/{cond}/seed_{j}"
                    ][col]
                    for i in range(3)
                    for j in (1001, 1002)
                ]

            z, t = endpoint(0.0), endpoint(0.03)
            need(
                min(z) > 0 and min(t) >= 0 and all(map(math.isfinite, z + t)),
                "invalid error",
            )
            out.append(
                {
                    "condition": cond,
                    "budget": col,
                    "zero": mean(z),
                    "high": mean(t),
                    "gap": mean(t) - mean(z),
                    "relative_pct": 100 * (mean(t) / mean(z) - 1),
                    "min_high_minus_max_zero": min(t) - max(z),
                }
            )
    return out


def replay():
    checks, old = original()
    records = refits(old)
    return {
        "source": SOURCE,
        "decisions": checks,
        "records": records,
        "endpoints": compare(old, records),
        "exact_replays": sum(r["repeat50"] == r["original50"] for r in records),
    }


if __name__ == "__main__":
    result = replay()
    need(result == json.loads((HERE / "summary.json").read_bytes()), "summary differs")
    print(
        "Exact epoch-50 replays", result["exact_replays"], "of", len(result["records"])
    )
    for row in result["endpoints"]:
        print(
            row["condition"],
            row["budget"],
            "{:.7f} {:.7f} {:+.2f}%".format(
                row["zero"], row["high"], row["relative_pct"]
            ),
        )
