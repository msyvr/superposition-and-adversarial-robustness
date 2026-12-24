"""December 5 endpoint diagnostic. No Hub writes. A saved check must precede refits."""

import argparse
import hashlib
import json
import math
import os
import platform
import runpy
import statistics
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("FULL_EPS_SOURCE", HERE.parents[2])).resolve()
SOURCE = "3836cd02054e6c783c8a4d6cf63bdc97c7ef4764"
LAUNCH = "4a563710777a0023b046c8dbf57d8f330790c4d2c6d688e679d9c4ae4a954f1b"
CACHE = "82eb9f8a19f0abf085d1b2d4c9af076e42c626b8d2902f57287a67b1f0d1bcf6"
M = runpy.run_path(str(ROOT / "scripts/set_a/week9_full_epsilon_execution/measure.py"))
D = runpy.run_path(str(ROOT / "src/iuha/decision.py"))
CONDITIONS = ("standardize", "rescale")


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def read(path):
    return json.loads(path.read_bytes())


def pin(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def validate(manifest):
    require(pin(HERE / "launch_manifest.json") == LAUNCH, "launch changed")
    launch = read(HERE / "launch_manifest.json")
    for name, expected in launch["files_lf_sha256"].items():
        require(pin(HERE / name) == expected, name)
    require(
        manifest.get("execution_source_commit") == SOURCE == launch["source_commit"],
        "source",
    )
    proposal = read(HERE / "execution_manifest_PROPOSAL.json")
    for key in (
        "runtime",
        "source_pins",
        "count_config",
        "topk_config",
        "accuracy_policy",
        "seeds",
    ):
        require(manifest.get(key) == proposal[key], key)
    require(manifest.get("image_cache_sha256") == CACHE, "image cache")
    require(manifest.get("refit_sha256") == pin(Path(__file__)), "refit source")
    require(
        manifest.get("launcher_sha256") == pin(HERE / "launch_reviewed.py"),
        "launch source",
    )
    require(
        manifest.get("decision_sha256") == pin(ROOT / "src/iuha/decision.py"),
        "decision source",
    )
    M["validate_manifest"](manifest)
    reg = manifest["registration_commit"]
    subprocess.run(
        ["git", "-C", str(ROOT), "merge-base", "--is-ancestor", reg, "origin/main"],
        check=True,
    )
    require(
        subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
        == SOURCE,
        "wrong checkout",
    )


def declines(records, interval):
    """Use k=16 loss histories only. Report direction and uncertainty separately."""
    pairs = []
    for record in records:
        by_seed = {}
        for row in record["fits"]:
            if row["k"] != 16:
                continue
            seed = row["seed"]
            fit = row["fit"]
            loss = fit["epoch_losses"]
            require(
                seed not in by_seed
                and fit["seed"] == seed
                and fit["k"] == 16
                and fit["epochs_run"] == len(loss) == 50,
                "identity",
            )
            require(
                all(
                    type(t) in (int, float) and t > 0 and math.isfinite(t) for t in loss
                ),
                "loss",
            )
            by_seed[seed] = (loss[40] - loss[49]) / loss[40]
        require(set(by_seed) == {1001, 1002}, "seeds")
        pairs.append([by_seed[1001], by_seed[1002]])
    require(len(pairs) >= 4, "grid")
    diff = statistics.mean(pairs[0]) - statistics.mean(pairs[-1])
    spread = statistics.mean(abs(a - b) for a, b in pairs)
    lo, est, hi = [interval[x] for x in ("low", "estimate", "high")]
    require(
        all(math.isfinite(x) for x in (lo, est, hi)) and lo <= est <= hi, "interval"
    )
    return {
        "declines": pairs,
        "gap": diff,
        "mean_spread": spread,
        "exceeds": abs(diff) > spread,
        "could_cross": (diff > 0 and lo < 0) or (diff < 0 and hi > 0),
        "interval": interval,
    }


def inventory(arch, norm, labels):
    require(
        isinstance(labels, list) and all(isinstance(v, str) for v in labels), "labels"
    )
    grid = M["GRIDS"][arch, norm]
    require(
        labels == [v for v in grid if v in labels]
        and len(labels) >= 4
        and labels[0] == "0"
        and labels[-1] == grid[-1],
        "reviewed grid with endpoints",
    )
    return M["plan"](arch, norm, labels)


def diagnose(manifest, arch, norm, labels, records):
    items = inventory(arch, norm, labels)
    recipe = M["recipe"](manifest, arch, norm)
    zero = items[0]
    path = zero["reference_path"]
    ref = M["fresh_reference"](records[path], path, recipe, zero["checkpoint"])
    eps = [float(v) for v in labels]
    checks = {}
    for cond in CONDITIONS:
        selected = []
        for item in items:
            folder = item["directory"]
            for filename in item["files"]:
                record = records[filename]
                M["validate_record"](
                    record,
                    recipe,
                    item["checkpoint"],
                    None if filename.endswith("/stats.json") else ref,
                    path=filename,
                )
                require(
                    record["arch"] == arch
                    and record["norm"] == norm
                    and record["epsilon_pixel_fraction"]
                    == item["epsilon_pixel_fraction"],
                    "series",
                )
            row = records[f"{folder}/topk_{cond}.json"]
            selected.append(row)
        y = D["normalize"]([t["error"]["16"] for t in selected], eps)
        iv = asdict(D["slope_interval"](eps, y))
        checks[cond] = declines(selected, iv)
    return {
        "series": [arch, norm],
        "labels": labels,
        "snapshot": M["digest"](records),
        "image_cache_sha256": CACHE,
        "manifest_sha256": M["digest"](manifest),
        "refit_sha256": pin(Path(__file__)),
        "conditions": checks,
        "triggered": any(c["exceeds"] and c["could_cross"] for c in checks.values()),
    }


def permit(check, saved, decision):
    require(check == saved and check["triggered"] is True, "no matching trigger")
    require(
        decision.get("diagnostic_sha256") == M["digest"](check)
        and decision.get("status") == "ENDPOINT_REFIT"
        and isinstance(decision.get("reference"), str)
        and decision["reference"].strip(),
        "dated decision",
    )


def compare(fit, old):
    require(
        fit["k"] == old["k"] == 16
        and fit["seed"] == old["seed"]
        and fit["rows"] == 490000
        and fit["epochs_run"] == 150
        and fit["stopped_early"] is False,
        "fit identity",
    )
    scores = fit["epoch_scores"]
    losses = fit["epoch_losses"]
    require(
        len(scores) == len(losses) == 150
        and all(math.isfinite(v) and v > 0 for v in losses)
        and all(math.isfinite(s["error"]) and s["error"] >= 0 for s in scores),
        "trajectory",
    )
    return {
        "original50": old["error"],
        "repeat50": scores[49]["error"],
        "at150": scores[149]["error"],
        "drift": scores[49]["error"] - old["error"],
        "first50_loss_match": losses[:50] == old["fit"]["epoch_losses"],
        "decline141_150": 1 - losses[-1] / losses[140],
    }


def cache(work):
    with (work / "imagenet_subset_uint8.pt").open("rb") as stream:
        require(
            hashlib.file_digest(stream, "sha256").hexdigest() == CACHE,
            "wrong image cache",
        )


def write(path, obj):
    text = json.dumps(obj, allow_nan=False, indent=2) + "\n"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(text)


def execute(manifest, items, records, work, out, check, decision):
    cache(work)
    sys.path.insert(0, str(ROOT / "src"))
    import torch
    import torchvision

    from iuha.measures import count, topk

    for module in (count, topk):
        require(
            Path(module.__file__).resolve().parent == ROOT / "src/iuha/measures",
            "module origin",
        )
    require(
        torch.cuda.device_count() == 1
        and {
            "gpu": torch.cuda.get_device_name(0),
            "torch": str(torch.__version__),
            "torchvision": str(torchvision.__version__),
            "python": platform.python_version(),
        }
        == manifest["runtime"],
        "runtime",
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    require(asdict(topk.TopKConfig()) == manifest["topk_config"], "defaults")
    cfg = replace(topk.TopKConfig(), max_epochs=150)
    token = os.environ.get("HF_TOKEN_IMAGENET") or os.environ.get("HF_TOKEN")
    ckpts = M["loader"]()
    legacy = M["load_module"](
        "full_epsilon_helpers", ROOT / "scripts/set_a/week3_c6/set_a_measure.py"
    )
    images, labels, ids = legacy.base.load_subset_images(token, work)
    require(len(ids) == 10000, "subset")
    device = torch.device("cuda")
    out.mkdir(parents=True, exist_ok=False)
    write(out / "decision.json", {"diagnostic": check, "decision": decision})
    for item in (items[0], items[-1]):
        cp = item["checkpoint"]
        label = cp["epsilon_file_label"]
        entry = ckpts.resolve(
            cp["architecture"], cp["norm"], label, allow_extension=True
        )
        model, _ = ckpts.load_model(token, entry, work, allow_extension=True)
        wrapped = count.load_for_measurement(legacy.normalized(model).to(device))
        acts, accuracy, gate = M["checked_activations"](
            wrapped,
            images,
            labels,
            device,
            cp,
            legacy.accuracy,
            count.extract_activations,
        )
        require(
            tuple(acts.shape)
            == (10000, 512 if cp["architecture"] == "resnet18" else 2048, 49),
            "all rows",
        )
        del wrapped, model
        torch.cuda.empty_cache()
        for condition in CONDITIONS:
            old = records[item["directory"] + "/topk_" + condition + ".json"]
            values, transform = count.apply_condition(
                acts, condition, old["reference_norm"]
            )
            rows = count.to_rows(values)
            del values
            for seed in manifest["seeds"]:
                prior = next(
                    g for g in old["fits"] if g["seed"] == seed and g["k"] == 16
                )
                model, fit = topk.fit_topk(
                    rows, 16, seed, cfg, device, track_error=True
                )
                del model
                write(
                    out / f"eps_{label}_{condition}_{seed}.json",
                    {
                        "diagnostic_sha256": M["digest"](check),
                        "checkpoint": cp,
                        "condition": condition,
                        "runtime": manifest["runtime"],
                        "allow_tf32": False,
                        "image_cache_sha256": CACHE,
                        "config": asdict(cfg),
                        "accuracy": accuracy,
                        "gate": gate,
                        "transform": transform,
                        "reference": old["fresh_reference"],
                        "comparison": compare(fit, prior),
                        "fit": fit,
                    },
                )
            del rows
        del acts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "selection", "snapshot", "diagnostic"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--arch", required=True)
    p.add_argument("--norm", required=True)
    p.add_argument("--execute", action="store_true")
    for name in ("decision", "out", "work"):
        p.add_argument("--" + name, type=Path)
    a = p.parse_args()
    manifest = read(a.manifest)
    validate(manifest)
    selection = read(a.selection)
    require(
        selection.get("manifest_sha256") == M["digest"](manifest)
        and selection.get("reference", "").strip(),
        "selection",
    )
    labels = selection["series"][a.arch + "/" + a.norm]
    items = inventory(a.arch, a.norm, labels)
    records = {k: read(a.snapshot / k) for item in items for k in item["files"]}
    check = diagnose(manifest, a.arch, a.norm, labels, records)
    check["selection_sha256"] = M["digest"](selection)
    if not a.execute:
        write(a.diagnostic, check)
        return
    require(a.decision and a.work and a.out, "execution arguments")
    decision = read(a.decision)
    permit(check, read(a.diagnostic), decision)
    require(
        a.work.resolve().drive.upper() != "C:"
        and a.out.resolve().drive.upper() != "C:",
        "scratch",
    )
    execute(
        manifest, items, records, a.work.resolve(), a.out.resolve(), check, decision
    )


if __name__ == "__main__":
    main()
