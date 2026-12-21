"""Proposed measurement-only full-series adapter. Dry-run default; NOT registered or runtime validated."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
from dataclasses import asdict
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REPO = "algoverse-iua/week2-c1-checkpoints"
MODEL_CARD = ROOT/"scripts/set_a/week8_full_epsilon_protocol/model_card_source.json"
MODEL_CARD_SHA256 = "85e8187ad382adf5253ebd86c43ffab0b34cab15bcdd9c829344b8b365f94f7b"
ACCURACY_POLICY = {"published_tolerance_points": 1.0, "images": 10000,
                   "ungated_file": "resnet18_linf_eps0.ckpt", "model_card_sha256": MODEL_CARD_SHA256}
GRIDS = {
    ("resnet18", "l2"): ("0", "0.01", "0.03", "0.05", "0.1", "0.25", "0.5", "1", "3", "5"),
    ("resnet50", "l2"): ("0", "0.01", "0.03", "0.05", "0.1", "0.25", "0.5", "1", "3", "5"),
    ("resnet18", "linf"): ("0", "0.5", "1", "2", "4", "8"),
}
FILES = ("stats.json", "count_raw.json", "count_rescale.json", "count_standardize.json",
         "topk_standardize.json", "topk_rescale.json")
PINNED_SOURCE = (
    "scripts/set_a/week9_full_epsilon_execution/measure.py",
    "scripts/set_a/week8_full_epsilon_loading/checkpoints.py",
    "scripts/set_a/week8_full_epsilon_loading/checkpoints.json",
    "scripts/set_a/week8_full_epsilon_protocol/model_card_source.json",
    "scripts/set_a/week3_c6/set_a_measure.py", "scripts/set_a/week3_c6/set_a_stats.py",
    "scripts/set_a/week3_c5/imagenet_val_subset.csv", "scripts/set_a/week3_c5/imagenet_val_subset.json",
    "src/iuha/measures/count.py", "src/iuha/measures/topk.py", "config.toml",
)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def loader():
    return load_module("full_epsilon_pinned_loader", ROOT/"scripts/set_a/week8_full_epsilon_loading/checkpoints.py")


def published_accuracy(pin, card_path=MODEL_CARD):
    """Read the published percentage by exact pinned filename, never by a rounded radius."""
    ckpts = loader()
    entry = ckpts.resolve(pin["architecture"], pin["norm"], pin["epsilon_file_label"], allow_extension=True)
    if asdict(entry) != pin:
        raise ValueError("Accuracy check checkpoint differs from the pinned inventory")
    source = json.loads(Path(card_path).read_text(encoding="utf-8"))
    expected_url = f"https://huggingface.co/{ckpts.MODELS_REPO}/raw/{ckpts.MODELS_REVISION}/README.md"
    content = source.get("content_utf8")
    if (source.get("url") != expected_url or source.get("sha256") != MODEL_CARD_SHA256
            or not isinstance(content, str) or hashlib.sha256(content.encode()).hexdigest() != MODEL_CARD_SHA256):
        raise ValueError("Accuracy model-card source differs from its fixed revision/content pin")
    pattern = r"\[([0-9]+(?:\.[0-9]+)?)\]\(https://huggingface\.co/madrylab/robust-imagenet-models/resolve/main/([^/)]+)\)"
    values = {}
    for number, filename in re.findall(pattern, content):
        value = Decimal(number)
        if not 0 <= value <= 100 or (filename in values and values[filename] != value):
            raise ValueError("Ambiguous or invalid published accuracy")
        values[filename] = value
    value = values.get(pin["file"])
    if value is None and pin["file"] != ACCURACY_POLICY["ungated_file"]:
        raise ValueError("Pinned checkpoint lacks its required published accuracy")
    return value, source["url"]


def accuracy_check(pin, measured, card_path=MODEL_CARD):
    """The reviewed one-percentage-point convention; Linf zero alone has no published gate."""
    if isinstance(measured, bool) or not isinstance(measured, (int, float)) or not math.isfinite(measured) or not 0 <= measured <= 100:
        raise ValueError("Measured accuracy must be a finite percentage in [0,100]")
    published, url = published_accuracy(pin, card_path)
    gap = None if published is None else Decimal(str(measured)) - published
    if gap is not None and abs(gap) > Decimal(1):
        raise ValueError(f"{pin['file']}: accuracy differs by {gap} percentage points; stop before features/fits and inspect")
    return {"published_top1": None if published is None else float(published), "tolerance_points": 1.0,
            "gap_points": None if gap is None else float(gap), "within": None if gap is None else True,
            "source_url": url, "source_content_sha256": MODEL_CARD_SHA256,
            "note": "No published clean accuracy; reported without a gate" if published is None else "Reviewed one-point convention"}


def checked_activations(wrapped, images, labels, device, pin, accuracy_fn, extract_fn, saved_stats=None):
    """Fail the accuracy gate before extracting features, fitting, or publishing any record."""
    top1 = accuracy_fn(wrapped, images, labels, device) if saved_stats is None else saved_stats["top1_accuracy"]
    check = accuracy_check(pin, top1)
    acts = extract_fn(wrapped, images, "net.layer4", batch_size=100)
    return acts, top1, check


def plan(arch, norm, requested=None, ckpts=None):
    if (arch, norm) not in GRIDS:
        raise ValueError("Only the three declared full-series families are supported")
    allowed = GRIDS[(arch, norm)]
    selected = set(allowed if requested is None else requested)
    if not selected or any(not isinstance(x, str) or not re.fullmatch(r"(?:0|[1-9]\d*)(?:\.\d+)?", x)
                           for x in selected):
        raise ValueError("Use nonnegative decimal filename-label strings")
    selected = {Fraction(x) for x in selected}
    if not selected <= {Fraction(x) for x in allowed}:
        raise ValueError("Selection is outside the declared grid")
    ckpts = ckpts or loader()
    out = []
    for label in allowed:
        if Fraction(label) not in selected:
            continue
        entry = ckpts.resolve(arch, norm, label, allow_extension=True)
        directory = ckpts.result_dir(entry)
        if not directory.startswith(f"set_a_full_eps/{norm}/{arch}/"):
            raise ValueError("Refuse a legacy or wrong-series namespace")
        out.append({"checkpoint": asdict(entry), "directory": directory,
                    "reference_path": ckpts.reference_path(entry),
                    "epsilon_pixel_fraction": str(entry.pixel_radius),
                    "files": [f"{directory}/{name}" for name in FILES]})
    return out


def validate_manifest(manifest, git_root=ROOT):
    if manifest.get("status") != "REVIEWED_FOR_EXECUTION":
        raise ValueError("Execution manifest is an unreviewed proposal")
    for key in ("registration_commit", "execution_source_commit"):
        if not re.fullmatch(r"[0-9a-f]{40}", manifest.get(key) or ""):
            raise ValueError(f"Missing frozen {key}")
    marker = manifest.get("registration_marker")
    if not isinstance(marker, str) or not marker.strip():
        raise ValueError("Missing exact reviewed dated-section marker")
    if manifest.get("results_repo") != REPO or manifest.get("seeds") != [1001, 1002]:
        raise ValueError("Wrong repository or measurement seeds")
    if manifest.get("stage") != "layer4" or manifest.get("images") != 10000 or manifest.get("topk_rows") is not None:
        raise ValueError("Only deepest-stage full-row measurements are proposed")
    if manifest.get("accuracy_policy") != ACCURACY_POLICY:
        raise ValueError("Exact reviewed model-card accuracy policy required")
    runtime = manifest.get("runtime", {})
    if set(runtime) != {"gpu", "torch", "torchvision", "python"} or any(not isinstance(v, str) or not v for v in runtime.values()):
        raise ValueError("Exact reviewed GPU/runtime required")
    pins = manifest.get("source_pins", {})
    if set(pins) != set(PINNED_SOURCE):
        raise ValueError("Complete execution/helper/subset/config source pins required")
    for name, pin in pins.items():
        actual = hashlib.sha256((git_root/name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if actual != pin:
            raise ValueError(f"Source pin mismatch: {name}")
    def git(*args):
        return subprocess.check_output(["git", "-C", str(git_root), *args], text=True, encoding="utf-8").strip()
    if git("rev-parse", "HEAD") != manifest["execution_source_commit"]:
        raise ValueError("HEAD differs from reviewed execution source")
    if git("status", "--porcelain"):
        raise ValueError("Execution checkout must be clean")
    registration = git("show", f"{manifest['registration_commit']}:docs/prereg.md")
    if marker not in registration:
        raise ValueError("Reviewed dated section absent from registration commit")
    # Code may be frozen before its dated registration is committed. Accept
    # either ancestry direction, but require the registration to contain the
    # exact reviewed helper/config/adapter blobs, not just a section marker.
    registration_commit = manifest["registration_commit"]
    execution_commit = manifest["execution_source_commit"]
    related = any(subprocess.run(["git", "-C", str(git_root), "merge-base", "--is-ancestor", a, b],
                                 capture_output=True, check=False).returncode == 0
                  for a, b in ((registration_commit, execution_commit), (execution_commit, registration_commit)))
    if not related:
        raise ValueError("Registration and execution source are not on the reviewed ancestry")
    for name, pin in pins.items():
        blob = subprocess.check_output(["git", "-C", str(git_root), "show", f"{registration_commit}:{name}"])
        if hashlib.sha256(blob.replace(b"\r\n", b"\n")).hexdigest() != pin:
            raise ValueError(f"Registration does not contain the reviewed source: {name}")


def recipe(manifest, arch, norm):
    return {"schema": 1, "manifest_sha256": digest(manifest), "series": [arch, norm],
            "grid": list(GRIDS[(arch, norm)]), "runtime": manifest["runtime"],
            "registration_commit": manifest["registration_commit"],
            "source_commit": manifest["execution_source_commit"],
            "accuracy_policy": manifest["accuracy_policy"],
            "seeds": manifest["seeds"], "count_config": manifest["count_config"],
            "topk_config": manifest["topk_config"]}


def validate_paired_fits(record, recipe, reference):
    """Recompute the saved means from paired measurements, including on resume."""
    def value(v):
        if type(v) not in (int, float) or not math.isfinite(v) or v < 0:
            raise ValueError("Invalid individual fit value")
        return v

    def transform(t):
        if not isinstance(t, dict) or t.get("condition") != condition:
            raise ValueError("Wrong transform")
        own = value(t.get("mean_activation_norm"))
        if own == 0 or t.get("reference_norm") != ref or (ref is None and "scale" in t):
            raise ValueError("Wrong transform reference")
        if ref is not None and value(t.get("scale")) != ref / own:
            raise ValueError("Wrong transform scale")

    condition = record.get("condition")
    ref = None
    if condition == "rescale":
        ref = value((reference or {}).get("mean_norm"))
        if ref == 0:
            raise ValueError("Nonpositive rescale reference")
    if record.get("reference_norm") != ref or record.get("seeds") != recipe["seeds"]:
        raise ValueError("Wrong reference norm or seed list")
    fits = record["fits"]
    if "count" in record:
        if [f["fit"].get("seed") for f in fits] != recipe["seeds"]:
            raise ValueError("Count seed mismatch")
        for f in fits:
            transform(f.get("transform"))
            if f["fit"].get("fit_rows") != recipe["count_config"].get("n_fit_rows", 10000) or value(f.get("count")) <= 0:
                raise ValueError("Wrong count fit rows or value")
        if sum(f["count"] for f in fits) / len(fits) != record["count"]:
            raise ValueError("Count mean differs from saved fits")
    else:
        transform(record.get("transform"))
        if len(fits) != 3 * len(recipe["seeds"]) or len(record["error"]) != 3:
            raise ValueError("Duplicate TopK reading")
        for f in fits:
            info = f["fit"]
            if (info.get("k"), info.get("seed"), info.get("rows")) != (f["k"], f["seed"], 490000):
                raise ValueError("Wrong nested TopK fit identity")
        for k, mean in record["error"].items():
            pair = [value(f.get("error")) for f in fits if f["k"] == int(k)]
            if len(pair) != 2 or sum(pair) / len(pair) != mean:
                raise ValueError("TopK mean differs from saved fits")


def validate_record(record, expected_recipe, checkpoint, reference=None, path=None):
    if record.get("execution_recipe") != expected_recipe or record.get("checkpoint_pin") != checkpoint:
        raise ValueError("Existing result/reference has a stale recipe, runtime, source or checkpoint")
    if record.get("runtime") != expected_recipe["runtime"] or record.get("allow_tf32") is not False:
        raise ValueError("Recorded runtime/TF32 differs from execution recipe")
    if record.get("stage") != "layer4" or record.get("images") != 10000:
        raise ValueError("Recorded subset or stage differs from the contract")
    if path is not None:
        name = Path(path).name
        if name != "stats.json" and record.get("condition") != name.removeprefix("count_").removeprefix("topk_").removesuffix(".json"):
            raise ValueError("Recorded condition differs from result filename")
    if reference is not None and record.get("fresh_reference") != reference:
        raise ValueError("Existing result uses another fresh-zero reference")
    if path is not None:
        name = Path(path).name
        required = "count" if name.startswith("count_") else "error" if name.startswith("topk_") else "clean"
        if required not in record:
            raise ValueError("Existing result lacks its required measurement payload")
        if name == "stats.json" and record.get("accuracy_check") != accuracy_check(checkpoint, record.get("top1_accuracy")):
            raise ValueError("Saved stats lack the reviewed accuracy check")
    if "count" in record:
        if isinstance(record["count"], bool) or not isinstance(record["count"], (int, float)) or not math.isfinite(record["count"]) or record["count"] <= 0:
            raise ValueError("Invalid saved count")
        if record.get("seeds") != expected_recipe["seeds"] or len(record.get("fits", [])) != 2:
            raise ValueError("Wrong count seeds or missing fits")
        if any(f.get("ae_config") != expected_recipe["count_config"] for f in record["fits"]):
            raise ValueError("Count settings differ from execution recipe")
    if "error" in record:
        if record.get("rows") != 490000 or record.get("config") != expected_recipe["topk_config"]:
            raise ValueError("Wrong TopK rows/settings")
        fits = record.get("fits", [])
        if {(f.get("k"), f.get("seed")) for f in fits} != {(k, s) for k in (8, 16, 32) for s in expected_recipe["seeds"]}:
            raise ValueError("Wrong TopK seed/k grid")
        if any(f.get("fit", {}).get("epochs_run") != 50 or f.get("fit", {}).get("stopped_early") is not False for f in fits):
            raise ValueError("Wrong TopK epoch budget")
        errors = record["error"]
        if not isinstance(errors, dict) or {str(k) for k in errors} != {"8", "16", "32"}:
            raise ValueError("Missing TopK error readings")
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x < 0 for x in errors.values()):
            raise ValueError("Nonfinite or invalid TopK error")
        for fit in fits:
            losses = fit["fit"].get("epoch_losses", [])
            if len(losses) != 50 or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0 for x in losses):
                raise ValueError("Invalid TopK loss history")
    if "count" in record or "error" in record:
        if "count" in record and "error" in record:
            raise ValueError("Ambiguous result")
        if any(not isinstance(f.get("fit"), dict) for f in record["fits"]):
            raise ValueError("Missing nested fit")
        validate_paired_fits(record, expected_recipe, reference)


def fresh_reference(zero, path, expected_recipe, checkpoint):
    validate_record(zero, expected_recipe, checkpoint, path=path)
    norm = zero["clean"]["mean_norm"]
    if isinstance(norm, bool) or not isinstance(norm, (int, float)) or not math.isfinite(norm) or norm <= 0:
        raise ValueError("Invalid fresh-zero mean activation norm")
    return {"path": path, "record_sha256": digest(zero), "mean_norm": norm}


def reference_for_selection(items, hub, expected_recipe, zero_checkpoint):
    path = items[0]["reference_path"]
    if Fraction(items[0]["checkpoint"]["epsilon_file_label"]) == 0:
        return None
    if path not in hub.files:
        raise ValueError("Fresh same-series zero stats are required before nonzero-only jobs")
    return fresh_reference(hub.read_json(path), path, expected_recipe, zero_checkpoint)


def preflight_existing(items, hub, expected_recipe, zero_checkpoint):
    """Reject all orphaned/stale selected records before image/model work or any fit."""
    zero_path = items[0]["reference_path"]
    reference = (fresh_reference(hub.read_json(zero_path), zero_path, expected_recipe, zero_checkpoint)
                 if zero_path in hub.files else reference_for_selection(items, hub, expected_recipe, zero_checkpoint))
    for item in items:
        for path in item["files"]:
            if path not in hub.files:
                continue
            if reference is None and path != zero_path:
                raise ValueError("Existing results have no valid fresh-zero stats; inspect orphaned bundle")
            validate_record(hub.read_json(path), expected_recipe, item["checkpoint"],
                            None if path.endswith("/stats.json") else reference, path=path)
    return reference


class Hub:
    """Pinned reads and optimistic write-once commits; no overwriting or automatic retry."""
    def __init__(self, token, work):
        from huggingface_hub import HfApi
        self.api, self.token, self.work = HfApi(token=token), token, work
        self.revision = self.api.model_info(REPO).sha
        self.files = set(self.api.list_repo_files(REPO, revision=self.revision))

    def read_json(self, path):
        from huggingface_hub import hf_hub_download
        local = hf_hub_download(REPO, path, revision=self.revision, token=self.token, cache_dir=self.work/"hf_cache")
        return json.loads(Path(local).read_text(encoding="utf-8"))

    def write_json(self, record, path):
        from huggingface_hub import CommitOperationAdd
        if not path.startswith("set_a_full_eps/"):
            raise ValueError("Refuse writes to legacy namespaces")
        parent = self.api.model_info(REPO).sha
        if self.api.get_paths_info(REPO, paths=[path], revision=parent):
            raise ValueError("Result appeared concurrently; inspect and resume rather than overwrite")
        local = self.work/"results"/path
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_text(json.dumps(record, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        commit = self.api.create_commit(REPO, operations=[CommitOperationAdd(path_in_repo=path, path_or_fileobj=local)],
                                        commit_message=f"Fresh full-epsilon measurement {path}", parent_commit=parent)
        self.revision = commit.oid
        self.files.add(path)


def execute(manifest, items, work):
    validate_manifest(manifest)
    work = work.resolve()
    if work.drive.upper() == "C:":
        raise ValueError("Research work/cache storage must be on the D workspace or cluster scratch")
    for variable, name in (("HF_HOME", "huggingface"), ("TORCH_HOME", "torch"), ("MPLCONFIGDIR", "matplotlib"),
                           ("XDG_CACHE_HOME", "cache"), ("TMPDIR", "tmp"), ("TMP", "tmp"), ("TEMP", "tmp")):
        path = work/name
        path.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(path)
    import platform

    import torch
    import torchvision

    from iuha.measures import count, topk
    observed = {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
                "torch": torch.__version__, "torchvision": torchvision.__version__, "python": platform.python_version()}
    if observed != manifest["runtime"]:
        raise ValueError(f"Runtime differs from reviewed manifest: {observed}")
    if asdict(count.AEConfig()) != manifest["count_config"] or asdict(topk.TopKConfig()) != manifest["topk_config"]:
        raise ValueError("Numerical defaults differ from reviewed settings")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise ValueError("HF_TOKEN required; ImageNet token may be supplied separately")
    read_token = os.environ.get("HF_TOKEN_IMAGENET") or token
    ckpts = loader()
    legacy = load_module("full_epsilon_legacy_helpers", ROOT/"scripts/set_a/week3_c6/set_a_measure.py")
    hub = Hub(token, work)
    first = items[0]["checkpoint"]
    arch, norm = first["architecture"], first["norm"]
    expected = recipe(manifest, arch, norm)
    zero = asdict(ckpts.resolve(arch, norm, "0", allow_extension=True))
    reference = preflight_existing(items, hub, expected, zero)
    images, labels, ids = legacy.base.load_subset_images(read_token, work)
    if len(ids) != 10000:
        raise ValueError("Wrong image subset size")
    device = torch.device("cuda")
    for item in items:
        d, pin = item["directory"], item["checkpoint"]
        stats_path = f"{d}/stats.json"
        is_zero = Fraction(pin["epsilon_file_label"]) == 0
        if is_zero and stats_path in hub.files:
            stats = hub.read_json(stats_path)
            reference = fresh_reference(stats, stats_path, expected, pin)
        if all(path in hub.files for path in item["files"]):
            for path in item["files"]:
                record = hub.read_json(path)
                validate_record(record, expected, pin, None if path == stats_path else reference, path=path)
            continue
        entry = ckpts.resolve(arch, norm, pin["epsilon_file_label"], allow_extension=True)
        model, checkpoint = ckpts.load_model(read_token, entry, work, allow_extension=True)
        wrapped = count.load_for_measurement(legacy.normalized(model).to(device))
        saved_stats = hub.read_json(stats_path) if stats_path in hub.files else None
        acts, top1, check = checked_activations(wrapped, images, labels, device, pin,
                                               legacy.accuracy, count.extract_activations, saved_stats)
        expected_channels = 512 if arch == "resnet18" else 2048
        if tuple(acts.shape) != (10000, expected_channels, 49):
            raise ValueError("Wrong full-row deepest-stage activation shape")
        common = {"execution_recipe": expected, "checkpoint_pin": pin, "checkpoint": checkpoint,
                  "arch": arch, "norm": norm, "epsilon_pixel_fraction": item["epsilon_pixel_fraction"],
                  "stage": "layer4", "images": len(ids), "runtime": observed, "allow_tf32": False}
        if stats_path not in hub.files:
            stats = {**common, "clean": legacy.activation_stats(acts),
                     "top1_accuracy": top1, "accuracy_check": check}
            hub.write_json(stats, stats_path)
        else:
            stats = hub.read_json(stats_path)
        del wrapped, model
        torch.cuda.empty_cache()
        if is_zero:
            reference = fresh_reference(stats, stats_path, expected, pin)
        if reference is None:
            raise ValueError("No reviewed fresh-zero reference")
        for condition in ("raw", "rescale", "standardize"):
            path = f"{d}/count_{condition}.json"
            if path in hub.files:
                validate_record(hub.read_json(path), expected, pin, reference, path=path)
                continue
            ref = reference["mean_norm"] if condition == "rescale" else None
            fits = [count.measure_count(acts, seed, condition, ref) for seed in manifest["seeds"]]
            payload = {**common, "condition": condition, "count": sum(f["count"] for f in fits)/2,
                       "seeds": manifest["seeds"], "fits": fits, "reference_norm": ref,
                       "fresh_reference": reference}
            validate_record(payload, expected, pin, reference, path=path)
            hub.write_json(payload, path)
        for condition in ("standardize", "rescale"):
            path = f"{d}/topk_{condition}.json"
            if path in hub.files:
                validate_record(hub.read_json(path), expected, pin, reference, path=path)
                continue
            ref = reference["mean_norm"] if condition == "rescale" else None
            result = topk.model_topk(acts, manifest["seeds"], (8, 16, 32), condition, ref, device=device)
            payload = {**common, **result, "fresh_reference": reference, "reference_norm": ref}
            validate_record(payload, expected, pin, reference, path=path)
            hub.write_json(payload, path)
        del acts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("resnet18", "resnet50"), required=True)
    parser.add_argument("--norm", choices=("l2", "linf"), required=True)
    parser.add_argument("--epsilons", nargs="+", help="Decimal filename labels, Linf numerators over255")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--execute", action="store_true", help="Requires reviewed registration/source/runtime manifest")
    args = parser.parse_args()
    items = plan(args.arch, args.norm, args.epsilons)
    if not args.execute:
        print(json.dumps({"status": "DRY_RUN_NOT_EXECUTION_AUTHORIZATION", "models": items}, indent=2))
        return
    if args.manifest is None or args.work is None:
        parser.error("--execute requires --manifest and explicit --work")
    execute(json.loads(args.manifest.read_text()), items, args.work)


if __name__ == "__main__":
    main()
