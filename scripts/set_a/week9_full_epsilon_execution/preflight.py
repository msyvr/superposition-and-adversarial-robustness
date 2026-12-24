"""Existing zero-anchor loading/accuracy/hook preflight; no measure fit or upload."""

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path

SOURCE = "3836cd02054e6c783c8a4d6cf63bdc97c7ef4764"
ROOT = Path(os.environ["ANCHOR_SOURCE"]).resolve()
BASE = ROOT.parent
EXPECTED_RUNTIME = {
    "gpu": "NVIDIA A100 80GB PCIe",
    "torch": "2.6.0+cu124",
    "torchvision": "0.21.0+cu124",
    "python": "3.12.7",
}


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    sys.modules[name] = obj
    spec.loader.exec_module(obj)
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=["resnet18", "resnet50"], required=True)
    args = parser.parse_args()
    assert os.environ.get("SLURM_JOB_ID"), "Use the bounded Slurm wrapper"
    work = BASE / "work" / os.environ["SLURM_JOB_ID"] / args.arch
    work.mkdir(parents=True, exist_ok=False)
    started = time.time()
    record = {
        "label": "TRACK_SUPPORT_PREFLIGHT",
        "source_commit": SOURCE,
        "architecture": args.arch,
        "norm": "l2",
        "epsilon_file_label": "0",
        "job_id": os.environ["SLURM_JOB_ID"],
        "scope": "Already-seen zero only; classification and100-image hook check; no SAE fit, norm, outcome or upload.",
        "new_radius_models": 0,
        "count_fits": 0,
        "topk_fits": 0,
        "hub_writes": 0,
    }
    try:
        archive_pin = json.loads((ROOT / ".archive_pin.json").read_text())
        assert archive_pin["source_commit"] == SOURCE
        proposal = json.loads(
            (
                ROOT
                / "scripts/set_a/week9_full_epsilon_execution/execution_manifest_PROPOSAL.json"
            ).read_text()
        )
        assert (
            proposal["registration_commit"] is None
            and proposal["execution_source_commit"] is None
        )
        for name, expected in proposal["source_pins"].items():
            actual = hashlib.sha256(
                (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
            ).hexdigest()
            assert actual == expected, f"Source pin mismatch: {name}"
        record["source_pins_checked"] = proposal["source_pins"]
        sys.path.insert(0, str(ROOT / "src"))
        import torch
        import torchvision

        from iuha.measures import count

        observed = {
            "gpu": torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else "CPU",
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "python": platform.python_version(),
        }
        assert observed == EXPECTED_RUNTIME, f"Unexpected runtime: {observed}"
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        record["runtime"] = observed
        record["tf32_matmul"] = torch.backends.cuda.matmul.allow_tf32
        record["tf32_cudnn"] = torch.backends.cudnn.allow_tf32
        adapter = module(
            "anchor_preflight_adapter",
            ROOT / "scripts/set_a/week9_full_epsilon_execution/measure.py",
        )
        ckpts = adapter.loader()
        legacy = module(
            "anchor_preflight_legacy", ROOT / "scripts/set_a/week3_c6/set_a_measure.py"
        )
        image_file = Path(os.environ["ANCHOR_IMAGE_CACHE"])
        assert image_file.is_file(), (
            "Existing cropped subset missing; do not download a replacement"
        )
        record["image_cache_sha256"] = digest(image_file)
        assert (
            record["image_cache_sha256"]
            == "82eb9f8a19f0abf085d1b2d4c9af076e42c626b8d2902f57287a67b1f0d1bcf6"
        )
        with legacy.base.SUBSET_CSV.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        ids = [r["image_id"] for r in rows]
        labels = torch.tensor([int(r["label"]) for r in rows])
        saved = torch.load(image_file, map_location="cpu", weights_only=True)
        data_revision = json.loads(legacy.base.SUBSET_JSON.read_text())["revision"]
        assert (
            saved["ids"] == ids
            and len(ids) == 10000
            and saved["revision"] == data_revision
        )
        images = saved["images"]
        assert images.dtype == torch.uint8 and tuple(images.shape) == (
            10000,
            3,
            224,
            224,
        )
        record["image_subset"] = {
            "rows": 10000,
            "revision": data_revision,
            "ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
            "csv_sha256": digest(legacy.base.SUBSET_CSV),
        }
        token = False  # offline cached models only
        entry = ckpts.resolve(args.arch, "l2", "0", allow_extension=True)
        assert entry.epsilon_file_label == "0"
        # Immutable checkpoint downloads only; no HfApi mutation is called here.
        model, loaded = ckpts.load_model(
            token,
            entry,
            Path(os.environ["ANCHOR_CHECKPOINT_CACHE"]),
            allow_extension=True,
        )
        device = torch.device("cuda")
        wrapped = count.load_for_measurement(legacy.normalized(model).to(device))
        torch.cuda.reset_peak_memory_stats()
        top1 = legacy.accuracy(wrapped, images, labels, device)
        record["zero_anchor_top1"] = top1
        record["accuracy_check"] = adapter.accuracy_check(asdict(entry), top1)
        assert top1 == {"resnet18": 70.24, "resnet50": 76.21}[args.arch]
        acts = count.extract_activations(
            wrapped, images[:100], "net.layer4", batch_size=100
        )
        channels = 512 if args.arch == "resnet18" else 2048
        assert tuple(acts.shape) == (100, channels, 49)
        assert acts.dtype == torch.float32 and torch.isfinite(acts).all()
        record["hook_check"] = {
            "images": 100,
            "shape": list(acts.shape),
            "dtype": str(acts.dtype),
            "all_finite": True,
        }
        record["checkpoint"] = loaded
        record["gpu_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        record["status"] = "PASSED_BOUNDED_ANCHOR_PREFLIGHT"
    except Exception as error:
        record["status"] = "FAILED_STOP_NO_RETRY"
        record["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        record["elapsed_seconds"] = time.time() - started
        (work / "result.json").write_text(json.dumps(record, indent=2) + "\n")
        print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
