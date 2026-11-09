"""Set (a) groundwork (week 3 C6): load the four released MadryLab ImageNet models (l2 epsilon 0, 1, 3, 5) and
compute the deepest stage's activation statistics on the 10,000-image validation subset (week 3 C5).

Models: madrylab/robust-imagenet-models on Hugging Face, <arch>_l2_eps<epsilon>.ckpt at a pinned revision. Each
checkpoint's weights under the module.model. prefix are loaded into torchvision's architecture (strict); the
robustness library's normalizer and attacker copies are dropped. Preprocessing, as the robustness library's
normalizer applies it: resize to 256, center crop to 224, and normalize with ImageNet's per-channel mean
(0.485, 0.456, 0.406) and standard deviation (0.229, 0.224, 0.225).

Images: the 10,000 IDs in scripts/set_a/week3_c5/imagenet_val_subset.csv, read from ILSVRC/imagenet-1k's validation
parquet files at the subset's recorded revision; decoded and cropped once, cached as uint8 outside the repository.

Deepest stage: the output of layer4 (its last block, after the final ReLU), [images, 2048, 7, 7] for ResNet-50.
Statistics as week 2 C2's (mean, per-channel mean and std, mean row norm over image x position rows), plus the
fraction of zeros and the dead channels, and each model's top-1 accuracy on the subset as a loading check.
Writes set_a_stats_<arch>.json and .md next to this script.

From the repository root, on a machine with a GPU, HF_TOKEN set (the ImageNet terms accepted):
  uv run --with torchvision --with huggingface_hub --with pyarrow --with pillow \\
      python scripts/set_a/week3_c6/set_a_stats.py
"""

import argparse
import csv
import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MODELS_REPO = "madrylab/robust-imagenet-models"
MODELS_REVISION = "3f04ac96136001cfe402022100728124cbe3fac5"
IMAGENET_REPO = "ILSVRC/imagenet-1k"
SUBSET_CSV = ROOT / "scripts/set_a/week3_c5/imagenet_val_subset.csv"
SUBSET_JSON = ROOT / "scripts/set_a/week3_c5/imagenet_val_subset.json"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
PREFIX = "module.model."
STAGE = "layer4"


def hf_token() -> str:
    token = os.environ.get("HF_TOKEN")
    if not token:
        try:
            from kaggle_secrets import UserSecretsClient
            token = UserSecretsClient().get_secret("HF_TOKEN")
        except ImportError:
            pass
    if not token:
        sys.exit("set HF_TOKEN in the environment (on Kaggle: attach the HF_TOKEN secret)")
    return token


def image_id(name: str) -> str:
    """'ILSVRC2012_val_00027555_n01824575.JPEG' (any folder) -> 'ILSVRC2012_val_00027555'."""
    parts = Path(name.replace("\\", "/")).name.split(".")[0].split("_")
    return "_".join(parts[:3])


def strip_model_weights(state: dict) -> dict:
    """The classifier's weights from a robustness-library checkpoint: keys under module.model., prefix removed."""
    weights = {k[len(PREFIX):]: v for k, v in state.items() if k.startswith(PREFIX)}
    if not weights:
        sys.exit(f"no keys under {PREFIX!r} in the checkpoint; first keys: {list(state)[:5]}")
    return weights


def load_subset_images(token: str, work: Path):
    """The subset's images as uint8 [10000, 3, 224, 224] (resize 256, center crop 224), labels and IDs, cached."""
    import torch
    cache = work / "imagenet_subset_uint8.pt"
    with SUBSET_CSV.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = [r["image_id"] for r in rows]
    labels = torch.tensor([int(r["label"]) for r in rows])
    if cache.exists():
        saved = torch.load(cache, weights_only=True)
        if saved["ids"] == ids:
            print(f"read {len(ids)} cropped images from {cache}", flush=True)
            return saved["images"], labels, ids
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    from PIL import Image
    from torchvision import transforms
    revision = json.loads(SUBSET_JSON.read_text(encoding="utf-8"))["revision"]
    crop = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.PILToTensor()])
    want = {i: n for n, i in enumerate(ids)}
    images = torch.zeros(len(ids), 3, 224, 224, dtype=torch.uint8)
    found = 0
    fs = HfFileSystem(token=token)
    shards = sorted(fs.glob(f"datasets/{IMAGENET_REPO}@{revision}/data/validation-*.parquet"))
    for k, shard in enumerate(shards):
        with fs.open(shard, "rb") as fh:
            for batch in pq.ParquetFile(fh).iter_batches(columns=["image", "label"], batch_size=256):
                for rec in batch.to_pylist():
                    n = want.get(image_id(rec["image"]["path"]))
                    if n is None:
                        continue
                    if rec["label"] != int(rows[n]["label"]):
                        sys.exit(f"{ids[n]}: label {rec['label']} in the dataset, {rows[n]['label']} in the subset")
                    img = Image.open(io.BytesIO(rec["image"]["bytes"])).convert("RGB")
                    images[n] = crop(img)
                    found += 1
        print(f"  shard {k + 1}/{len(shards)}: {found:,} of {len(ids):,} subset images", flush=True)
    if found != len(ids):
        sys.exit(f"found {found} of the subset's {len(ids)} images")
    work.mkdir(parents=True, exist_ok=True)
    torch.save({"images": images, "ids": ids, "revision": revision}, cache)
    return images, labels, ids


def load_model(token: str, arch: str, eps: int, work: Path):
    import torch
    import torchvision
    from huggingface_hub import hf_hub_download
    name = f"{arch}_l2_eps{eps}.ckpt"
    path = hf_hub_download(MODELS_REPO, name, revision=MODELS_REVISION, token=token, cache_dir=work / "hf_cache")
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:                                  # noqa: BLE001 (older checkpoints pickle non-tensor objects)
        # A pinned revision of MadryLab's own repository; the pickle is trusted only for that reason.
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt.get("state_dict", ckpt))
    model = getattr(torchvision.models, arch)(weights=None)
    model.load_state_dict(strip_model_weights(state), strict=True)
    sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return model.eval(), {"file": name, "sha256": sha, "epoch": ckpt.get("epoch") if isinstance(ckpt, dict) else None}


def deepest_stage_stats(model, images, labels, device, batch: int = 100) -> dict:
    """One pass: layer4's statistics over image x position rows (float64), and top-1 accuracy."""
    import torch
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    captured = {}
    handle = model.get_submodule(STAGE).register_forward_hook(lambda m, i, o: captured.__setitem__("x", o))
    s = sq = ch_max = None
    rows = zeros = total = correct = 0
    norm_sum = 0.0
    shape = None
    try:
        with torch.no_grad():
            for i in range(0, len(images), batch):
                x = (images[i:i + batch].to(device).float() / 255 - mean) / std
                logits = model(x)
                correct += int((logits.argmax(1).cpu() == labels[i:i + batch]).sum())
                a = captured["x"]                                          # [b, C, H, W]
                shape = list(a.shape[1:])
                r = a.flatten(2).permute(0, 2, 1).reshape(-1, a.shape[1]).double()   # [b*H*W, C]
                s = r.sum(0) if s is None else s + r.sum(0)
                sq = (r * r).sum(0) if sq is None else sq + (r * r).sum(0)
                m = r.amax(0)
                ch_max = m if ch_max is None else torch.maximum(ch_max, m)
                norm_sum += float(r.norm(dim=1).sum())
                zeros += int((r == 0).sum())
                total += r.numel()
                rows += r.shape[0]
    finally:
        handle.remove()
    ch_mean = s / rows
    ch_std = (sq / rows - ch_mean ** 2).clamp_min(0).sqrt()
    return {
        "stage": STAGE, "channels": shape[0], "spatial": shape[1:], "rows": rows,
        "mean": float(ch_mean.mean()), "mean_norm": norm_sum / rows,
        "per_channel_mean": ch_mean.cpu().tolist(), "per_channel_std": ch_std.cpu().tolist(),
        "fraction_zero": zeros / total, "dead_channels": int((ch_max <= 0).sum()),
        "top1_accuracy": 100.0 * correct / len(images),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", choices=("resnet50", "resnet18"), default="resnet50",
                    help="resnet50 (week 1's architecture); resnet18 is C7's fallback")
    ap.add_argument("--epsilons", nargs="+", type=int, default=[0, 1, 3, 5])
    ap.add_argument("--work", type=Path, default=Path.home() / "set_a_work")
    ap.add_argument("--out", type=Path, default=HERE)
    a = ap.parse_args()
    token = hf_token()

    import torch
    if not torch.cuda.is_available():
        sys.exit("no GPU (on Kaggle: Accelerator GPU T4)")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    a.work.mkdir(parents=True, exist_ok=True)
    images, labels, ids = load_subset_images(token, a.work)

    results, t0 = [], time.perf_counter()
    for eps in a.epsilons:
        model, info = load_model(token, a.arch, eps, a.work)
        st = deepest_stage_stats(model.to(device), images, labels, device)
        results.append({"arch": a.arch, "l2_epsilon": eps, "checkpoint": info, **st})
        print(f"{a.arch} eps {eps}: top-1 {st['top1_accuracy']:.2f}%, {STAGE} {st['channels']}x{st['spatial']}, "
              f"mean norm {st['mean_norm']:.4f}, zeros {100 * st['fraction_zero']:.1f}%, dead {st['dead_channels']} "
              f"| {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
        del model
        torch.cuda.empty_cache()

    summary = {
        "models_repo": MODELS_REPO, "models_revision": MODELS_REVISION, "stage": STAGE,
        "preprocessing": {"resize": 256, "center_crop": 224, "mean": MEAN, "std": STD,
                          "weights": f"keys under {PREFIX!r}, prefix removed, torchvision {a.arch}, strict"},
        "images": {"subset_csv": str(SUBSET_CSV.relative_to(ROOT)), "n": len(ids),
                   "ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest()},
        "allow_tf32": False, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "models": results,
    }
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"set_a_stats_{a.arch}.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    lines = [f"# Set (a): {a.arch}, deepest stage ({STAGE}), 10,000-image ImageNet subset", "",
             "| l2 epsilon | top-1 % | mean row norm | mean | zeros % | dead channels |",
             "| --- | --- | --- | --- | --- | --- |"]
    lines += [f"| {r['l2_epsilon']} | {r['top1_accuracy']:.2f} | {r['mean_norm']:.4f} | {r['mean']:.4f} | "
              f"{100 * r['fraction_zero']:.1f} | {r['dead_channels']} |" for r in results]
    (a.out / f"set_a_stats_{a.arch}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
