"""Week 9 Z3 (main-track version only): a loader for MadryLab's CIFAR-10 ResNet-50s, l2 epsilon 0, 0.25, 0.5, 1.0.

A loader and an accuracy check only. No activations, autoencoder fits or results uploads happen here; the four models
are measured in week 10.

The checkpoints are the robustness library's (github.com/MadryLab/robustness, "Pretrained models", CIFAR10 L2-norm
ResNet50): cifar_nat.pt, cifar_l2_0_25.pt, cifar_l2_0_5.pt, cifar_l2_1_0.pt. Download the four files by hand from the
links in that README into one folder, then:

    uv run python scripts/set_a/week9_cifar10_resnet50/cifar10_resnet50.py pin --dir <folder>

pin hashes the four files without opening them and writes checkpoints.json (SHA-256 and size of each). Commit it. Every
later load checks a file against these pins before unpickling it (as week 8's pinned ImageNet loader, #89). The pins
are taken at first download: they guarantee every run uses the same bytes, not that the bytes are MadryLab's.

    uv run --with huggingface_hub python scripts/set_a/week9_cifar10_resnet50/cifar10_resnet50.py \
        accuracy --dir <folder>

accuracy loads each model and measures clean top-1 on the 10,000 CIFAR-10 test images (the team's copy on Hugging
Face, algoverse-iua/week2-c1-checkpoints, data/cifar-10-batches-py, read with HF_TOKEN; or --cifar-dir with a local
cifar-10-batches-py). The batch file's MD5 is checked before it is unpickled. A model more than 1 point from the
published clean accuracy fails the check (week 7's convention): it is reported and the command exits nonzero, and it is
not measured in week 10. Writes accuracy.json and accuracy.md beside this script. TF32 off.

The robust checkpoints also store training objects pickled with dill under an old Python (a function that Python 3.13
cannot rebuild). The loader never runs them: load_checkpoint() unpickles with an allowlist (tensors, storages,
OrderedDict) and replaces every other global, dill's included, with an inert placeholder. A placeholder that ends up in
the model's weights makes the strict load fail, so nothing is silently dropped. Files are unpickled only after their
SHA-256 matches the pin.

The architecture is the robustness library's CIFAR ResNet-50 (cifar_models/resnet.py), written out here so the loader
needs no extra package: a 3x3 stride-1 stem with no max pool, bottleneck blocks [3, 4, 6, 3], and a linear head after a
4x4 average pool. The weights load with strict=True, so a key or shape mismatch stops the load; the accuracy check
tests the rest. The deepest stage, layer4, gives 2048 channels at 4 x 4 positions on a 32 x 32 image. The library's
normalizer (CIFAR-10 mean and std, after clamping to [0, 1]) is applied by normalize(); its stored values are checked
against the constants below.
"""

import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PINS = HERE / "checkpoints.json"
HF_REPO = "algoverse-iua/week2-c1-checkpoints"
CIFAR_HF_PATH = "data/cifar-10-batches-py"
TEST_BATCH_MD5 = "40351d587109b95175f43aff81a1287e"   # torchvision's checksum for cifar-10-batches-py/test_batch
SOURCE = "https://github.com/MadryLab/robustness (README, Pretrained models, CIFAR10 L2-norm ResNet50)"

# epsilon label -> (file, published clean top-1 %), from the README's "CIFAR10 L2-robust accuracy" table, eps-test 0.0
MODELS = {
    "0": ("cifar_nat.pt", 95.25),
    "0.25": ("cifar_l2_0_25.pt", 92.77),
    "0.5": ("cifar_l2_0_5.pt", 90.83),
    "1.0": ("cifar_l2_1_0.pt", 81.62),
}
ACCURACY_TOLERANCE = 1.0                      # points; week 7's convention
MEAN = (0.4914, 0.4822, 0.4465)               # the robustness library's CIFAR-10 normalizer
STD = (0.2023, 0.1994, 0.2010)
MODEL_PREFIXES = ("module.model.", "model.")  # the classifier; module.attacker.* and module.normalizer.* are dropped


def sha256_of(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pin(folder: Path) -> dict:
    """Hash the four files (never unpickled here) and write checkpoints.json."""
    rows = []
    for label, (name, published) in MODELS.items():
        path = folder / name
        if not path.is_file():
            raise FileNotFoundError(f"missing {name} in {folder}")
        rows.append({"epsilon_l2": label, "file": name, "sha256": sha256_of(path), "size_bytes": path.stat().st_size,
                     "published_clean_top1": published})
    data = {"source": SOURCE, "pinned_on": time.strftime("%Y-%m-%d"), "architecture": "resnet50 (CIFAR)",
            "checkpoints": rows}
    PINS.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    return data


def pinned(label: str) -> dict:
    """The pinned row for one epsilon label; the pins must cover exactly the four models."""
    if label not in MODELS:
        raise ValueError(f"unknown epsilon label {label!r}; use one of {list(MODELS)}")
    if not PINS.exists():
        raise FileNotFoundError(f"{PINS.name} not found: run the pin command first")
    rows = json.loads(PINS.read_text(encoding="utf-8"))["checkpoints"]
    if sorted(r["epsilon_l2"] for r in rows) != sorted(MODELS):
        raise ValueError(f"{PINS.name} must pin exactly the four models")
    row = next(r for r in rows if r["epsilon_l2"] == label)
    if row["file"] != MODELS[label][0] or len(row["sha256"]) != 64 or row["size_bytes"] <= 0:
        raise ValueError(f"invalid pin for epsilon {label}")
    return row


def verify(folder: Path, label: str) -> Path:
    """The checkpoint's path, after its size and SHA-256 match the pin. Nothing is unpickled before this passes."""
    row = pinned(label)
    path = folder / row["file"]
    if not path.is_file():
        raise FileNotFoundError(f"missing {row['file']} in {folder}")
    if path.stat().st_size != row["size_bytes"]:
        raise ValueError(f"size mismatch before deserialization: {row['file']}")
    if sha256_of(path) != row["sha256"]:
        raise ValueError(f"SHA-256 mismatch before deserialization: {row['file']}")
    return path


def strip_model_weights(state: dict) -> dict:
    """The classifier's weights, prefix removed; the attacker's copy and the normalizer are dropped."""
    for prefix in MODEL_PREFIXES:
        weights = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
        if weights:
            return weights
    raise ValueError(f"no keys under {MODEL_PREFIXES} in the checkpoint; first keys: {list(state)[:5]}")


def check_normalizer(state: dict) -> None:
    """The checkpoint's stored normalizer must be the CIFAR-10 constants normalize() applies."""
    for key, expected in (("module.normalizer.new_mean", MEAN), ("module.normalizer.new_std", STD)):
        if key not in state:
            continue                                  # an unwrapped checkpoint stores no normalizer
        values = [float(v) for v in state[key].flatten()]
        if len(values) != 3 or any(abs(a - b) > 1e-4 for a, b in zip(values, expected)):
            raise ValueError(f"{key} is {values}, expected {expected}")


class _Inert:
    """Stands in for any global outside the allowlist; accepts and discards whatever the pickle passes it."""

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass

    def __call__(self, *args, **kwargs):
        return _Inert()


def _allowed(module: str, name: str) -> bool:
    if module == "collections" and name == "OrderedDict":
        return True
    if module == "torch._utils" and name.startswith("_rebuild_"):
        return True
    if module == "torch._tensor" and name == "_rebuild_from_type_v2":
        return True
    return module == "torch" and (name.endswith("Storage") or name in ("Size", "device", "dtype"))


class _RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if _allowed(module, name):
            return super().find_class(module, name)
        return _Inert


class _RestrictedPickle:
    """A pickle module for torch.load(pickle_module=...): allowlisted globals only."""
    Unpickler = _RestrictedUnpickler

    @staticmethod
    def load(file, **kwargs):
        return _RestrictedUnpickler(file, **kwargs).load()


def load_checkpoint(path: Path):
    """Unpickle a verified checkpoint without running anything it stores outside the allowlist."""
    import torch
    return torch.load(path, map_location="cpu", weights_only=False, pickle_module=_RestrictedPickle)


def build_resnet50(num_classes: int = 10):
    """The robustness library's CIFAR ResNet-50 (cifar_models/resnet.py), same module names."""
    import torch.nn.functional as F
    from torch import nn

    class Bottleneck(nn.Module):
        expansion = 4

        def __init__(self, in_planes, planes, stride=1):
            super().__init__()
            self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
            self.bn1 = nn.BatchNorm2d(planes)
            self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(planes)
            self.conv3 = nn.Conv2d(planes, self.expansion * planes, kernel_size=1, bias=False)
            self.bn3 = nn.BatchNorm2d(self.expansion * planes)
            self.shortcut = nn.Sequential()
            if stride != 1 or in_planes != self.expansion * planes:
                self.shortcut = nn.Sequential(
                    nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                    nn.BatchNorm2d(self.expansion * planes))

        def forward(self, x):
            out = F.relu(self.bn1(self.conv1(x)))
            out = F.relu(self.bn2(self.conv2(out)))
            out = self.bn3(self.conv3(out))
            return F.relu(out + self.shortcut(x))

    class ResNet(nn.Module):
        def __init__(self, num_blocks=(3, 4, 6, 3)):
            super().__init__()
            self.in_planes = 64
            self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(64)
            self.layer1 = self._make_layer(64, num_blocks[0], 1)
            self.layer2 = self._make_layer(128, num_blocks[1], 2)
            self.layer3 = self._make_layer(256, num_blocks[2], 2)
            self.layer4 = self._make_layer(512, num_blocks[3], 2)
            self.linear = nn.Linear(512 * Bottleneck.expansion, num_classes)

        def _make_layer(self, planes, blocks, stride):
            layers = []
            for s in [stride] + [1] * (blocks - 1):
                layers.append(Bottleneck(self.in_planes, planes, s))
                self.in_planes = planes * Bottleneck.expansion
            return nn.Sequential(*layers)

        def forward(self, x):
            out = F.relu(self.bn1(self.conv1(x)))
            out = self.layer4(self.layer3(self.layer2(self.layer1(out))))
            out = F.avg_pool2d(out, 4)
            return self.linear(out.view(out.size(0), -1))

    return ResNet()


def normalize(images):
    """uint8 [N, 3, 32, 32] -> the model's input, as the robustness library's normalizer computes it."""
    import torch
    x = (images.float() / 255).clamp(0, 1)
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def _plain(value):
    """A stored value for the provenance record: a number or string as is, anything else (e.g. a tensor) as text."""
    if value is None or isinstance(value, (int, float, str)):
        return value
    return str(getattr(value, "tolist", lambda: value)())


def load_model(folder: Path, label: str):
    """The verified model in eval mode on the CPU, and its provenance."""
    path = verify(folder, label)
    ckpt = load_checkpoint(path)
    state = ckpt.get("model", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
    check_normalizer(state)
    model = build_resnet50()
    model.load_state_dict(strip_model_weights(state), strict=True)
    row = pinned(label)
    return model.eval(), {"epsilon_l2": label, "file": row["file"], "sha256": row["sha256"],
                          "epoch": _plain(ckpt.get("epoch")) if isinstance(ckpt, dict) else None}


def load_test_set(cifar_dir: Path | None, work: Path):
    """The 10,000 CIFAR-10 test images as uint8 [N, 3, 32, 32] and their labels, in the file's order."""
    if cifar_dir is None:
        from huggingface_hub import hf_hub_download
        token = os.environ.get("HF_TOKEN")
        if not token:
            sys.exit("set HF_TOKEN (a read token for algoverse-iua) or pass --cifar-dir")
        batch = Path(hf_hub_download(HF_REPO, f"{CIFAR_HF_PATH}/test_batch", token=token,
                                     cache_dir=work / "hf_cache"))
    else:
        batch = cifar_dir / "test_batch"
    digest = hashlib.md5(batch.read_bytes()).hexdigest()
    if digest != TEST_BATCH_MD5:
        sys.exit(f"test_batch MD5 {digest} is not CIFAR-10's {TEST_BATCH_MD5}; not unpickling it")
    with batch.open("rb") as f:
        data = pickle.load(f, encoding="bytes")   # the checksum above passed
    import torch
    images = torch.as_tensor(data[b"data"]).view(-1, 3, 32, 32)
    labels = torch.as_tensor(data[b"labels"])
    return images, labels


def accuracy_gate(measured: float, published: float) -> bool:
    return abs(measured - published) <= ACCURACY_TOLERANCE


def run_accuracy(folder: Path, cifar_dir: Path | None, work: Path) -> int:
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images, labels = load_test_set(cifar_dir, work)
    rows = []
    for label, (_, published) in MODELS.items():
        model, info = load_model(folder, label)
        model.to(device)
        correct = 0
        with torch.no_grad():
            for i in range(0, len(images), 500):
                logits = model(normalize(images[i:i + 500].to(device)))
                correct += int((logits.argmax(1).cpu() == labels[i:i + 500]).sum())
        top1 = 100 * correct / len(images)
        ok = accuracy_gate(top1, published)
        rows.append({**info, "clean_top1": top1, "published_clean_top1": published,
                     "difference": round(top1 - published, 2), "passes": ok})
        print(f"eps {label}: clean top-1 {top1:.2f}% (published {published:.2f}, {top1 - published:+.2f} points)"
              f"{'' if ok else '  FAILS the 1-point check'}", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    out = {"task": "week 9 Z3", "test_images": len(images), "tolerance_points": ACCURACY_TOLERANCE,
           "device": gpu, "torch": torch.__version__, "tf32": False, "models": rows}
    (HERE / "accuracy.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    lines = ["# Week 9 Z3: MadryLab's CIFAR-10 ResNet-50s, clean top-1 on the 10,000 test images", "",
             (f"Device {gpu}, torch {torch.__version__}, TF32 off. A model more than {ACCURACY_TOLERANCE:g} point "
              "from its published clean accuracy fails and is not measured."), "",
             "| l2 epsilon | file | clean top-1 % | published % | difference | passes |",
             "| --- | --- | --- | --- | --- | --- |"]
    lines += [f"| {r['epsilon_l2']} | {r['file']} | {r['clean_top1']:.2f} | {r['published_clean_top1']:.2f} | "
              f"{r['difference']:+.2f} | {'yes' if r['passes'] else 'no'} |" for r in rows]
    (HERE / "accuracy.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0 if all(r["passes"] for r in rows) else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("pin", help="hash the four downloaded checkpoints and write checkpoints.json")
    p.add_argument("--dir", type=Path, required=True)
    a = sub.add_parser("accuracy", help="clean top-1 of each pinned model against its published value")
    a.add_argument("--dir", type=Path, required=True)
    a.add_argument("--cifar-dir", type=Path, default=None, help="a local cifar-10-batches-py folder")
    a.add_argument("--work", type=Path, default=Path("work_cifar10_resnet50"))
    args = parser.parse_args(argv)
    if args.command == "pin":
        for row in pin(args.dir)["checkpoints"]:
            print(f"eps {row['epsilon_l2']}: {row['file']} {row['sha256'][:12]} {row['size_bytes']} bytes")
        print(f"wrote {PINS.relative_to(HERE.parents[2])}")
        return 0
    return run_accuracy(args.dir, args.cifar_dir, args.work)


if __name__ == "__main__":
    sys.exit(main())