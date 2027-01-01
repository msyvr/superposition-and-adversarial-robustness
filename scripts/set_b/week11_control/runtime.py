"""Local-only common setup for the control arm and synthetic checks."""

import hashlib
import json
import os
import platform
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
KIT = HERE.parent / "week2_c5"
EXPECTED = {
    "python": "3.12.7",
    "gpu": "NVIDIA A100 80GB PCIe",
    "torch": "2.6.0+cu124",
    "vision": "0.21.0+cu124",
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


TRAINING = {**EXPECTED, "gpu": "Quadro RTX 6000"}


def install(author, *, training=False):
    pins = json.loads((HERE / "upstream.json").read_bytes())
    author = Path(author).resolve()
    for name, pin in pins.items():
        require(
            hashlib.sha256(
                (author / name).read_bytes().replace(b"\r\n", b"\n")
            ).hexdigest()
            == pin,
            name,
        )
    sys.path[:0] = [str(author), str(KIT), str(ROOT / "src")]
    import torch
    import torchvision

    runtime = {
        "python": platform.python_version(),
        "gpu": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__),
        "vision": str(torchvision.__version__),
    }
    require(
        runtime == (TRAINING if training else EXPECTED), f"unexpected runtime {runtime}"
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    saved = Path.cwd()
    try:
        import ckpt_train
        from config import get_default_config, update_config

        for file in pins:
            module = sys.modules.get(Path(file).stem)
            if module is not None:
                require(Path(module.__file__).resolve() == author / file, file)
        cfg = get_default_config(
            testing_mode=False,
            dataset_type="cifar10",
            selected_classes=tuple(range(10)),
        )
        cfg = update_config(cfg, {"training": {"batch_size": 128}})
    finally:
        os.chdir(saved)
    return ckpt_train, cfg, runtime
