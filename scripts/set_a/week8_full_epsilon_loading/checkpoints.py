"""Opt-in checkpoint loading/path helpers, not a registered measurement runner.

Legacy set_a_stats.py and set_a_measure.py remain unchanged. This API has no
entry point that runs fits, writes Hub results, or classifies a full series.
"""

import hashlib
import importlib.util
import json
import re
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MODELS_REPO = "madrylab/robust-imagenet-models"
MODELS_REVISION = "3f04ac96136001cfe402022100728124cbe3fac5"


@dataclass(frozen=True)
class Checkpoint:
    architecture: str
    norm: str
    epsilon_file_label: str
    file: str
    sha256: str
    size_bytes: int

    @property
    def pixel_radius(self) -> Fraction:
        """The Linf filename is a numerator over 255; L2 is not divided by 255."""
        value = Fraction(self.epsilon_file_label)
        return value / 255 if self.norm == "linf" else value


@lru_cache(maxsize=1)
def _inventory():
    data = json.loads((HERE / "checkpoints.json").read_text(encoding="utf-8"))
    if data["models_repo"] != MODELS_REPO or data["models_revision"] != MODELS_REVISION:
        raise ValueError("extension inventory repository/revision differs from its fixed pins")
    result = []
    for row in data["checkpoints"]:
        entry = Checkpoint(**{key: row[key] for key in Checkpoint.__dataclass_fields__})
        if entry.norm not in ("l2", "linf") or entry.architecture not in ("resnet18", "resnet50"):
            raise ValueError("unsupported checkpoint family")
        if not re.fullmatch(r"(?:0|[1-9]\d*)(?:\.\d+)?", entry.epsilon_file_label):
            raise ValueError("checkpoint labels must be nonnegative decimal strings")
        if entry.file != f"{entry.architecture}_{entry.norm}_eps{entry.epsilon_file_label}.ckpt":
            raise ValueError("checkpoint filename does not match its exact label")
        if not re.fullmatch(r"[0-9a-f]{64}", entry.sha256) or entry.size_bytes <= 0:
            raise ValueError("invalid checkpoint integrity pin")
        if entry.pixel_radius != Fraction(row["epsilon_pixel_fraction"]):
            raise ValueError("checkpoint radius units disagree with the pinned manifest")
        result.append(entry)
    keys = {(x.architecture, x.norm, Fraction(x.epsilon_file_label)) for x in result}
    if len(result) != 26 or len(keys) != 26 or len({x.file for x in result}) != 26:
        raise ValueError("expected 26 distinct pinned checkpoints")
    return tuple(result)


def resolve(architecture: str, norm: str, epsilon_label: str, *, allow_extension: bool = False) -> Checkpoint:
    """Resolve an explicit decimal *filename label*, never a floating-point radius.

    Equivalent decimal labels are matched to the manifest's exact filename:
    L2 label '1.0' resolves eps1.ckpt, while Linf label '1' resolves eps1.0.ckpt.
    For Linf, label '1' means 1/255, not an absolute pixel-space radius of one.
    """
    if allow_extension is not True:
        raise ValueError("the unregistered extension requires explicit allow_extension=True")
    if not isinstance(epsilon_label, str) or not re.fullmatch(r"(?:0|[1-9]\d*)(?:\.\d+)?", epsilon_label):
        raise ValueError("use a decimal checkpoint-label string, not a float or pixel-radius fraction")
    value = Fraction(epsilon_label)
    matches = [x for x in _inventory() if x.architecture == architecture and x.norm == norm
               and Fraction(x.epsilon_file_label) == value]
    if len(matches) != 1:
        raise ValueError("architecture/norm/radius is not one of the 26 pinned checkpoints")
    return matches[0]


def _pinned(checkpoint: Checkpoint) -> Checkpoint:
    expected = resolve(checkpoint.architecture, checkpoint.norm, checkpoint.epsilon_file_label, allow_extension=True)
    if checkpoint != expected:
        raise ValueError("checkpoint fields do not match the fixed extension inventory")
    return expected


def reference_checkpoint(checkpoint: Checkpoint) -> Checkpoint:
    """Identify the same-architecture, same-norm zero; do not choose how it is measured."""
    entry = _pinned(checkpoint)
    return resolve(entry.architecture, entry.norm, "0", allow_extension=True)


def result_dir(checkpoint: Checkpoint) -> str:
    """A proposed namespace, disjoint from legacy set_a_c6; no directories are created."""
    entry = _pinned(checkpoint)
    return f"set_a_full_eps/{entry.norm}/{entry.architecture}/eps_{entry.epsilon_file_label}/layer4"


def reference_path(checkpoint: Checkpoint) -> str:
    """Proposed reference location only; no implicit copying, refitting or fallback."""
    return f"{result_dir(reference_checkpoint(checkpoint))}/stats.json"


def load_model(token: str, checkpoint: Checkpoint, work: Path, *, allow_extension: bool = False):
    """Explicit loading API for a future reviewed runner; verify bytes before unpickling.

    No preprocessing, activations, fits, references or result uploads happen here.
    The fallback matches the legacy loader, but only after the pinned SHA passes.
    """
    if allow_extension is not True:
        raise ValueError("loading the unregistered extension requires explicit allow_extension=True")
    entry = _pinned(checkpoint)
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(MODELS_REPO, entry.file, revision=MODELS_REVISION, token=token,
                                cache_dir=Path(work) / "hf_cache"))
    with path.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    if sha != entry.sha256:
        raise ValueError(f"checkpoint SHA-256 mismatch before deserialization: {entry.file}")
    if path.stat().st_size != entry.size_bytes:
        raise ValueError(f"checkpoint size mismatch before deserialization: {entry.file}")
    import torch
    import torchvision

    legacy = ROOT / "scripts" / "set_a" / "week3_c6" / "set_a_stats.py"
    spec = importlib.util.spec_from_file_location("set_a_extension_legacy", legacy)
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:  # noqa: BLE001 - same trusted-checkpoint fallback as the legacy loader, after SHA verification
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt.get("state_dict", ckpt))
    model = getattr(torchvision.models, entry.architecture)(weights=None)
    model.load_state_dict(base.strip_model_weights(state), strict=True)
    return model.eval(), {"file": entry.file, "sha256": sha, "epoch": ckpt.get("epoch"),
                          "architecture": entry.architecture, "norm": entry.norm,
                          "epsilon_file_label": entry.epsilon_file_label,
                          "epsilon_pixel_fraction": str(entry.pixel_radius),
                          "models_repo": MODELS_REPO, "models_revision": MODELS_REVISION}
