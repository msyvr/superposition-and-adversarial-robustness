"""Set (c)'s training data (week 4, task B4): Ilyas et al.'s constructed CIFAR-10 sets, for Bereska et al.'s code.

Written by team iuha (Track B). robust_CIFAR and non_robust_CIFAR come from the archive that
github.com/MadryLab/constructed-datasets links (andrewilyas.com/datasets.tar). Each set is a folder holding CIFAR_ims
and CIFAR_lab, lists of tensors saved with torch.save, which their README loads as torch.cat(torch.load(...)).
load_constructed does the same, with weights_only=True so a downloaded file cannot run pickled code.

ConstructedCIFAR serves a set as Bereska et al.'s CIFAR10Dataset (experiments/adversarial/datasets_adversarial.py,
commit acd8e77) serves CIFAR-10 with all ten classes at full size: float32 images [N, 3, 32, 32] in [0, 1], int64
labels, and __getitem__ returning (image, label) with no transform, since their pipeline has no augmentation and no
normalization. set_c_loaders builds the two loaders as their create_dataloaders does (training shuffled, validation in
order, one batch size), with the constructed set for training and the real CIFAR-10 test set for validation.
"""

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

CONSTRUCTED = ("robust_CIFAR", "non_robust_CIFAR")
IMAGES, LABELS = "CIFAR_ims", "CIFAR_lab"
SHAPE = (3, 32, 32)
CLASSES = 10
RANGE_TOLERANCE = 1e-6  # images saved as float may sit a rounding error outside [0, 1]


def _load_tensor(path: Path) -> torch.Tensor:
    """A saved tensor or list of tensors, concatenated; weights_only refuses anything but plain tensors."""
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(loaded, (list, tuple)):
        return torch.cat(list(loaded))
    if isinstance(loaded, torch.Tensor):
        return loaded
    raise ValueError(f"{path} holds {type(loaded).__name__}, not a tensor or a list of tensors")


def _check(data: torch.Tensor, targets: torch.Tensor, name: str) -> None:
    if data.ndim != 4 or tuple(data.shape[1:]) != SHAPE:
        raise ValueError(f"{name}: images have shape {tuple(data.shape)}, not [N, 3, 32, 32]")
    if targets.ndim != 1 or targets.shape[0] != data.shape[0]:
        raise ValueError(f"{name}: {tuple(targets.shape)} labels for {data.shape[0]} images")
    if not torch.isfinite(data).all():
        raise ValueError(f"{name}: an image value is not finite")
    low, high = float(data.min()), float(data.max())
    if low < -RANGE_TOLERANCE or high > 1 + RANGE_TOLERANCE:
        raise ValueError(f"{name}: image values run from {low} to {high}, outside [0, 1]")
    if targets.is_floating_point() or int(targets.min()) < 0 or int(targets.max()) >= CLASSES:
        raise ValueError(f"{name}: labels must be integers from 0 to 9")


def load_constructed(root: str | Path, name: str) -> tuple[torch.Tensor, torch.Tensor]:
    """One constructed set's images (float32) and labels (int64), as the README loads them, checked."""
    if name not in CONSTRUCTED:
        raise ValueError(f"name must be one of {CONSTRUCTED}, got {name!r}")
    folder = Path(root) / name
    data, targets = _load_tensor(folder / IMAGES), _load_tensor(folder / LABELS)
    _check(data, targets, name)
    return data.float().contiguous(), targets.long()


class ConstructedCIFAR(Dataset):
    """A constructed set with the attributes and behaviour of Bereska et al.'s CIFAR10Dataset (training split, all
    ten classes, 32 x 32, colour)."""

    def __init__(self, root: str | Path, name: str) -> None:
        self.data, self.targets = load_constructed(root, name)
        self.name = name
        self.selected_classes = None
        self.target_size = SHAPE[1]
        self.train = True
        self.num_channels = SHAPE[0]

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.targets[idx]

    def get_metadata(self) -> dict:
        return {"name": self.name, "num_samples": len(self), "num_classes": CLASSES, "image_size": self.target_size,
                "num_channels": self.num_channels, "cmap": None}


def set_c_loaders(root: str | Path, name: str, test_dataset: Dataset, batch_size: int) -> tuple[DataLoader, DataLoader]:
    """Bereska et al.'s create_dataloaders, with the constructed set for training and `test_dataset` (the real
    CIFAR-10 test set) for validation."""
    train_loader = DataLoader(ConstructedCIFAR(root, name), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(test_dataset, batch_size=batch_size)
    return train_loader, val_loader
