"""Tests for scripts/set_a/week3_c5/imagenet_subset.py (week 3, C5). No download: made-up listings."""

import importlib.util
import random
from collections import Counter
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "set_a" / "week3_c5" / "imagenet_subset.py"
_spec = importlib.util.spec_from_file_location("imagenet_subset", _PATH)
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)


def fake_listing(n_classes=1000, per_class=50):
    """Like the validation set: IDs 1..n, classes assigned in a shuffled order."""
    synsets = [f"n{k:08d}" for k in range(n_classes)]
    labels = [s for s in synsets for _ in range(per_class)]
    random.Random(0).shuffle(labels)
    return [(f"ILSVRC2012_val_{i:08d}", s) for i, s in enumerate(labels, start=1)]


def test_parse_name():
    assert S.parse_name("val/ILSVRC2012_val_00000001_n01751748.JPEG") == ("ILSVRC2012_val_00000001", "n01751748")
    assert S.parse_name("ILSVRC2012_val_00049999.JPEG") == ("ILSVRC2012_val_00049999", None)
    with pytest.raises(ValueError):
        S.parse_name("something_else.JPEG")


def test_ten_per_class_and_sorted():
    rows = S.draw_subset(fake_listing(), 10_000, seed=2001)
    assert len(rows) == 10_000
    assert len({r[0] for r in rows}) == 10_000
    assert set(Counter(r[1] for r in rows).values()) == {10}
    assert rows == sorted(rows)


def test_labels_follow_sorted_synsets():
    rows = S.draw_subset(fake_listing(), 10_000, seed=2001)
    order = sorted({r[1] for r in rows})
    assert all(r[2] == order.index(r[1]) for r in rows[:200])


def test_same_seed_same_subset_whatever_the_listing_order():
    images = fake_listing()
    shuffled = images[:]
    random.Random(1).shuffle(shuffled)
    assert S.draw_subset(images, 10_000, 2001) == S.draw_subset(shuffled, 10_000, 2001)


def test_other_seed_other_subset():
    images = fake_listing()
    assert S.draw_subset(images, 10_000, 2001) != S.draw_subset(images, 10_000, 2002)


def test_uneven_size_rejected():
    with pytest.raises(ValueError):
        S.draw_subset(fake_listing(), 10_001, 2001)


def test_check_listing_accepts_the_real_shape_and_rejects_others():
    S.check_listing(fake_listing())
    with pytest.raises(SystemExit):
        S.check_listing(fake_listing()[:-1])
