"""Set (c)'s training data (week 4, task B4): Ilyas et al.'s robust_CIFAR and non_robust_CIFAR, loaded as their README
loads them and served as Bereska et al.'s CIFAR10Dataset serves CIFAR-10."""

import pytest
import torch
from torch.utils.data import RandomSampler, SequentialSampler, TensorDataset

from iuha.constructed import (
    CONSTRUCTED,
    ConstructedCIFAR,
    load_constructed,
    set_c_loaders,
)


def write_set(root, name, images, labels):
    """A constructed set as the archive stores it: lists of tensors, saved with torch.save."""
    folder = root / name
    folder.mkdir(parents=True)
    torch.save(images, folder / "CIFAR_ims")
    torch.save(labels, folder / "CIFAR_lab")
    return folder


def batches(n_per_batch=(6, 4), seed=0):
    g = torch.Generator().manual_seed(seed)
    images = [torch.rand(n, 3, 32, 32, generator=g) for n in n_per_batch]
    labels = [torch.arange(n) % 10 for n in n_per_batch]
    return images, labels


def test_the_two_sets_are_named_as_in_the_archive():
    assert CONSTRUCTED == ("robust_CIFAR", "non_robust_CIFAR")


def test_load_concatenates_the_saved_lists_as_the_readme_does(tmp_path):
    images, labels = batches()
    write_set(tmp_path, "robust_CIFAR", images, labels)
    data, targets = load_constructed(tmp_path, "robust_CIFAR")
    assert torch.equal(data, torch.cat(images))
    assert torch.equal(targets, torch.cat(labels))
    assert data.dtype == torch.float32 and targets.dtype == torch.int64


def test_load_accepts_a_single_saved_tensor(tmp_path):
    images, labels = batches((10,))
    write_set(tmp_path, "non_robust_CIFAR", images[0], labels[0])
    data, targets = load_constructed(tmp_path, "non_robust_CIFAR")
    assert data.shape == (10, 3, 32, 32) and targets.shape == (10,)


def test_load_refuses_any_other_name(tmp_path):
    with pytest.raises(ValueError, match="robust_CIFAR"):
        load_constructed(tmp_path, "drand_CIFAR")


def test_load_refuses_a_file_that_is_not_plain_tensors(tmp_path):
    """The archive is downloaded data: loading must not run pickled code (torch.load with weights_only)."""
    folder = tmp_path / "robust_CIFAR"
    folder.mkdir()
    torch.save({"images": torch.zeros(1, 3, 32, 32), "hook": RandomSampler([1])}, folder / "CIFAR_ims")
    torch.save([torch.zeros(1, dtype=torch.int64)], folder / "CIFAR_lab")
    with pytest.raises(Exception):  # noqa: B017 (torch raises UnpicklingError or RuntimeError by version)
        load_constructed(tmp_path, "robust_CIFAR")


@pytest.mark.parametrize(
    ("images", "labels", "message"),
    [
        ([torch.rand(4, 3, 28, 28)], [torch.arange(4)], "shape"),
        ([torch.rand(4, 3, 32, 32)], [torch.arange(3)], "labels"),
        ([torch.rand(4, 3, 32, 32) + 1.5], [torch.arange(4)], r"\[0, 1\]"),
        ([torch.full((4, 3, 32, 32), float("nan"))], [torch.arange(4)], "finite"),
        ([torch.rand(4, 3, 32, 32)], [torch.tensor([0, 1, 2, 10])], "0 to 9"),
    ],
)
def test_load_refuses_data_that_is_not_ten_class_cifar_images(tmp_path, images, labels, message):
    write_set(tmp_path, "robust_CIFAR", images, labels)
    with pytest.raises(ValueError, match=message):
        load_constructed(tmp_path, "robust_CIFAR")


def test_dataset_serves_each_image_untransformed_as_the_authors_class_does(tmp_path):
    images, labels = batches()
    write_set(tmp_path, "robust_CIFAR", images, labels)
    ds = ConstructedCIFAR(tmp_path, "robust_CIFAR")
    assert len(ds) == 10
    x, y = ds[7]
    assert torch.equal(x, torch.cat(images)[7]) and x.dtype == torch.float32
    assert int(y) == int(torch.cat(labels)[7]) and y.dtype == torch.int64


def test_dataset_has_the_authors_attributes_and_metadata(tmp_path):
    images, labels = batches()
    write_set(tmp_path, "non_robust_CIFAR", images, labels)
    ds = ConstructedCIFAR(tmp_path, "non_robust_CIFAR")
    assert ds.data.shape == (10, 3, 32, 32) and ds.targets.shape == (10,)
    assert ds.selected_classes is None and ds.target_size == 32 and ds.train and ds.num_channels == 3
    meta = ds.get_metadata()
    assert meta["name"] == "non_robust_CIFAR" and meta["num_samples"] == 10 and meta["num_classes"] == 10
    assert meta["image_size"] == 32 and meta["num_channels"] == 3 and meta["cmap"] is None


def test_loaders_train_on_the_constructed_set_and_validate_on_the_given_test_set(tmp_path):
    images, labels = batches()
    write_set(tmp_path, "robust_CIFAR", images, labels)
    test_set = TensorDataset(torch.rand(5, 3, 32, 32), torch.arange(5))
    train_loader, val_loader = set_c_loaders(tmp_path, "robust_CIFAR", test_set, batch_size=4)
    assert isinstance(train_loader.dataset, ConstructedCIFAR) and isinstance(train_loader.sampler, RandomSampler)
    assert val_loader.dataset is test_set and isinstance(val_loader.sampler, SequentialSampler)
    assert train_loader.batch_size == 4 and val_loader.batch_size == 4


def test_the_shuffle_follows_the_global_seed_as_the_authors_loaders_do(tmp_path):
    """ckpt_train seeds torch before training, and the loader's order then follows that seed."""
    images, labels = batches((10, 10))
    write_set(tmp_path, "robust_CIFAR", images, labels)
    test_set = TensorDataset(torch.rand(2, 3, 32, 32), torch.arange(2))

    def first_labels(seed):
        train_loader, _ = set_c_loaders(tmp_path, "robust_CIFAR", test_set, batch_size=20)
        torch.manual_seed(seed)
        return next(iter(train_loader))[1]

    assert torch.equal(first_labels(42), first_labels(42))
    assert not torch.equal(first_labels(42), first_labels(43))


def test_load_refuses_plain_tensors_in_another_container(tmp_path):
    """weights_only lets a dict of tensors through; the loader still wants a tensor or a list of them."""
    folder = tmp_path / "robust_CIFAR"
    folder.mkdir()
    torch.save({"images": torch.rand(2, 3, 32, 32)}, folder / "CIFAR_ims")
    torch.save([torch.arange(2)], folder / "CIFAR_lab")
    with pytest.raises(ValueError, match="not a tensor"):
        load_constructed(tmp_path, "robust_CIFAR")
