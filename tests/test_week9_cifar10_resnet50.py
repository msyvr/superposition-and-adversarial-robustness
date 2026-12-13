"""Week 9 Z3: the CIFAR-10 ResNet-50 loader's contracts. No downloads, real checkpoints or GPU."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "week9_cifar10_resnet50", ROOT / "scripts" / "set_a" / "week9_cifar10_resnet50" / "cifar10_resnet50.py")
M = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = M
SPEC.loader.exec_module(M)


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """Four fake checkpoint files and a pins file in tmp_path."""
    folder = tmp_path / "ckpts"
    folder.mkdir()
    for i, (name, _) in enumerate(M.MODELS.values()):
        (folder / name).write_bytes(bytes([i]) * (100 + i))
    monkeypatch.setattr(M, "PINS", tmp_path / "checkpoints.json")
    return folder


def test_published_table():
    assert list(M.MODELS) == ["0", "0.25", "0.5", "1.0"]
    assert [a for _, a in M.MODELS.values()] == [95.25, 92.77, 90.83, 81.62]
    assert [f for f, _ in M.MODELS.values()] == ["cifar_nat.pt", "cifar_l2_0_25.pt", "cifar_l2_0_5.pt",
                                                 "cifar_l2_1_0.pt"]


def test_pin_hashes_without_opening(fake, monkeypatch):
    monkeypatch.setattr(M.pickle, "load", lambda *a, **k: pytest.fail("pin must not unpickle"))
    data = M.pin(fake)
    rows = json.loads(M.PINS.read_text(encoding="utf-8"))["checkpoints"]
    assert rows == data["checkpoints"]
    for row in rows:
        content = (fake / row["file"]).read_bytes()
        assert row["sha256"] == hashlib.sha256(content).hexdigest()
        assert row["size_bytes"] == len(content)


def test_pin_requires_all_four(fake):
    (fake / "cifar_l2_0_5.pt").unlink()
    with pytest.raises(FileNotFoundError, match="cifar_l2_0_5.pt"):
        M.pin(fake)


def test_verify_passes_pinned_bytes(fake):
    M.pin(fake)
    assert M.verify(fake, "0.25") == fake / "cifar_l2_0_25.pt"


@pytest.mark.parametrize("change", ["same size", "longer"])
def test_verify_rejects_changed_bytes_before_loading(fake, change):
    M.pin(fake)
    path = fake / "cifar_nat.pt"
    size = path.stat().st_size
    path.write_bytes(b"x" * (size if change == "same size" else size + 1))
    with pytest.raises(ValueError, match="mismatch before deserialization"):
        M.verify(fake, "0")


def test_load_model_checks_pins_before_torch_load(fake, monkeypatch):
    torch = pytest.importorskip("torch")
    M.pin(fake)
    (fake / "cifar_l2_1_0.pt").write_bytes(b"tampered")
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("unpickled before the pin check"))
    with pytest.raises(ValueError, match="mismatch"):
        M.load_model(fake, "1.0")


@pytest.mark.parametrize("label", ["1", "0.10", 0.25, "../0"])
def test_unknown_labels_rejected(fake, label):
    M.pin(fake)
    with pytest.raises(ValueError, match="unknown epsilon label"):
        M.pinned(label)


def test_pins_must_cover_exactly_four(fake):
    M.pin(fake)
    data = json.loads(M.PINS.read_text(encoding="utf-8"))
    data["checkpoints"] = data["checkpoints"][:3]
    M.PINS.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="exactly the four"):
        M.pinned("0")


def test_strip_keeps_only_the_classifier():
    state = {"module.model.conv1.weight": 1, "module.model.linear.bias": 2,
             "module.attacker.model.conv1.weight": 3, "module.normalizer.new_mean": 4,
             "module.attacker.normalize.new_mean": 5}
    assert M.strip_model_weights(state) == {"conv1.weight": 1, "linear.bias": 2}
    with pytest.raises(ValueError, match="no keys under"):
        M.strip_model_weights({"module.attacker.model.conv1.weight": 3})


def test_accuracy_gate_is_one_point():
    assert M.accuracy_gate(94.25, 95.25)
    assert M.accuracy_gate(82.62, 81.62)
    assert not M.accuracy_gate(94.24, 95.25)
    assert not M.accuracy_gate(82.63, 81.62)


def test_architecture_matches_the_robustness_layout():
    torch = pytest.importorskip("torch")
    model = M.build_resnet50().eval()
    keys = model.state_dict()
    assert keys["conv1.weight"].shape == (64, 3, 3, 3)               # CIFAR stem: 3x3, stride 1, no max pool
    assert keys["linear.weight"].shape == (10, 2048)
    assert "layer4.0.shortcut.0.weight" in keys and "layer1.1.shortcut.0.weight" not in keys
    assert sum(1 for k in keys if k.endswith("conv1.weight")) == 1 + 3 + 4 + 6 + 3
    seen = {}
    def record(_module, _inputs, out):
        seen["layer4"] = out.shape    # returns None, so the output is unchanged

    model.layer4.register_forward_hook(record)
    with torch.no_grad():
        logits = model(M.normalize(torch.zeros(2, 3, 32, 32, dtype=torch.uint8)))
    assert logits.shape == (2, 10)
    assert seen["layer4"] == (2, 2048, 4, 4)                         # the deepest stage measured in week 10


def test_strict_load_round_trip_with_robustness_prefixes():
    torch = pytest.importorskip("torch")
    source = M.build_resnet50()
    state = {f"module.model.{k}": v for k, v in source.state_dict().items()}
    state |= {f"module.attacker.model.{k}": v for k, v in source.state_dict().items()}
    state["module.normalizer.new_mean"] = torch.tensor(M.MEAN).view(3, 1, 1)
    state["module.normalizer.new_std"] = torch.tensor(M.STD).view(3, 1, 1)
    M.check_normalizer(state)
    target = M.build_resnet50()
    target.load_state_dict(M.strip_model_weights(state), strict=True)
    x = M.normalize(torch.randint(0, 256, (2, 3, 32, 32), dtype=torch.uint8))
    with torch.no_grad():
        assert torch.equal(source.eval()(x), target.eval()(x))


def test_wrong_normalizer_rejected():
    torch = pytest.importorskip("torch")
    state = {"module.normalizer.new_mean": torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)}
    with pytest.raises(ValueError, match="new_mean"):
        M.check_normalizer(state)


def test_test_set_checksum_checked_before_unpickling(tmp_path, monkeypatch):
    (tmp_path / "test_batch").write_bytes(b"not cifar")
    monkeypatch.setattr(M.pickle, "load", lambda *a, **k: pytest.fail("unpickled before the checksum"))
    with pytest.raises(SystemExit, match="not CIFAR-10's"):
        M.load_test_set(tmp_path, tmp_path)


class _RunsCommand:
    """Pickles as a call to os.system, the way a malicious or foreign checkpoint object would."""

    def __reduce__(self):
        import os
        return (os.system, ("echo this must never run",))


def test_restricted_unpickler_runs_nothing_outside_the_allowlist(monkeypatch):
    import io
    import os
    import pickle
    calls = []
    data = pickle.dumps({"schedule": _RunsCommand(), "epoch": 150})   # pickled before os.system is patched
    assert b"system" in data
    monkeypatch.setattr(os, "system", lambda *a: calls.append(a))
    loaded = M._RestrictedPickle.load(io.BytesIO(data))
    assert loaded["epoch"] == 150
    assert isinstance(loaded["schedule"], M._Inert)
    assert not calls


@pytest.mark.parametrize("zipfile", [True, False])
def test_load_checkpoint_keeps_weights_and_neutralizes_the_rest(tmp_path, zipfile):
    torch = pytest.importorskip("torch")
    model = M.build_resnet50()
    state = {f"module.model.{k}": v for k, v in model.state_dict().items()}
    path = tmp_path / "ckpt.pt"
    torch.save({"model": state, "epoch": 150, "schedule": _RunsCommand()}, path,
               _use_new_zipfile_serialization=zipfile)
    ckpt = M.load_checkpoint(path)
    assert isinstance(ckpt["schedule"], M._Inert)
    restored = M.build_resnet50()
    restored.load_state_dict(M.strip_model_weights(ckpt["model"]), strict=True)
    for key, value in model.state_dict().items():
        assert torch.equal(restored.state_dict()[key], value)


def test_inert_weights_fail_the_strict_load():
    pytest.importorskip("torch")
    state = {f"module.model.{k}": v for k, v in M.build_resnet50().state_dict().items()}
    state["module.model.linear.weight"] = M._Inert()
    with pytest.raises(RuntimeError, match="state_dict"):
        M.build_resnet50().load_state_dict(M.strip_model_weights(state), strict=True)