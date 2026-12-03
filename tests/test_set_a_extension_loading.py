"""Extension checkpoint contracts: no downloads, real weights, Torch imports or GPU."""

import importlib.util
import json
import sys
import types
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "scripts" / "set_a" / "week8_full_epsilon_loading"
SPEC = importlib.util.spec_from_file_location("set_a_extension_checkpoints", FOLDER / "checkpoints.py")
C = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = C
SPEC.loader.exec_module(C)


def resolve(arch, norm, label):
    return C.resolve(arch, norm, label, allow_extension=True)


def test_no_opt_in_rejects_before_inventory_or_download(monkeypatch, tmp_path):
    entry = resolve("resnet18", "l2", "0.01")
    monkeypatch.setattr(C, "_inventory", lambda: pytest.fail("must reject before reading extension inputs"))
    with pytest.raises(ValueError, match="explicit allow_extension"):
        C.resolve("resnet18", "l2", "0.01")
    with pytest.raises(ValueError, match="explicit allow_extension"):
        C.load_model("unused", entry, tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("label", [0.5, 1, "1/255", "nan", "inf", "1e-2", "-1", "../0"])
def test_pixel_fractions_floats_and_path_fragments_are_not_filename_labels(label):
    with pytest.raises(ValueError, match="decimal checkpoint-label string"):
        resolve("resnet18", "linf", label)


@pytest.mark.parametrize("arch,norm,label,filename", [
    ("resnet18", "l2", "0.01", "resnet18_l2_eps0.01.ckpt"),
    ("resnet50", "l2", "0.10", "resnet50_l2_eps0.1.ckpt"),
    ("resnet18", "l2", "1.0", "resnet18_l2_eps1.ckpt"),
    ("resnet18", "linf", "1", "resnet18_linf_eps1.0.ckpt"),
    ("resnet18", "linf", "0.50", "resnet18_linf_eps0.5.ckpt"),
])
def test_manifest_filename_is_used_instead_of_float_formatting(arch, norm, label, filename):
    assert resolve(arch, norm, label).file == filename


def test_all_twenty_six_pins_resolve_once_without_namespace_collisions():
    rows = json.loads((FOLDER / "checkpoints.json").read_text(encoding="utf-8"))["checkpoints"]
    resolved = [resolve(r["architecture"], r["norm"], r["epsilon_file_label"]) for r in rows]
    assert len(resolved) == len({r.file for r in resolved}) == 26
    assert len({C.result_dir(r) for r in resolved}) == 26
    assert all(r.sha256 == row["sha256"] for r, row in zip(resolved, rows))
    assert all(not C.result_dir(r).startswith("set_a_c6/") for r in resolved)


def test_linf_numerator_is_divided_by_255_but_l2_is_not():
    assert resolve("resnet18", "l2", "0.5").pixel_radius == Fraction(1, 2)
    assert resolve("resnet18", "linf", "0.5").pixel_radius == Fraction(1, 510)
    assert resolve("resnet18", "linf", "2").pixel_radius == Fraction(2, 255)


def test_zero_reference_cannot_cross_norm_or_architecture():
    l2 = resolve("resnet18", "l2", "0.03")
    linf = resolve("resnet18", "linf", "2")
    wide = resolve("resnet50", "l2", "0.03")
    zeros = [C.reference_checkpoint(x) for x in (l2, linf, wide)]
    assert [z.file for z in zeros] == ["resnet18_l2_eps0.ckpt", "resnet18_linf_eps0.ckpt", "resnet50_l2_eps0.ckpt"]
    assert len({z.sha256 for z in zeros}) == 3
    assert len({C.reference_path(x) for x in (l2, linf, wide)}) == 3
    assert C.reference_path(linf) == "set_a_full_eps/linf/resnet18/eps_0/layer4/stats.json"


@pytest.mark.parametrize("arch,norm,label", [("resnet50", "linf", "1"), ("resnet18", "l2", "2"), ("resnet18", "linf", "3")])
def test_unlisted_model_radius_is_rejected(arch, norm, label):
    with pytest.raises(ValueError, match="not one of the 26"):
        resolve(arch, norm, label)


def test_altered_spec_is_rejected_before_downloading(monkeypatch, tmp_path):
    entry = replace(resolve("resnet18", "l2", "0.01"), sha256="0" * 64)
    fake = types.ModuleType("huggingface_hub")
    fake.hf_hub_download = lambda *a, **kw: pytest.fail("must not download a modified pin")
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    with pytest.raises(ValueError, match="do not match"):
        C.load_model("unused", entry, tmp_path, allow_extension=True)


def test_wrong_bytes_fail_before_torch_deserialization(monkeypatch, tmp_path):
    bad = tmp_path / "not-weights.bin"
    bad.write_bytes(b"tiny test fixture, not a model")
    calls = []
    fake = types.ModuleType("huggingface_hub")

    def download(*args, **kwargs):
        calls.append((args, kwargs))
        return str(bad)

    fake.hf_hub_download = download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(load=lambda *a, **kw: pytest.fail("unverified pickle was loaded")))
    entry = resolve("resnet18", "linf", "0.5")
    with pytest.raises(ValueError, match="SHA-256 mismatch before deserialization"):
        C.load_model("unused", entry, tmp_path, allow_extension=True)
    assert calls == [((C.MODELS_REPO, "resnet18_linf_eps0.5.ckpt"),
                      {"revision": C.MODELS_REVISION, "token": "unused", "cache_dir": tmp_path / "hf_cache"})]


def test_legacy_loader_still_uses_integer_l2_filename_and_strict_architecture(monkeypatch, tmp_path):
    path = ROOT / "scripts" / "set_a" / "week3_c6" / "set_a_stats.py"
    spec = importlib.util.spec_from_file_location("legacy_set_a_stats", path)
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    fixture = tmp_path / "legacy-fixture.bin"
    fixture.write_bytes(b"not real model weights")
    downloads, states = [], []
    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.hf_hub_download = lambda *a, **kw: (downloads.append((a, kw)) or str(fixture))
    fake_torch = types.SimpleNamespace(load=lambda *a, **kw: {"model": {"module.model.weight": "fixture"}, "epoch": 90})

    class Model:
        def load_state_dict(self, weights, strict):
            states.append((weights, strict))

        def eval(self):
            return self

    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torchvision", types.SimpleNamespace(models=types.SimpleNamespace(resnet18=lambda **kw: Model())))
    _, info = legacy.load_model("unused", "resnet18", 1, tmp_path)
    assert downloads[0][0] == (legacy.MODELS_REPO, "resnet18_l2_eps1.ckpt")
    assert states == [({"weight": "fixture"}, True)]
    assert info["epoch"] == 90


def test_legacy_measurement_four_point_default_and_namespace_are_preserved(monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    path = ROOT / "scripts" / "set_a" / "week3_c6" / "set_a_measure.py"
    spec = importlib.util.spec_from_file_location("legacy_set_a_measure", path)
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    assert legacy.EPSILONS == (0, 1, 3, 5)
    assert legacy.result_dir("resnet18", 1, "layer4") == "set_a_c6/resnet18/eps_1/layer4"
