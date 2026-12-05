"""Offline tests for scripts/x3/week7_b2/construct.py (week 7 B2): no Hub, tiny tensors."""

import hashlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from iuha.measures import count

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("x3_construct", ROOT / "scripts/x3/week7_b2/construct.py")
construct = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(construct)

CFG = {"scale": 2.0, "drop_fraction": 0.25, "drop_seed": 2026120501, "frame_iterations": 1000,
       "frame_tolerance": 1e-10, "layer": "layer4.1", "model": "test", "sae_seed": 1005}


def _inputs(c: int = 8, a: int = 32):
    torch.manual_seed(0)
    sae = count.TiedSAE(c, a)
    with torch.no_grad():
        sae.encoder.bias.uniform_(-0.1, 0.1)
        sae.encoder.bias[5] = -1e6                                    # one atom that never fires
    acts = torch.randn(6, c, 4, generator=torch.Generator().manual_seed(1))
    return acts, {k: v.detach().clone() for k, v in sae.state_dict().items()}


def test_build_writes_the_four_sets_and_records_them(tmp_path):
    acts, state = _inputs()
    rec = construct.build(CFG, acts, state, tmp_path)
    assert rec["atoms"] == 32 and rec["atoms_firing"] == 31
    assert rec["dropped_columns"] == 7                                 # floor(0.25 * 31)
    assert rec["tight_frame"]["converged"]
    for name in construct.SETS:
        path = tmp_path / "sets" / f"{name}.pt"
        assert rec["sets"][name]["sha256"] == construct.sha256(path)
        saved = torch.load(path, weights_only=True)
        assert saved["activations"].shape == acts.shape and saved["set"] == name
    sets = rec["sets"]
    assert sets["xhat"]["squared_gap_to_xhat"] == 0.0 and sets["xhat"]["norm_over_xhat"] == 1.0
    assert sets["double"]["norm_over_xhat"] == pytest.approx(2.0, rel=1e-12)
    assert sets["drop"]["norm_over_xhat"] < 1.0
    assert rec["source_mean_norm"] == pytest.approx(count.mean_activation_norm(acts))
    assert rec["dictionaries_sha256"] == construct.sha256(tmp_path / "sets" / "dictionaries.pt")


def test_build_is_reproducible(tmp_path):
    acts, state = _inputs()
    first = construct.build(CFG, acts, state, tmp_path / "a")
    second = construct.build(CFG, acts, state, tmp_path / "b")
    assert first == second


def test_same_file_by_lfs_sha256_and_by_git_blob(tmp_path):
    local = tmp_path / "f.json"
    local.write_bytes(b'{"a": 1}\n')
    data = local.read_bytes()
    lfs = SimpleNamespace(lfs={"sha256": hashlib.sha256(data).hexdigest()}, blob_id=None)
    blob = SimpleNamespace(lfs=None, blob_id=hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest())
    assert construct.same_file(lfs, local) and construct.same_file(blob, local)
    local.write_bytes(b'{"a": 2}\n')
    assert not construct.same_file(lfs, local) and not construct.same_file(blob, local)


def test_construct_kernel_embeds_its_sources_byte_for_byte():
    import ast
    import base64

    spec = importlib.util.spec_from_file_location("x3_build_kernel", ROOT / "scripts/x3/build_kernel.py")
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    text = builder.render("construct", "0" * 40)
    tree = ast.parse(text)
    assigned = {node.targets[0].id: node.value for node in tree.body
                if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
    files, sha = ast.literal_eval(assigned["FILES"]), ast.literal_eval(assigned["SHA256"])
    assert set(files) == set(builder.STAGES["construct"]["sources"])
    for name, blob in files.items():
        data = base64.b64decode(blob)
        assert data == (ROOT / name).read_bytes() and hashlib.sha256(data).hexdigest() == sha[name]
