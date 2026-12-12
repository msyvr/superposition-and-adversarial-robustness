"""Offline tests for scripts/x3/week7_b2/construct.py (week 7 B2): no Hub, tiny tensors."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from iuha import x3_hub
from iuha.measures import count

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("x3_construct", ROOT / "scripts/x3/week7_b2/construct.py")
construct = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(construct)

CFG = {"scale": 2.0, "drop_fraction": 0.25, "drop_seed": 2026120501, "frame_iterations": 1000,
       "frame_tolerance": 1e-10, "frame_tightness": 1e-8, "layer": "layer4.1", "model": "test", "sae_seed": 1005}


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
        assert rec["sets"][name]["sha256"] == x3_hub.sha256(path)
        saved = torch.load(path, weights_only=True)
        assert saved["activations"].shape == acts.shape and saved["set"] == name
    sets = rec["sets"]
    assert sets["xhat"]["squared_gap_to_xhat"] == 0.0 and sets["xhat"]["norm_over_xhat"] == 1.0
    assert sets["double"]["norm_over_xhat"] == pytest.approx(2.0, rel=1e-12)
    assert sets["drop"]["norm_over_xhat"] < 1.0
    assert rec["source_mean_norm"] == pytest.approx(count.mean_activation_norm(acts))
    assert rec["dictionaries_sha256"] == x3_hub.sha256(tmp_path / "sets" / "dictionaries.pt")


def test_build_is_reproducible(tmp_path):
    acts, state = _inputs()
    first = construct.build(CFG, acts, state, tmp_path / "a")
    second = construct.build(CFG, acts, state, tmp_path / "b")
    assert first == second


def test_the_dropped_columns_are_exactly_what_the_drop_set_lacks(tmp_path):
    from iuha import x3
    acts, state = _inputs()
    construct.build(CFG, acts, state, tmp_path)
    d = torch.load(tmp_path / "sets" / "dictionaries.pt", weights_only=True)
    live, dropped = d["firing_columns"], d["dropped_positions"]
    w, b = state["encoder.weight"], state["encoder.bias"]
    drop = torch.load(tmp_path / "sets" / "drop.pt", weights_only=True)["activations"]
    xhat = torch.load(tmp_path / "sets" / "xhat.pt", weights_only=True)["activations"]
    missing = x3.synthesize(acts, w, b, live[dropped], d["xhat"][:, dropped])
    assert torch.allclose(drop + missing, xhat, atol=1e-5)
    assert 5 not in live.tolist()                                      # the dead atom is not a column


def _item(sha):
    return SimpleNamespace(lfs={"sha256": sha}, blob_id=None)


def test_already_built_needs_every_set_and_the_dictionaries_to_match(tmp_path):
    acts, state = _inputs()
    rec = construct.build(CFG, acts, state, tmp_path)
    remote = {f"{n}.pt": _item(rec["sets"][n]["sha256"]) for n in construct.SETS}
    remote["dictionaries.pt"] = _item(rec["dictionaries_sha256"])
    assert construct.already_built(rec, remote)
    assert not construct.already_built(rec, {**remote, "drop.pt": _item("0" * 64)})
    assert not construct.already_built(rec, {k: v for k, v in remote.items() if k != "tight_frame.pt"})


def test_the_tight_frame_keeps_the_dictionarys_column_norms(tmp_path):
    acts, state = _inputs()
    rec = construct.build(CFG, acts, state, tmp_path)
    d = torch.load(tmp_path / "sets" / "dictionaries.pt", weights_only=True)
    assert torch.allclose(d["tight_frame"].norm(dim=0), d["xhat"].norm(dim=0), rtol=1e-12)
    frame = rec["tight_frame"]
    assert frame["frame_potential_over_tight_bound"] == pytest.approx(1.0, abs=1e-6)
    assert frame["mean_squared_cosine"]["frame"] < frame["mean_squared_cosine"]["source"]


# --- resuming: a published construction is reused only if it was built from the current recipe -------------------

HUB_CFG = {**CFG, "hf_repo": "org/repo", "hf_prefix": "x3/p", "source_hf_revision": "a" * 40,
           "activation_sha256": "b" * 64, "sae_sha256": "c" * 64, "measure": {"inputs": ["source"]}}


class _Hub:
    """get_paths_info over the hashes a published construction would have."""

    def __init__(self, hashes: dict):
        self.hashes = hashes                       # path -> sha256

    def get_paths_info(self, repo_id, paths, expand=False, repo_type="model", revision=None):
        return [SimpleNamespace(path=p, lfs={"sha256": self.hashes[p]}, blob_id=None) for p in paths if p in self.hashes]


def _published(tmp_path, monkeypatch, cfg=HUB_CFG):
    """A construction built from `cfg` and published under its prefix, behind a fake Hub; returns (hub, record)."""
    acts, state = _inputs()
    monkeypatch.setenv("IUHA_REPO_COMMIT", "0" * 40)
    record = construct.manifest(construct.build(cfg, acts, state, tmp_path / "built"), cfg)   # as main() writes it
    manifest = tmp_path / "construction.json"
    manifest.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    hashes = {f"{cfg['hf_prefix']}/{n}.pt": record["sets"][n]["sha256"] for n in construct.SETS}
    hashes[f"{cfg['hf_prefix']}/dictionaries.pt"] = record["dictionaries_sha256"]
    hashes[f"{cfg['hf_prefix']}/construction.json"] = x3_hub.sha256(manifest)
    monkeypatch.setitem(sys.modules, "huggingface_hub",
                        SimpleNamespace(hf_hub_download=lambda *args, **kwargs: str(manifest)))
    return _Hub(hashes), json.loads(manifest.read_text(encoding="utf-8"))


def test_recipe_is_the_construction_settings_the_source_pins_and_the_code():
    from iuha import x3
    got = construct.recipe(HUB_CFG)
    assert got["config"] == {k: v for k, v in HUB_CFG.items() if k != "measure"}
    assert got["x3_version"] == x3.VERSION and got["count_version"] == count.VERSION
    assert got["sources"] == {name: x3_hub.sha256(ROOT / name) for name in construct.SOURCES}
    assert set(construct.SOURCES) == {"src/iuha/x3.py", "src/iuha/measures/count.py",
                                      "scripts/x3/week7_b2/construct.py"}
    assert construct.recipe_differences({**got}, HUB_CFG) == []


def test_manifest_is_the_build_with_its_recipe_and_where_it_ran(monkeypatch):
    monkeypatch.setenv("IUHA_REPO_COMMIT", "f" * 40)
    got = construct.manifest({"atoms": 3}, HUB_CFG)
    assert got["atoms"] == 3 and got["commit"] == "f" * 40 and got["torch"] == torch.__version__
    assert {k: got[k] for k in construct.recipe(HUB_CFG)} == construct.recipe(HUB_CFG)


def test_recipe_differences_names_what_changed():
    record = construct.recipe(HUB_CFG)
    assert construct.recipe_differences(record, {**HUB_CFG, "scale": 3.0}) == ["config.scale"]
    assert construct.recipe_differences(record, {**HUB_CFG, "scale": 3.0, "source_hf_revision": "d" * 40}) == [
        "config.scale", "config.source_hf_revision"]
    assert construct.recipe_differences(record, {**HUB_CFG, "new_setting": 1}) == ["config.new_setting"]
    assert construct.recipe_differences({**record, "x3_version": "x3.py older"}, HUB_CFG) == ["x3_version"]
    assert construct.recipe_differences({**record, "count_version": "count.py older"}, HUB_CFG) == ["count_version"]
    assert construct.recipe_differences({}, HUB_CFG) == ["config", "sources", "x3_version", "count_version"]
    edited = {**record["sources"], "src/iuha/x3.py": "0" * 64}
    assert construct.recipe_differences({**record, "sources": edited}, HUB_CFG) == ["sources.src/iuha/x3.py"]
    assert construct.recipe_differences(record, {**HUB_CFG, "measure": {"inputs": ["xhat"]}}) == []


def test_a_rerun_of_the_same_recipe_reuses_the_published_construction(tmp_path, monkeypatch):
    hub, record = _published(tmp_path, monkeypatch)
    assert construct.published_record(hub, HUB_CFG, tmp_path / "work", "token") == record
    measure_only = {**HUB_CFG, "measure": {"inputs": ["xhat", "double"]}}
    assert construct.published_record(hub, measure_only, tmp_path / "work", "token") == record


def test_nothing_published_means_build(tmp_path):
    assert construct.published_record(_Hub({}), HUB_CFG, tmp_path / "work", "token") is None


@pytest.mark.parametrize("change, named", [
    ({"scale": 3.0}, "config.scale"),                                  # stale settings
    ({"source_hf_revision": "d" * 40}, "config.source_hf_revision"),   # stale source
    ({"sae_sha256": "e" * 64}, "config.sae_sha256"),
    ({"frame_tightness": 1e-6}, "config.frame_tightness"),
])
def test_a_published_construction_from_other_settings_is_refused(tmp_path, monkeypatch, change, named):
    hub, _ = _published(tmp_path, monkeypatch)                         # self-consistent, built from HUB_CFG
    with pytest.raises(SystemExit, match=named):
        construct.published_record(hub, {**HUB_CFG, **change}, tmp_path / "work", "token")


def test_a_published_construction_from_another_code_version_is_refused(tmp_path, monkeypatch):
    from iuha import x3
    hub, _ = _published(tmp_path, monkeypatch)
    monkeypatch.setattr(x3, "VERSION", "x3.py a later version")
    with pytest.raises(SystemExit, match="x3_version"):
        construct.published_record(hub, HUB_CFG, tmp_path / "work", "token")


def test_a_published_construction_from_another_count_version_is_refused(tmp_path, monkeypatch):
    hub, _ = _published(tmp_path, monkeypatch)
    monkeypatch.setattr(count, "VERSION", "count.py a later version")
    with pytest.raises(SystemExit, match="count_version"):
        construct.published_record(hub, HUB_CFG, tmp_path / "work", "token")


def test_a_published_construction_from_edited_code_is_refused(tmp_path, monkeypatch):
    """The same settings and version strings, but construct.py itself has changed since the bundle was built."""
    root = tmp_path / "repo"
    for name in construct.SOURCES:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes((ROOT / name).read_bytes())
    monkeypatch.setattr(construct, "ROOT", root)
    hub, record = _published(tmp_path, monkeypatch)
    assert construct.published_record(hub, HUB_CFG, tmp_path / "work", "token") == record
    with (root / "scripts/x3/week7_b2/construct.py").open("ab") as f:
        f.write(b"\n# an edit\n")
    with pytest.raises(SystemExit, match="sources.scripts/x3/week7_b2/construct.py"):
        construct.published_record(hub, HUB_CFG, tmp_path / "work", "token")


def test_a_published_construction_that_records_no_recipe_is_refused(tmp_path, monkeypatch):
    hub, record = _published(tmp_path, monkeypatch)
    bare = {k: v for k, v in record.items() if k not in construct.recipe(HUB_CFG)}
    manifest = tmp_path / "construction.json"
    manifest.write_text(json.dumps(bare, indent=1) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="config, sources, x3_version, count_version"):
        construct.published_record(hub, HUB_CFG, tmp_path / "work", "token")


def test_a_published_construction_whose_sets_do_not_match_it_is_refused(tmp_path, monkeypatch):
    hub, _ = _published(tmp_path, monkeypatch)
    hub.hashes["x3/p/drop.pt"] = "0" * 64
    with pytest.raises(SystemExit, match="do not match"):
        construct.published_record(hub, HUB_CFG, tmp_path / "work", "token")


def test_construction_config_leaves_out_the_measurement_settings():
    assert construct.construction_config({"scale": 2.0, "measure": {"inputs": []}}) == {"scale": 2.0}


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
