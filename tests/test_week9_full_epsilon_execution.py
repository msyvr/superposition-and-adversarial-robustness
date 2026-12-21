"""Offline contract tests only: no Hub, GPU, checkpoint, image or fit."""
import copy
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT/"scripts/set_a/week9_full_epsilon_execution/measure.py"
spec = importlib.util.spec_from_file_location("full_epsilon_execution_contract", PATH)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def manifest():
    return {"status": "REVIEWED_FOR_EXECUTION", "registration_commit": "1"*40,
            "execution_source_commit": "2"*40, "registration_marker": "### Full-epsilon test registration",
            "results_repo": M.REPO, "seeds": [1001, 1002], "stage": "layer4", "images": 10000,
            "topk_rows": None, "runtime": {"gpu": "Declared GPU", "torch": "Declared Torch",
                                          "torchvision": "Declared torchvision", "python": "Declared Python"},
            "count_config": {"l1_lambda": .1}, "topk_config": {"max_epochs": 50},
            "accuracy_policy": M.ACCURACY_POLICY.copy()}


def identities():
    ckpts = M.loader()
    item = M.plan("resnet18", "l2", ["0.01"], ckpts)[0]
    zero = M.asdict(ckpts.resolve("resnet18", "l2", "0", allow_extension=True))
    recipe = M.recipe(manifest(), "resnet18", "l2")
    record = {"execution_recipe": recipe, "checkpoint_pin": zero, "runtime": recipe["runtime"],
              "allow_tf32": False, "stage": "layer4", "images": 10000, "clean": {"mean_norm": 35.},
              "top1_accuracy": 69.79, "accuracy_check": M.accuracy_check(zero, 69.79)}
    return item, zero, recipe, record


class FakeHub:
    def __init__(self, records):
        self.records = records
        self.files = set(records)

    def read_json(self, path):
        return self.records[path]


def test_all_26_decimal_checkpoints_and_fresh_paths():
    rows = [item for family in M.GRIDS for item in M.plan(*family)]
    assert len(rows) == len({r["directory"] for r in rows}) == 26
    assert all(r["directory"].startswith("set_a_full_eps/") for r in rows)
    assert all("set_a_c6/" not in r["reference_path"] for r in rows)
    linf = M.plan("resnet18", "linf", ["0.5"])[0]
    assert linf["epsilon_pixel_fraction"] == "1/510"
    assert M.plan("resnet50", "l2", ["0.01"])[0]["epsilon_pixel_fraction"] == "1/100"


@pytest.mark.parametrize("requested", [[.5], ["1/255"], ["-1"], ["0.02"], []])
def test_bad_selection_rejected(requested):
    with pytest.raises(ValueError):
        M.plan("resnet18", "linf", requested)


def test_equivalent_decimal_labels_resolve_exact_manifest_filename():
    item = M.plan("resnet18", "linf", ["1"])[0]
    assert item["checkpoint"]["file"] == "resnet18_linf_eps1.0.ckpt"
    assert item["directory"].endswith("eps_1.0/layer4")


def test_unsupported_family_and_legacy_namespace_rejected():
    with pytest.raises(ValueError):
        M.plan("resnet50", "linf")
    real = M.loader()
    class OldNamespace:
        resolve = staticmethod(real.resolve)
        result_dir = staticmethod(lambda entry: "set_a_c6/resnet18/eps_0/layer4")
    with pytest.raises(ValueError, match="namespace"):
        M.plan("resnet18", "l2", ["0"], OldNamespace())


def test_missing_fresh_zero_does_not_fall_back_to_old_namespace():
    item, zero, recipe, record = identities()
    hub = FakeHub({"set_a_c6/resnet18/eps_0/layer4/stats.json": record})
    with pytest.raises(ValueError, match="Fresh same-series"):
        M.reference_for_selection([item], hub, recipe, zero)


def test_valid_fresh_zero_and_zero_first_selection():
    item, zero, recipe, record = identities()
    ref = M.reference_for_selection([item], FakeHub({item["reference_path"]: record}), recipe, zero)
    assert ref["mean_norm"] == 35. and ref["record_sha256"] == M.digest(record)
    assert M.reference_for_selection(M.plan("resnet18", "l2", ["0", "0.1"]),
                                     FakeHub({}), recipe, zero) is None


@pytest.mark.parametrize("value", [True, 0, -1, float("nan"), float("inf")])
def test_bad_zero_norm_rejected(value):
    item, zero, recipe, record = identities()
    record["clean"]["mean_norm"] = value
    with pytest.raises(ValueError, match="Invalid fresh-zero"):
        M.reference_for_selection([item], FakeHub({item["reference_path"]: record}), recipe, zero)


@pytest.mark.parametrize("field,value", [("source_commit", "3"*40), ("registration_commit", "4"*40),
                                        ("runtime", {"gpu": "other"}), ("manifest_sha256", "5"*64)])
def test_stale_zero_recipe_rejected(field, value):
    item, zero, recipe, record = identities()
    record = copy.deepcopy(record)
    record["execution_recipe"][field] = value
    with pytest.raises(ValueError, match="stale recipe"):
        M.reference_for_selection([item], FakeHub({item["reference_path"]: record}), recipe, zero)


def test_wrong_checkpoint_or_recorded_runtime_rejected():
    _, zero, recipe, record = identities()
    with pytest.raises(ValueError, match="stale recipe"):
        M.validate_record(record, recipe, {**zero, "sha256": "0"*64})
    record["runtime"] = {"gpu": "other"}
    with pytest.raises(ValueError, match="runtime"):
        M.validate_record(record, recipe, zero)


def test_reference_identity_and_condition_binding():
    _, zero, recipe, record = identities()
    record["condition"] = "raw"
    with pytest.raises(ValueError, match="condition"):
        M.validate_record(record, recipe, zero, path="set_a_full_eps/l2/resnet18/eps_0/layer4/count_rescale.json")
    with pytest.raises(ValueError, match="fresh-zero reference"):
        M.validate_record(record, recipe, zero, reference={"path": "another"})


def test_changed_count_and_topk_settings_rejected():
    _, zero, recipe, record = identities()
    record.update(count=50., seeds=[1001, 1002], fits=[{"ae_config": {"l1_lambda": .4}}]*2)
    with pytest.raises(ValueError, match="Count settings"):
        M.validate_record(record, recipe, zero)
    record.pop("count")
    record.update(error={}, rows=160000, config=recipe["topk_config"])
    with pytest.raises(ValueError, match="TopK rows"):
        M.validate_record(record, recipe, zero)


@pytest.mark.parametrize("filename", ["count_raw.json", "topk_standardize.json"])
def test_metadata_alone_cannot_count_as_a_completed_fit(filename):
    _, zero, recipe, record = identities()
    record["condition"] = "raw" if filename.startswith("count") else "standardize"
    with pytest.raises(ValueError, match="required measurement payload"):
        M.validate_record(record, recipe, zero, path=filename)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 0, True])
def test_nonfinite_or_invalid_count_cannot_be_resumed(value):
    _, zero, recipe, record = identities()
    record.update(count=value)
    with pytest.raises(ValueError, match="Invalid saved count"):
        M.validate_record(record, recipe, zero)


@pytest.mark.parametrize("bad_losses", [[1.]*49, [float("nan")]*50, [0.]*50])
def test_topk_budget_requires_a_valid_saved_loss_history(bad_losses):
    _, zero, recipe, record = identities()
    record.update(error={"8": .1, "16": .1, "32": .1}, rows=490000,
                  config=recipe["topk_config"],
                  fits=[{"k": k, "seed": seed, "fit": {"epochs_run": 50, "stopped_early": False,
                                                         "epoch_losses": bad_losses}}
                        for k in (8, 16, 32) for seed in recipe["seeds"]])
    with pytest.raises(ValueError, match="Invalid TopK loss history"):
        M.validate_record(record, recipe, zero)


def test_partial_results_with_wrong_reference_rejected_before_image_work():
    item, zero, recipe, record = identities()
    path = item["files"][1]
    stale = {**record, "checkpoint_pin": item["checkpoint"], "condition": "raw",
             "fresh_reference": {"path": "old-reference"}}
    with pytest.raises(ValueError, match="fresh-zero reference"):
        M.preflight_existing([item], FakeHub({item["reference_path"]: record, path: stale}), recipe, zero)


def test_orphaned_zero_fit_rejected_before_image_work():
    _, zero, recipe, record = identities()
    items = M.plan("resnet18", "l2", ["0"])
    with pytest.raises(ValueError, match="orphaned"):
        M.preflight_existing(items, FakeHub({items[0]["files"][1]: record}), recipe, zero)


def test_unreviewed_manifest_stops_before_execution_imports(tmp_path):
    with pytest.raises(ValueError, match="unreviewed proposal"):
        M.execute({"status": "PROPOSAL"}, [], tmp_path)


def test_frozen_registration_source_and_clean_checkout_contract(tmp_path, monkeypatch):
    value = manifest()
    for name in M.PINNED_SOURCE:
        path = tmp_path/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"source\n")
    value["source_pins"] = {name: hashlib.sha256(b"source\n").hexdigest() for name in M.PINNED_SOURCE}
    def git(args, **kwargs):
        if "rev-parse" in args:
            return "2"*40+"\n"
        if "status" in args:
            return ""
        if args[-1].endswith(":docs/prereg.md"):
            return value["registration_marker"]
        return b"source\n"
    monkeypatch.setattr(subprocess, "check_output", git)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0))
    M.validate_manifest(value, tmp_path)
    (tmp_path/M.PINNED_SOURCE[0]).write_text("changed")
    with pytest.raises(ValueError, match="Source pin mismatch"):
        M.validate_manifest(value, tmp_path)


@pytest.mark.parametrize("wrong_registration_blob", [False, True])
def test_code_can_precede_registration_only_with_same_reviewed_blobs(tmp_path, monkeypatch, wrong_registration_blob):
    value = manifest()
    for name in M.PINNED_SOURCE:
        path = tmp_path/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"source\n")
    value["source_pins"] = {name: hashlib.sha256(b"source\n").hexdigest() for name in M.PINNED_SOURCE}
    def git(args, **kwargs):
        if "rev-parse" in args:
            return value["execution_source_commit"]
        if "status" in args:
            return ""
        if args[-1].endswith(":docs/prereg.md"):
            return value["registration_marker"]
        return b"changed\n" if wrong_registration_blob else b"source\n"
    def ancestor(args, **kwargs):
        return SimpleNamespace(returncode=0 if args[-2] == value["execution_source_commit"] else 1)
    monkeypatch.setattr(subprocess, "check_output", git)
    monkeypatch.setattr(subprocess, "run", ancestor)
    if wrong_registration_blob:
        with pytest.raises(ValueError, match="Registration does not contain"):
            M.validate_manifest(value, tmp_path)
    else:
        M.validate_manifest(value, tmp_path)


def test_dry_run_cli_has_no_token_or_execution_requirement(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", [str(PATH), "--arch", "resnet18", "--norm", "linf", "--epsilons", "0.5"])
    monkeypatch.delenv("HF_TOKEN", raising=False)
    M.main()
    output = capsys.readouterr().out
    assert "DRY_RUN_NOT_EXECUTION_AUTHORIZATION" in output and "1/510" in output


def test_write_once_uses_parent_commit_without_real_hub(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(CommitOperationAdd=lambda **kw: kw))
    calls = []
    class API:
        def model_info(self, repo):
            return SimpleNamespace(sha="old-head")

        def get_paths_info(self, repo, **kwargs):
            return []

        def create_commit(self, repo, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(oid="new-head")
    hub = M.Hub.__new__(M.Hub)
    hub.api, hub.work, hub.files = API(), tmp_path, set()
    path = "set_a_full_eps/l2/resnet18/eps_0/layer4/stats.json"
    hub.write_json({"example": "metadata"}, path)
    assert len(calls) == 1 and calls[0]["parent_commit"] == "old-head"
    assert path in hub.files and hub.revision == "new-head"


def test_concurrently_appeared_result_and_legacy_write_are_rejected(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(CommitOperationAdd=lambda **kw: kw))
    hub = M.Hub.__new__(M.Hub)
    hub.api = SimpleNamespace(model_info=lambda repo: SimpleNamespace(sha="head"),
                              get_paths_info=lambda *a, **k: ["already-present"])
    hub.work, hub.files = tmp_path, set()
    with pytest.raises(ValueError, match="legacy namespaces"):
        hub.write_json({}, "set_a_c6/resnet18/eps_0/layer4/stats.json")
    with pytest.raises(ValueError, match="concurrently"):
        hub.write_json({}, "set_a_full_eps/l2/resnet18/eps_0/layer4/stats.json")
    assert not list(tmp_path.iterdir())


def test_accuracy_policy_covers_25_exact_filenames_with_one_explicit_exception():
    rows = [x for family in M.GRIDS for x in M.plan(*family)]
    gated = []
    ungated = []
    for row in rows:
        pin = row["checkpoint"]
        published, _ = M.published_accuracy(pin)
        if published is None:
            ungated.append(pin["file"])
            check = M.accuracy_check(pin, 1.0)
            assert check["within"] is None and check["gap_points"] is None
        else:
            gated.append(pin["file"])
            check = M.accuracy_check(pin, float(published))
            assert check["within"] is True and check["gap_points"] == 0
    assert len(gated) == 25 and ungated == ["resnet18_linf_eps0.ckpt"]
    assert M.published_accuracy(M.plan("resnet18", "linf", ["0.5"])[0]["checkpoint"])[0] == M.Decimal("66.13")
    assert M.published_accuracy(M.plan("resnet50", "l2", ["0.01"])[0]["checkpoint"])[0] == M.Decimal("75.68")


@pytest.mark.parametrize("offset", [-1, 1])
def test_exact_one_point_boundary_passes_but_strictly_larger_gap_fails(offset):
    pin = M.plan("resnet18", "l2", ["0.01"])[0]["checkpoint"]
    published, _ = M.published_accuracy(pin)
    assert M.accuracy_check(pin, float(published + offset))["within"] is True
    with pytest.raises(ValueError, match="stop before features"):
        M.accuracy_check(pin, float(published + M.Decimal(str(offset)) * M.Decimal("1.000001")))


@pytest.mark.parametrize("measured", [True, None, "70", -1, 101, float("nan"), float("inf")])
def test_bad_accuracy_is_rejected_even_for_ungated_zero(measured):
    pin = M.plan("resnet18", "linf", ["0"])[0]["checkpoint"]
    with pytest.raises(ValueError, match="finite percentage"):
        M.accuracy_check(pin, measured)


def test_accuracy_source_and_checkpoint_integrity_fail_closed(tmp_path):
    pin = M.plan("resnet18", "l2", ["0"])[0]["checkpoint"]
    with pytest.raises(ValueError, match="pinned inventory"):
        M.accuracy_check({**pin, "sha256": "0"*64}, 69.79)
    source = json.loads(M.MODEL_CARD.read_text())
    path = tmp_path/"model_card.json"
    source["content_utf8"] = source["content_utf8"].replace("69.79", "69.80")
    source["sha256"] = hashlib.sha256(source["content_utf8"].encode()).hexdigest()
    path.write_text(json.dumps(source))
    with pytest.raises(ValueError, match="fixed revision/content pin"):
        M.accuracy_check(pin, 69.79, path)


def test_accuracy_gate_stops_before_feature_extraction_and_rechecks_saved_stats():
    pin = M.plan("resnet18", "l2", ["0"])[0]["checkpoint"]
    calls = []
    def extract(*args, **kwargs):
        calls.append("features")
        return "activations"
    def accuracy(*args):
        calls.append("accuracy")
        return 80.0
    with pytest.raises(ValueError, match="stop before features"):
        M.checked_activations(None, None, None, None, pin, accuracy, extract)
    assert calls == ["accuracy"]
    with pytest.raises(ValueError, match="stop before features"):
        M.checked_activations(None, None, None, None, pin, accuracy, extract, {"top1_accuracy": 80.0})
    assert calls == ["accuracy"]
    acts, value, check = M.checked_activations(None, None, None, None, pin, accuracy, extract, {"top1_accuracy": 69.79})
    assert acts == "activations" and value == 69.79 and check["within"] is True
    assert calls == ["accuracy", "features"]


def test_saved_accuracy_check_is_required_and_not_trusted_when_tampered():
    _, zero, recipe, record = identities()
    M.validate_record(record, recipe, zero, path="stats.json")
    record["accuracy_check"]["gap_points"] = .4
    with pytest.raises(ValueError, match="reviewed accuracy check"):
        M.validate_record(record, recipe, zero, path="stats.json")


def paired_fixture(kind):
    _, zero, recipe, r = identities()
    seeds = recipe["seeds"]
    reference = {"mean_norm": 35.0}
    r.update(condition="rescale", seeds=seeds, reference_norm=35., fresh_reference=reference)
    if kind == "count":
        r.update(count=45., fits=[
            {"ae_config": recipe["count_config"], "fit": {"seed": seed, "fit_rows": 10000},
             "count": v} for seed, v in zip(seeds, [40., 50.], strict=True)])
    else:
        r.update(error={str(k): .125 for k in (8, 16, 32)}, rows=490000, config=recipe["topk_config"],
                 fits=[{"k": k, "seed": seed, "error": v, "fit": {
                     "k": k, "seed": seed, "epochs_run": 50, "stopped_early": False,
                     "rows": 490000, "epoch_losses": [1.] * 50}}
                     for k in (8, 16, 32) for seed, v in zip(seeds, [.0625, .1875], strict=True)])
    t = {"condition": "rescale", "reference_norm": 35., "mean_activation_norm": 25., "scale": 1.4}
    if kind == "count":
        for f in r["fits"]:
            f["transform"] = t.copy()
    else:
        r["transform"] = t
    return r, recipe, zero, reference, kind + "_rescale.json"


@pytest.mark.parametrize("kind", ["count", "topk"])
def test_valid_paired_payload(kind):
    M.validate_record(*paired_fixture(kind))


@pytest.mark.parametrize("kind,change", [
    ("count", "wrong_seed"), ("count", "mean"), ("count", "norm"), ("count", "rows"),
    ("topk", "duplicate"), ("topk", "mean"), ("topk", "norm"), ("topk", "wrong_seed"),
    ("count", "scale"), ("topk", "scale"), ("topk", "invalid"), ("topk", "rows"), ("topk", "wrong_k")])
def test_malformed_pair(kind, change):
    r, *args = paired_fixture(kind)
    first = r["fits"][0]
    if change == "duplicate":
        r["fits"].append(first.copy())
    if change == "wrong_seed":
        first["fit"]["seed"] = 1002
    if change == "wrong_k":
        first["fit"]["k"] = 32
    if change == "mean":
        if kind == "count":
            r["count"] = 46.
        else:
            r["error"]["16"] = .2
    if change == "norm":
        r["reference_norm"] = 34.
    if change == "rows":
        first["fit"]["fit_rows" if kind == "count" else "rows"] = 3
    if change == "scale":
        (first if kind == "count" else r)["transform"]["scale"] = 1.3
    if change == "invalid":
        first["error"] = float("nan")
    with pytest.raises(ValueError):
        M.validate_record(r, *args)
