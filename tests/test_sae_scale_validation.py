"""Synthetic protocol/gate checks. No scientific data or SAE training."""
import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from iuha.config import load

PATH = Path(__file__).parents[1] / "scripts/exact/week4_sae_scale_validation/run.py"
SPEC = importlib.util.spec_from_file_location("supplementary_scale_validation", PATH)
run = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(run)


@pytest.fixture
def cfg():
    return copy.deepcopy(load()["exact"]["week4_sae_scale_validation"])


def fake_records(work, cfg, protocol_commit, stage="references", values=None, prediction_commit=None):
    values = values or [30, 31, 32, 33, 34]
    for seed, value in zip(cfg["seeds"], values):
        folder = work / stage / f"seed_{seed}"
        folder.mkdir(parents=True)
        (folder / "sae.pt").write_bytes(b"synthetic fixture, not real weights")
        run.write_new(folder / "fit.json", {
            "seed": seed, "scale": 1.0 if stage == "references" else cfg["scale"],
            "lambda": cfg["target_lambda"] / cfg["scale"] if stage == "references" else cfg["target_lambda"],
            "count": value, "protocol_commit": protocol_commit, "protocol_sha256": run.digest(cfg),
            "activation_sha256": cfg["activation_sha256"], "prediction_commit": prediction_commit,
            "weights_sha256": run.sha(folder / "sae.pt"),
            "ae_config": {**cfg["autoencoder"], "l1_lambda": cfg["target_lambda"] / cfg["scale"] if stage == "references" else cfg["target_lambda"]},
            "count_sha256": cfg["count_sha256"], "model": cfg["model"], "layer": cfg["layer"],
            "shape": cfg["activation_shape"],
            "matmul_allow_tf32": cfg["allow_tf32"], "cudnn_allow_tf32": cfg["allow_tf32"],
        })


def git_fixture(tmp_path, cfg):
    root = tmp_path / "repo"
    root.mkdir()
    command = lambda *args: run.git(*args, root=root)
    command("init", "-q")
    command("config", "user.email", "synthetic@example.invalid")
    command("config", "user.name", "Synthetic Fixture")
    for name in run.SOURCE_FILES:
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("synthetic source fixture\n")
    (root / "config.toml").write_text((PATH.parents[3] / "config.toml").read_text())
    auth = {"approved": True, "protocol_sha256": run.digest(cfg), "mentor_review_url": "synthetic review fixture",
            "owner_name": "synthetic owner", "owner_confirmation_utc": "synthetic timestamp",
            "hf_snapshot_revision": "synthetic revision", "reference_unseen": True,
            "target_unseen": True, "hf_matching_paths": []}
    run.write_new(root / run.AUTHORIZATION, auth)
    command("add", ".")
    command("commit", "-qm", "Synthetic protocol fixture, no scientific results")
    commit = command("rev-parse", "HEAD")
    command("update-ref", "refs/remotes/origin/main", commit)
    return root, commit, command


def test_actual_protocol_preserves_shared_settings_and_precision(cfg):
    assert run.protocol() == cfg
    assert cfg["target_lambda"] / cfg["scale"] == 0.03333333333333333
    assert cfg["target_lambda"] / cfg["scale"] != 0.0333333


def test_november_3_protocol_digest_is_unchanged(cfg):
    auth = json.loads((Path(run.HERE) / "user_execution_authorization.json").read_text(encoding="utf-8"))
    assert run.digest(cfg) == auth["protocol_sha256"] == "dfa8ab558aad31a5303e31fea435fcb3169610a2c6d6fd1c9ca076ef02432853"
    assert cfg["count_sha256"] == "b2c35bf97f66d2c20bdb4733b719c9d3a11d3b373ae1312c4c6868956a4ce02c"


def test_current_count_source_is_the_dated_revision(cfg):
    rev = json.loads(run.COUNT_REVISION.read_text(encoding="utf-8"))
    assert run.source_sha(run.ROOT / "src/iuha/measures/count.py") == rev["current_count_sha256"]
    assert rev["previous_count_sha256"] == cfg["count_sha256"] and rev["protocol_sha256"] == run.digest(cfg)
    assert rev["execution_authorization"] is None
    assert run.count_source_state(cfg) == "revised"


def _revision(tmp_path, cfg, **changes):
    rev = json.loads(run.COUNT_REVISION.read_text(encoding="utf-8"))
    rev.update(changes)
    path = tmp_path / "revision.json"
    path.write_text(json.dumps(rev), encoding="utf-8")
    return path


def test_pinned_source_needs_no_revision(tmp_path, cfg):
    source = tmp_path / "count.py"
    source.write_bytes(b"pinned source")
    pinned = {**cfg, "count_sha256": run.source_sha(source)}
    assert run.count_source_state(pinned, source, tmp_path / "missing.json") == "pinned"
    run.require_execution_authority(pinned, source, tmp_path / "missing.json")


@pytest.mark.parametrize("field", ["previous_count_sha256", "current_count_sha256", "protocol_sha256"])
def test_revision_must_match_exactly(tmp_path, cfg, field):
    source = run.ROOT / "src/iuha/measures/count.py"
    with pytest.raises(ValueError, match="differs from the reviewed source pin"):
        run.count_source_state(cfg, source, _revision(tmp_path, cfg, **{field: "0" * 64}))


def test_other_source_is_refused_with_or_without_the_revision(tmp_path, cfg):
    other = tmp_path / "count.py"
    other.write_bytes(b"some other count.py")
    for revision_file in (run.COUNT_REVISION, tmp_path / "missing.json"):
        with pytest.raises(ValueError, match="differs from the reviewed source pin"):
            run.count_source_state(cfg, other, revision_file)


def test_revision_authorizes_no_execution(cfg):
    with pytest.raises(ValueError, match="needs an execution authorization of its own"):
        run.require_execution_authority(cfg)


def test_forecast_reads_five_references_and_denominator_is_reference(tmp_path, cfg):
    fake_records(tmp_path, cfg, "protocol")
    forecast = run.forecast_from_references(cfg, tmp_path, "protocol")
    assert forecast["predicted_mean_count"] == 32
    assert forecast["target_records_read_by_predictor"] is False
    assert forecast["reference_lambda"] == 0.1 / 3
    assert [r["seed"] for r in forecast["references"]] == cfg["seeds"]


def test_forecast_rejects_missing_seed_or_modified_weight(tmp_path, cfg):
    fake_records(tmp_path, cfg, "protocol")
    (tmp_path / "references/seed_1001/sae.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Weight hash"):
        run.forecast_from_references(cfg, tmp_path, "protocol")
    (tmp_path / "references/seed_1001/fit.json").unlink()
    with pytest.raises(FileNotFoundError):
        run.forecast_from_references(cfg, tmp_path, "protocol")


def test_wrong_penalty_or_protocol_is_not_reused(tmp_path, cfg):
    fake_records(tmp_path, cfg, "protocol")
    p = tmp_path / "references/seed_1001/fit.json"
    d = json.loads(p.read_text())
    d["lambda"] = 0.0333333
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="full-precision"):
        run.forecast_from_references(cfg, tmp_path, "protocol")
    d["lambda"] = 0.1 / 3
    d["protocol_commit"] = "other"
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="another protocol"):
        run.forecast_from_references(cfg, tmp_path, "protocol")


def test_approval_requires_merged_unchanged_source_and_unseen_record(tmp_path, cfg):
    root, commit, command = git_fixture(tmp_path, cfg)
    assert run.check_approval(cfg, commit, root=root)[0] == commit
    with pytest.raises(ValueError, match="protocol commit"):
        run.check_approval(cfg, None, root=root)
    (root / run.SOURCE_FILES[0]).write_text("changed source")
    with pytest.raises(ValueError, match="Source changed"):
        run.check_approval(cfg, commit, root=root)
    command("checkout", "--", run.SOURCE_FILES[0])
    authpath = root / run.AUTHORIZATION
    auth = json.loads(authpath.read_text())
    auth["target_unseen"] = False
    authpath.write_text(json.dumps(auth))
    command("add", ".")
    command("commit", "-qm", "Synthetic seen-target fixture")
    newer = command("rev-parse", "HEAD")
    command("update-ref", "refs/remotes/origin/main", newer)
    with pytest.raises(ValueError, match="both reference and target"):
        run.check_approval(cfg, newer, root=root)


def test_target_gate_requires_committed_numerical_prediction(tmp_path, cfg):
    root, protocol, command = git_fixture(tmp_path, cfg)
    work = tmp_path / "work"
    fake_records(work, cfg, protocol)
    with pytest.raises(ValueError, match="forecast commit"):
        run.prediction_gate(cfg, work, protocol, None, root=root)
    with pytest.raises(subprocess.CalledProcessError):
        run.prediction_gate(cfg, work, protocol, protocol, root=root)
    run.write_new(root / run.FORECAST, run.forecast_from_references(cfg, work, protocol))
    command("add", ".")
    command("commit", "-qm", "Synthetic numeric forecast fixture")
    prediction = command("rev-parse", "HEAD")
    assert run.prediction_gate(cfg, work, protocol, prediction, root=root)[1]["predicted_mean_count"] == 32
    (work / "references/seed_1001/sae.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Weight hash"):
        run.prediction_gate(cfg, work, protocol, prediction, root=root)


def test_run_lock_prevents_duplicate_phase(tmp_path):
    with (run.run_lock(tmp_path, "references"), pytest.raises(FileExistsError),
          run.run_lock(tmp_path, "references")):
        raise AssertionError("cannot enter duplicate lock")
    assert not (tmp_path / ".references.lock").exists()


def test_fit_wiring_uses_shared_config_without_training(tmp_path, cfg, monkeypatch):
    # Stub the optimizer entry point. All tensors and outputs are synthetic.
    acts = torch.tensor([[[1.0], [2.0]], [[3.0], [4.0]]])
    path = tmp_path / "synthetic_activations.pt"
    torch.save({"activations": acts}, path)
    cfg["activation_sha256"], cfg["activation_shape"] = run.sha(path), list(acts.shape)
    calls = []

    def no_training(rows, dictionary_size, seed, ae_cfg, device):
        calls.append((rows.clone(), dictionary_size, seed, ae_cfg))
        sae = run.count.TiedSAE(2, dictionary_size)
        with torch.no_grad():
            sae.encoder.weight.fill_(0.1)
            sae.encoder.bias.zero_()
        return sae, {"synthetic_fixture": True, "optimizer_steps": 0}

    monkeypatch.setattr(run.count, "fit_autoencoder", no_training)
    run.fit_stage(cfg, tmp_path / "work", path, "cpu", "references", "protocol")
    assert len(calls) == 5
    assert all(call[3].l1_lambda == 0.1 / 3 for call in calls)
    assert all(call[3].max_epochs == 800 and call[3].patience == 50 for call in calls)
    assert all(call[1] == 8 for call in calls)
    forecast = run.forecast_from_references(cfg, tmp_path / "work", "protocol")
    assert abs(forecast["predicted_mean_count"] - 8) < 1e-6
    run.fit_stage(cfg, tmp_path / "work", path, "cpu", "references", "protocol")
    assert len(calls) == 5  # Valid existing fits are not fitted again.
    assert all(x["absolute_count_difference"] < 1e-6 for x in run.replay_counts(cfg, tmp_path / "work", path, "references", "protocol"))


def test_report_uses_mean_gate_not_every_seed_gate(tmp_path, cfg, monkeypatch):
    fake_records(tmp_path, cfg, "protocol", values=[100] * 5)
    fake_records(tmp_path, cfg, "protocol", stage="targets", values=[100, 100, 100, 100, 120], prediction_commit="prediction")
    forecast = run.forecast_from_references(cfg, tmp_path, "protocol")
    monkeypatch.setattr(run, "prediction_gate", lambda *args: ("prediction", forecast))
    result = run.report(cfg, tmp_path, "protocol", "prediction")
    assert result["passed"] and result["absolute_relative_error"] == 0.04
    assert result["paired_seed_residuals"][-1]["relative_residual"] == 0.2


def test_fitting_checks_token_before_any_optimizer_call(tmp_path, cfg, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(ValueError, match="before fitting"):
        run.fit_stage(cfg, tmp_path, tmp_path / "unused.pt", "cpu", "references", "protocol", upload=True)


def test_remote_existing_fit_is_not_duplicated(tmp_path, cfg, monkeypatch):
    acts = torch.ones(2, 2, 1)
    path = tmp_path / "activations.pt"
    torch.save({"activations": acts}, path)
    cfg["activation_sha256"], cfg["activation_shape"] = run.sha(path), list(acts.shape)
    monkeypatch.setenv("HF_TOKEN", "synthetic fixture, never used for networking")
    monkeypatch.setattr(run, "remote_files", lambda cfg: {f"{cfg['hf_prefix']}/references/seed_1001/sae.pt": object()})
    with pytest.raises(ValueError, match="instead of fitting a duplicate"):
        run.fit_stage(cfg, tmp_path / "work", path, "cpu", "references", "protocol", upload=True)
    assert not (tmp_path / "work/references/seed_1001").exists()


def test_upload_preserves_existing_artifact_and_uploads_manifest(tmp_path, cfg, monkeypatch):
    (tmp_path / "sae.pt").write_bytes(b"same synthetic weights")
    (tmp_path / "fit.json").write_text("{}")
    (tmp_path / "references_manifest.json").write_text("{}")
    uploads = []
    api = SimpleNamespace(upload_file=lambda **kwargs: uploads.append(kwargs["path_in_repo"]))
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=lambda **kwargs: api))
    monkeypatch.setenv("HF_TOKEN", "synthetic fixture")
    target = f"{cfg['hf_prefix']}/references/seed_1001/sae.pt"
    monkeypatch.setattr(run, "remote_files", lambda cfg: {target: SimpleNamespace(lfs={"sha256": run.sha(tmp_path / "sae.pt")})})
    run.upload_files(cfg, tmp_path, "references", 1001)
    assert uploads == [f"{cfg['hf_prefix']}/references/seed_1001/fit.json"]
    expected = run.sha(tmp_path / "sae.pt")
    monkeypatch.setattr(run, "remote_files", lambda cfg: {target: SimpleNamespace(lfs={"sha256": expected})})
    (tmp_path / "sae.pt").write_bytes(b"different synthetic weights")
    with pytest.raises(ValueError, match="overwrite a different"):
        run.upload_files(cfg, tmp_path, "references", 1001)
    monkeypatch.setattr(run, "remote_files", lambda cfg: {})
    run.upload_files(cfg, tmp_path, "references", None)
    assert uploads[-1] == f"{cfg['hf_prefix']}/references_manifest.json"


def test_user_branch_authority_is_explicit_and_not_mentor_approval(tmp_path, cfg):
    root, _, command = git_fixture(tmp_path, cfg)
    auth = {"user_authorized": True, "protocol_sha256": run.digest(cfg),
            "instruction_excerpt_as_reported_by_parent": "synthetic user instruction fixture",
            "mentor_approval_received": False, "owner_confirmation_received": False,
            "team_review_status": "pending"}
    run.write_new(root / run.USER_AUTHORIZATION, auth)
    run.write_new(root / f"{run.TASK}/hf_execution_audit.json", {
        "revision": "synthetic snapshot", "matching_c3_or_reference_or_followup_paths": []})
    command("add", ".")
    command("commit", "-qm", "Synthetic user branch authority fixture")
    branch_commit = command("rev-parse", "HEAD")
    assert run.check_approval(cfg, branch_commit, root=root, execution_mode="user-authorized-branch")[0] == branch_commit
    with pytest.raises(subprocess.CalledProcessError):
        run.check_approval(cfg, branch_commit, root=root)
    auth["mentor_approval_received"] = True
    (root / run.USER_AUTHORIZATION).write_text(json.dumps(auth))
    command("add", ".")
    command("commit", "-qm", "Synthetic false mentor claim fixture")
    with pytest.raises(ValueError, match="fabricate mentor approval"):
        run.check_approval(cfg, command("rev-parse", "HEAD"), root=root, execution_mode="user-authorized-branch")
