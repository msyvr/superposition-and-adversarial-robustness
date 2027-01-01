"""Exercise control launch, interrupted kit epochs and readout without study inputs."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

K = Path(__file__).resolve().parents[1] / "scripts/set_b/week11_control"


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def control(monkeypatch):
    names = [
        "arm",
        "runtime",
        "readout",
        "kit_adapter",
        "execute",
        "stage",
        "measure",
        "report",
        "archive",
    ]
    for name in names:
        monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    mods = {name: module(name, K / (name + ".py")) for name in names}
    return NS(**mods)


def test_dirty_launch_fails(monkeypatch, control):
    ex = control.execute
    section = ex.MARKER.encode()
    plan = {
        "status": "REVIEWED_FOR_EXECUTION",
        "runtime": ex.EXPECTED,
        "training_runtime": ex.TRAINING,
        "registration": "r",
        "prereg_sha256": hashlib.sha256(section).hexdigest(),
        "source": "c",
        "baseline_sha256": control.stage.pins(),
    }
    monkeypatch.setattr(ex, "document", lambda *args: plan)
    monkeypatch.setattr(ex, "committed", lambda *args: section)
    responses = {"rev-parse": b"c", "show": section, "status": b""}
    monkeypatch.setattr(ex, "git", lambda cmd, *args: responses.get(cmd, b""))
    assert ex.authorize("p")[1] == ex.FIRST
    responses["status"] = b" M arm.py"
    with pytest.raises(ValueError, match="clean frozen"):
        ex.authorize("p")


def test_control_training_restart_and_archive(tmp_path, monkeypatch, control):
    ex = control.execute
    monkeypatch.setitem(
        sys.modules, "fcntl", NS(flock=lambda *a: None, LOCK_EX=1, LOCK_NB=2)
    )
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    inputs = torch.arange(32).reshape(8, 4).float() / 32
    labels = torch.arange(8) % 2
    batches = [(inputs, labels)]
    attack = NS(pgd_steps=10, pgd_random_start=True, attack_type="pgd")
    cfg = {
        "device": "cpu",
        "training": {"batch_size": 128, "n_epochs": 200, "weight_decay": 0.0005},
    }
    main = NS(
        create_attack_config=lambda c: attack,
        create_model_config=lambda c: NS(_asdict=dict),
        create_training_config=lambda c: NS(**c["training"], use_early_stopping=False),
        create_dataloaders_from_config=lambda c: (batches, batches),
    )
    train = NS(
        get_progressive_epsilon=lambda *a: 0.0,
        train_epoch=None,
        evaluate_model=lambda *a: {"accuracy": 80.0, "loss": 0.1},
        evaluate_model_performance=lambda *a: {"0.03": 70.0},
        save_model=lambda m, c, p: torch.save(m.state_dict(), p),
    )
    for name, obj in {
        "main": main,
        "models": NS(create_model=None),
        "training": train,
        "attacks": NS(generate_adversarial_examples=None),
    }.items():
        monkeypatch.setitem(sys.modules, name, obj)
    monkeypatch.setitem(sys.modules, "control_kit", None)
    kit = module("control_kit", K.parent / "week2_c5/ckpt_train.py")

    def build(model_cfg, training_cfg, device):
        model = torch.nn.Sequential(torch.nn.Linear(4, 2), torch.nn.BatchNorm1d(2))
        opt = torch.optim.SGD(
            model.parameters(),
            lr=0.01,
            momentum=0.9,
            weight_decay=training_cfg.weight_decay,
        )
        return model, opt, None, torch.nn.CrossEntropyLoss()

    kit._build = build
    monkeypatch.setattr(ex, "setup", lambda *a, **kw: (kit, cfg, ex.TRAINING, batches))
    monkeypatch.setattr(ex, "wave", lambda *a: ({"source": "code"}, ex.FIRST, None))
    run = control.arm.Run("gaussian", 0.25, 42)

    def launch(root):
        ex.train(run, tmp_path / root, None, "plan", None)

    work = tmp_path / "work" / run.prefix()
    original = kit.train_with_checkpoints

    # Simulate a scheduler interruption before the first checkpoint.
    def interrupt(*args, **kwargs):
        def kill(*a):
            raise InterruptedError

        original(*args, **{**kwargs, "monitor": kill})

    kit.train_with_checkpoints = interrupt
    with pytest.raises(InterruptedError):
        launch("work")
    assert not list(work.glob("ckpt_epoch*.pt"))
    assert json.loads((work / "arm_info.json").read_bytes())["kit_sha256"] == ex.digest(
        Path(kit.__file__)
    )

    def cut(*args, **kwargs):
        original(*args, **kwargs, stop_after=10)
        raise InterruptedError

    kit.train_with_checkpoints = cut
    with pytest.raises(InterruptedError):
        launch("work")
    path = work / "ckpt_epoch010.pt"
    state = torch.load(path, weights_only=False)
    state["arm"]["version"] = 1
    torch.save(state, path)
    kit.train_with_checkpoints = original
    with pytest.raises(ValueError, match="arm identity"):
        launch("work")
    state["arm"] = run.identity()
    torch.save(state, path)
    save = kit.save_model

    def after_save(*args):
        save(*args)
        raise InterruptedError

    kit.save_model = after_save
    with pytest.raises(InterruptedError):
        launch("work")
    assert (work / "model.pt").exists() and not (work / "complete.json").exists()
    with pytest.raises(FileNotFoundError):
        control.archive.archive(work, tmp_path / "backup")
    kit.save_model = save
    launch("work")
    launch("continuous")
    other = tmp_path / "continuous" / run.prefix()

    def params(d):
        return torch.load(d / "model.pt", weights_only=True)

    torch.testing.assert_close(params(work), params(other), rtol=0, atol=0)

    def history(d):
        h = json.loads((d / "history.json").read_bytes())
        h.pop("epoch_seconds")
        return h

    assert history(work) == history(other)
    with pytest.raises(ValueError, match="immutable"):
        launch("work")
    dest = control.archive.archive(work, tmp_path / "backup")
    assert dest == control.archive.archive(work, tmp_path / "backup")
    (dest / "model.pt").write_bytes(b"damaged copy")
    with pytest.raises(ValueError, match="digest"):
        control.archive.archive(work, tmp_path / "backup")


def test_measurement_references_and_conditional_wave(control, monkeypatch, tmp_path):
    from iuha.measures import count, topk

    m, ex = control.measure, control.execute
    plan_id, sel_id, extra_id = "a" * 40, "b" * 40, "c" * 40
    folder = tmp_path / "reports" / plan_id
    data = NS(data=torch.ones(6, 4), targets=torch.arange(6) % 2)
    selections = {}

    def authorize(p, s):
        assert p == plan_id
        return {}, set(), selections.get(s)

    monkeypatch.setattr(ex, "authorize", authorize)
    monkeypatch.setattr(
        m, "setup", lambda _: (None, None, ex.EXPECTED, None, [], data, torch.arange(6))
    )
    monkeypatch.setattr(m, "bound_path", lambda work, run, *unused: run)
    monkeypatch.setattr(
        m, "digest", lambda run: hashlib.sha256(str(run).encode()).hexdigest()
    )

    def load_model(run, device):
        info = run.identity()
        net = torch.nn.Linear(4, 2)
        net.record = info
        return net, None

    monkeypatch.setitem(sys.modules, "training", NS(load_model=load_model))
    monkeypatch.setitem(
        sys.modules, "c1_measure", NS(SetB=NS(accuracy=lambda *a: 85.0))
    )
    monkeypatch.setitem(sys.modules, "noise_robustness", NS())
    monkeypatch.setattr(count, "load_for_measurement", lambda net: net.eval())
    monkeypatch.setattr(count, "extract_activations", lambda net, *a: net.record)
    monkeypatch.setattr(count, "mean_activation_norm", lambda x: 20.0)

    def screen(net, *unused):
        info = net.record
        clean = {0.06: 90.0, 0.12: 85.0, 0.25: 82.0, 0.5: 78.0, 1.0: 69.0}.get(
            info["level"], 85.0
        )
        stored = {"clean_pct": clean, "mean_norm": 10.0, "statistic": 1.0}
        return {"stored": stored, "recomputed": stored.copy()}

    monkeypatch.setattr(m, "paired_screen", screen)
    noise_calls = []

    def noise(net, *unused):
        noise_calls.append(net.record["kind"])
        return {"sigma_0.2": 72.0}

    monkeypatch.setattr(m, "noise_accuracy", noise)

    def score(x):
        return (2 if x["kind"] == "bounded" else 1) + (x["seed"] - 42) * 0.01

    def fit(x, seed, cond, norm):
        assert (norm is None) == (cond == "raw")
        return {"count": score(x) * (norm or 1.0), "fit": {"seed": seed}}

    def top(x, seeds, ks, cond, norm):
        assert (norm is None) == (cond == "standardize")
        err = score(x) * (norm or 1.0) / 100
        return {
            "fits": [
                {
                    "k": 16,
                    "seed": s,
                    "fit": {"epoch_dead_latents": [0] * 50},
                    "error": err,
                }
                for s in seeds
            ],
            "error": {"16": err},
        }

    monkeypatch.setattr(count, "measure_count", fit)
    monkeypatch.setattr(topk, "model_topk", top)
    m.run_batch(tmp_path, None, plan_id, None)
    assert not list(folder.rglob("measure.json"))
    sel = json.loads((folder / "pilot" / "selection_candidate.json").read_bytes())
    selections[sel_id] = sel
    with pytest.raises(FileNotFoundError):
        m.run_batch(tmp_path, None, plan_id, sel_id)
    m.run_batch(tmp_path, None, plan_id, sel_id, size_first=True)
    early = ex.followup_record(tmp_path, plan_id, sel_id, sel)
    assert len(early["size_first_sha256"]) == 6
    assert early["train_double_clean"]
    assert {p.parent for p in (folder / sel_id).rglob("measure.json")} == {
        folder / sel_id / path for path in early["size_first_sha256"]
    }
    m.run_batch(tmp_path, None, plan_id, sel_id)
    before = {p: p.read_bytes() for p in (folder / sel_id).rglob("*.json")}
    assert set(noise_calls) == {"ncsa", "t4", "gaussian", "bounded", "weight_decay"}
    assert len(before) > 20
    run = control.arm.Run("bounded", 0.03, 42)
    for ref, norm in (("ncsa", 10.0), ("t4", 20.0)):
        row = json.loads(
            (folder / sel_id / run.result(ref) / "measure.json").read_bytes()
        )["values"]
        assert row["counts"]["rescale"]["mean"] == 2 * norm
        assert row["topk"]["rescale"]["error"]["16"] == 2 * norm / 100
    record = ex.followup_record(tmp_path, plan_id, sel_id, sel)
    assert record == early
    assert record["train_double_clean"] is True
    monkeypatch.setattr(ex, "git", lambda *a: b"")
    monkeypatch.setattr(ex, "document", lambda *a: record)
    m.run_batch(tmp_path, None, plan_id, sel_id, extra_id)
    assert noise_calls.count("double_clean") == 3
    assert all(p.read_bytes() == b for p, b in before.items())
    extended = control.report.replay(folder / sel_id, sel, extended=True)
    assert (
        extended["ncsa"]["rescale"]["bounded_vs_double_clean"]["difference"]["low"] > 0
    )
    assert ex.followup_record(tmp_path, plan_id, sel_id, sel) == record
    assert (
        extended["ncsa"]["rescale"]["size_first_sha256"] == early["size_first_sha256"]
    )
    assert extended["t4"]["rescale"]["role"] == "sensitivity"
    assert any(
        a["kind"] == "double_clean" for a in extended["screens"]["stored_norm_ratios"]
    )
    first = folder / sel_id / next(iter(early["size_first_sha256"])) / "measure.json"
    first.write_bytes(first.read_bytes() + b" ")
    with pytest.raises(ValueError, match="stale"):
        ex.wave(tmp_path, plan_id, sel_id, extra_id)
