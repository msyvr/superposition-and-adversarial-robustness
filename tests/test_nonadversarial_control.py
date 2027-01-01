"""Synthetic CPU checks only. No training, downloads or scientific measurements."""

import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

KIT = Path(__file__).resolve().parents[1]
SCRIPTS = KIT / "scripts/set_b/week11_control"
# The older toy scripts also import a module called readout. Keep CLI
# imports isolated even if the two suites are collected in reverse order.
_names = (
    "arm",
    "execute",
    "readout",
    "report",
    "kit_adapter",
    "measure",
    "runtime",
    "stage",
)
_saved = {name: sys.modules.pop(name) for name in _names if name in sys.modules}
_path = sys.path.copy()
try:
    sys.path.insert(0, str(SCRIPTS))
    import arm
    import execute
    import readout
    import report
    from arm import Run
    from kit_adapter import (
        configure,
        monitor_control,
        train_epoch_control,
        validate_location,
    )
finally:
    sys.path[:] = _path
    for _name in _names:
        sys.modules.pop(_name, None)
    sys.modules.update(_saved)


class Attack:
    attack_type = "pgd"
    pgd_steps = 10
    pgd_random_start = True

    def __init__(self, attack_type="pgd"):
        self.attack_type = attack_type


def generate(model, x, y, bound, config):
    assert config.pgd_steps == 0 and config.pgd_random_start
    return (x + torch.empty_like(x).uniform_(-bound, bound)).clamp(0, 1)


attacks = {"AttackConfig": Attack, "generate_adversarial_examples": generate}
noise = arm.Run("gaussian", 0.25, 42)
uniform = arm.Run("bounded", 0.03, 42)
decay = arm.Run("weight_decay", 0.0, 42)


def pilots(high=False):
    g = {
        x: arm.Pilot(p, 1.0)
        for x, p in zip(arm.GAUSS, [89, 85, 82, 78, 65], strict=True)
    }
    d = {x: arm.Pilot(84, 1.2 if high and x == 0.002 else 1.0) for x in arm.WD}
    return g, d


@pytest.mark.parametrize("epoch", [0, 40, 100])
def test_zero_steps_matches_expected_random_start(epoch):
    a = attacks["AttackConfig"](attack_type="pgd")
    b = arm.zero_step_attack(a)
    assert a.pgd_steps == 10 and b.pgd_steps == 0
    x = torch.linspace(0, 1, 4096).reshape(8, -1)
    torch.manual_seed(42)
    expected = attacks["generate_adversarial_examples"](
        None, x, None, arm.strength(uniform, epoch), b
    )
    torch.manual_seed(42)
    observed = arm.perturbed(uniform, x, epoch)
    assert torch.equal(expected, observed)
    assert 0 < (observed - x).abs().max() <= arm.strength(uniform, epoch) + 1e-7


def test_unclipped_noise_and_mixed_loss():
    x = torch.zeros(4, 1024)
    y = torch.ones_like(x)
    torch.manual_seed(7)
    noisy = arm.perturbed(noise, x, 150)
    assert noisy.min() < 0 and noisy.std().item() == pytest.approx(0.25, abs=0.015)
    torch.manual_seed(7)
    loss, ss, n = arm.objective(
        lambda t: t, torch.nn.functional.mse_loss, x, y, noise, 150
    )
    assert loss == 0.5 + 1.5 * ((noisy - y) ** 2).mean()
    assert arm.epoch_rms(float(ss), n) == pytest.approx(
        noisy.square().mean().sqrt().item()
    )
    with pytest.raises(ValueError):
        arm.epoch_rms(0, n)


def test_one_pass():
    x = torch.ones(2, 2)
    calls = []

    def forward(t):
        calls.append(1)
        return t

    _, ss, n = arm.objective(forward, torch.nn.functional.mse_loss, x, x, decay, 0)
    assert calls == [1] and ss == n == 0


def test_unique_paths_and_clean_settings():
    runs = [
        arm.Run(k, x, s)
        for k, levels in arm.GRID.items()
        for x in levels
        for s in (42, 43, 44)
    ]
    paths = set()
    seeds = tomllib.loads((KIT / "config.toml").read_text(encoding="utf8"))["seeds"][
        "autoencoder"
    ]
    for r in runs:
        assert r.prefix().startswith("set_b_noise/")
        for baseline in ("ncsa", "t4"):
            for bn in (True, False):
                a = arm.clean_plan(r, baseline, bn)
                assert a["epsilon"] == 0 and a["adversarial_inputs"] is None
                assert (
                    list(a["count_seeds"]) == seeds
                    and a["count_inputs"] == ("clean",) * 4
                )
                assert a["k"] == 16 and list(a["topk_seeds"]) == seeds[:2]
                paths.add(a["path"])
    assert len(paths) == 15 * 3 * 2 * 2


def test_resume_mismatch():
    ck = {"seed": 42, "batch_size": 128, "run_idx": 0, "arm": noise.identity()}
    noise.resume(ck)
    for r in (
        uniform,
        decay,
        arm.Run("gaussian", 0.06, 42),
        arm.Run("gaussian", 0.25, 43),
    ):
        with pytest.raises(ValueError):
            r.resume(ck)


@pytest.mark.parametrize("extra", [False, True])
def test_cap(extra):
    choice = arm.decide(*pilots(extra))
    assert choice["levels"] == (0.12, 0.25, 0.5)
    train, measure = arm.planned_runs(choice)
    assert (len(train), len(measure)) == ((22, 18) if extra else (18, 12))
    assert measure <= train


def test_skip_sweep_and_fallback():
    g, d = pilots(True)
    g = {s: arm.Pilot(85, 1.18) for s in g}
    r = arm.decide(g, d)
    assert not r["weight_decay"] and "fallback" in r["coverage"]


def test_decay_tiebreak_and_amendment():
    g, d = pilots(True)
    d[0] = arm.Pilot(80, 1.24)
    assert arm.decide(g, d)["weight_decay"] == arm.WD[:2]
    d[0] = arm.Pilot(80, 1.30)
    assert arm.decide(g, d)["weight_decay"] == arm.WD[2:]
    d[0] = arm.Pilot(85, 1.30)
    assert arm.decide(g, d)["weight_decay"] == arm.WD[:2]
    d[0] = arm.Pilot(84, 1.30)
    with pytest.raises(ValueError, match="dated amendment"):
        arm.decide(g, d)


@pytest.mark.parametrize(
    "lo,mid,hi",
    [(0.06, 0.08, 0.12), (0.12, 0.17, 0.25), (0.25, 0.35, 0.50), (0.50, 0.71, 1.0)],
)
def test_adjacent(lo, mid, hi):
    g, d = pilots(True)
    g = {s: arm.Pilot(78 if s == hi else 85, 1) for s in g}
    choice = arm.decide(g, d)
    assert choice["levels"] == (lo, mid, hi)
    train, final = arm.planned_runs(choice)
    assert (len(train), len(final)) == (23, 18)
    assert {r.seed for r in final if r.level == mid} == {42, 43, 44}
    assert not any(r.level == mid for r in execute.FIRST)


def test_plain_distance_and_uncovered_case():
    g, d = pilots()
    g[0.12] = arm.Pilot(81, 1)
    g[1.0] = arm.Pilot(90, 1)
    assert arm.decide(g, d)["levels"] == (0.06, 0.12, 0.5)
    g[0.06] = arm.Pilot(78, 1)
    with pytest.raises(ValueError, match="dated amendment"):
        arm.decide(g, d)
    g, d = pilots()
    g[0.25] = arm.Pilot(49, 1)
    with pytest.raises(ValueError, match="invalid pilot"):
        arm.decide(g, d)


@pytest.mark.parametrize("ratio", [1.17, 1.18, 1.3])
def test_unselected_pilot_cannot_veto_sweep(ratio):
    g, d = pilots(True)
    g[1.0] = arm.Pilot(65, ratio)
    c = arm.decide(g, d)
    assert c["levels"] == (0.12, 0.25, 0.50)
    assert c["selected_pilots_at_norm_threshold"] == []
    assert c["weight_decay"] == arm.WD[2:]
    assert len(arm.planned_runs(c)[0]) == 22
    g[0.25] = arm.Pilot(82, 1.18)
    c = arm.decide(g, d)
    assert c["selected_pilots_at_norm_threshold"] == [0.25]
    assert c["weight_decay"] == ()
    assert len(arm.planned_runs(c)[0]) == 18


def test_fallback_and_interpolated_norm_trigger():
    g, d = pilots(True)
    g = {s: arm.Pilot(85, 1.18 if s == 1 else 1) for s in g}
    assert arm.decide(g, d)["weight_decay"] == arm.WD[2:]
    g[0.5] = arm.Pilot(78, 1.17)
    c = arm.decide(g, d)
    assert c["levels"] == (0.25, 0.35, 0.5)
    assert len(arm.planned_runs(c)[0]) == 23
    g[0.5] = arm.Pilot(78, 1.18)
    c = arm.decide(g, d)
    assert c["selected_pilots_at_norm_threshold"] == [0.5]
    assert len(arm.planned_runs(c)[0]) == 19


def test_weak_tail_logged_only_after_valid_endpoint():
    rows = make_pilots()
    for row in rows:
        if row["kind"] == "gaussian" and row["level"] in (0.5, 1.0):
            row.update(clean_pct=49.99, norm_ratio=1.25)
        if row["level"] == 0.25:
            row["clean_pct"] = 50
        if row["level"] == 0.002:
            row["norm_ratio"] = 1.18
    c = execute.select(rows)
    assert c["excluded_above_high"] == [0.5, 1.0]
    assert c["levels"] == (0.12, 0.17, 0.25)
    assert len(rows) == 9 and c["weight_decay"] == arm.WD[2:]
    train, final = arm.planned_runs(c)
    assert len(train) == 23 and len(final) == 18
    assert not any(r.level in (0.5, 1.0) for r in final)
    with pytest.raises(ValueError, match="complete pilot grids"):
        execute.select([r for r in rows if r["level"] != 1.0])


@pytest.mark.parametrize(
    "accuracy,ratio",
    [(float("nan"), 1), (49, float("inf")), (49, 0), (-1, 1), (101, 1), (None, 1)],
)
def test_invalid_tail_never_exempt(accuracy, ratio):
    g, d = pilots()
    g[1.0] = arm.Pilot(accuracy, ratio)
    with pytest.raises(ValueError, match="invalid pilot"):
        arm.decide(g, d)


def test_excluded_pilots_only_stop_when_needed():
    g, d = pilots()
    d[0] = arm.Pilot(49, 1)
    with pytest.raises(ValueError, match="invalid pilot"):
        arm.decide(g, d)
    g, d = pilots()
    g[0.5] = arm.Pilot(81, 1)
    g[1.0] = arm.Pilot(49, 1)
    c = arm.decide(g, d)
    assert c["levels"] == (0.12, 0.25, 0.50) and c["excluded_on_fallback"] == [1.0]
    d[0] = arm.Pilot(49, 1)
    g[0.12] = arm.Pilot(85, 1.18)
    c = arm.decide(g, d)
    assert c["excluded_decay"] == [0] and not c["weight_decay"]
    del d[0]
    with pytest.raises(ValueError, match="complete pilot grids"):
        arm.decide(g, d)


def test_low_level_must_pass_for_overall_reading():
    checks = {s: {"sigma_0.2": 71.2} for s in (42, 43, 44)}
    assert readout.level_audit(checks)["all_pass"]
    checks[44]["sigma_0.2"] = 71.19
    audit = readout.level_audit(checks)
    assert audit == {"all_pass": False, "failed_seeds": [44]}
    base = {42: 10, 43: 9.9, 44: 10.1}
    out = report.outcomes(
        base,
        {s: base for s in (0.06, 0.12, 0.25)},
        {0.06: audit["all_pass"], 0.12: True, 0.25: True},
        "gaussian",
        "rescale",
        report.archived("ncsa", "rescale"),
        {0.06: 87, 0.12: 84.5, 0.25: 78},
    )
    assert set(out["levels"]) == {0.06, 0.12, 0.25}
    assert out["slope"] is None and out["sign_comparison"] is None
    assert out["bounded_levels"] == [0.12, 0.25] and out["noise_pass"][0.06] is False


def test_only_direction_for_two_seeds():
    row = report.contrast({42: 10, 43: 11, 44: 12}, {42: 30, 43: 10, 44: 9})
    assert row["seeds_43_44_direction"] == "lower" and row["factor"] > 1


def test_welch():
    assert arm.welch([1, 2, 3], [2, 3, 4]).df == pytest.approx(4)
    assert arm.welch([1, 2, 3], [2, 2, 2]).df == pytest.approx(2)
    with pytest.raises(ValueError):
        arm.welch([1] * 3, [2] * 3)


@pytest.fixture
def inputs():
    model = torch.nn.Linear(4, 2)
    return (
        model,
        [(torch.ones(8, 4) * 0.5, torch.arange(8) % 2)],
        attacks["AttackConfig"](attack_type="pgd"),
    )


@pytest.mark.parametrize("run", [noise, uniform])
def test_two_pass(inputs, run):
    model, batches, a = inputs
    seen = []
    model.register_forward_pre_hook(lambda m, args: seen.append(args[0].clone()))
    opt = Mock()
    crit = torch.nn.CrossEntropyLoss()
    result = train_epoch_control(
        run,
        123,
        model,
        batches,
        opt,
        crit,
        a,
        None,
        attacks["generate_adversarial_examples"],
    )
    assert len(seen) == 2 and torch.equal(seen[0], batches[0][0])
    assert result["perturbation_rms"] == pytest.approx(
        float((seen[0] - seen[1]).square().mean().sqrt())
    )
    assert a.pgd_steps == 10 and opt.step.call_count == 1
    assert result["loss"] == pytest.approx(
        sum(
            w
            * float(
                crit(
                    torch.nn.functional.linear(x, model.weight, model.bias),
                    batches[0][1],
                ).detach()
            )
            for w, x in zip([0.5, 1.5], seen, strict=True)
        )
    )


def test_nan_never_steps(inputs):
    model, batches, a = inputs
    opt = Mock()
    with pytest.raises(ValueError):
        train_epoch_control(
            noise,
            100,
            model,
            batches,
            opt,
            lambda x, y: x.mean() * torch.nan,
            a,
            None,
            None,
        )
    opt.step.assert_not_called()


def test_clean_original(inputs):
    model, batches, a = inputs
    cfg = {"training": {"batch_size": 128, "n_epochs": 200, "weight_decay": 0.0005}}
    assert configure(cfg, decay)["training"]["weight_decay"] == 0
    assert cfg["training"]["weight_decay"] == 0.0005
    original = Mock(return_value={"loss": 1.0})
    out = train_epoch_control(decay, 0, model, batches, None, None, a, original, None)
    assert original.call_args.args[4] == 0.0 and out["perturbation_rms"] == 0


def test_monitor_randomness(inputs):
    model, batches, a = inputs
    initial = torch.get_rng_state()
    result = monitor_control(
        model,
        noise,
        batches,
        a,
        lambda *args: {"accuracy": 80},
        lambda *args: {"0.03": float(torch.rand(()))},
    )
    assert (
        model.training
        and torch.equal(torch.get_rng_state(), initial)
        and "monitor_noise" in result
    )


def test_isolation(tmp_path):
    path = tmp_path / noise.prefix()
    path.mkdir(parents=True)
    validate_location(noise, path, None, 10, None, True)
    f = path / "ckpt_epoch010.pt"
    f.touch()
    validate_location(noise, path, f, 10, None, True)
    for args in [
        (uniform, path, f),
        (noise, path, None),
        (noise, path, tmp_path / f.name),
    ]:
        with pytest.raises(ValueError):
            validate_location(*args, 10, None, True)
    (path / "model.pt").touch()
    with pytest.raises(ValueError):
        validate_location(noise, path, f, 10, None, True)


def test_bn_copy():
    model = torch.nn.Sequential(torch.nn.BatchNorm1d(4), torch.nn.Dropout()).eval()
    copy = readout.recalibrated_copy(model, [(torch.full((8, 4), 3.0), None)], 8)
    assert torch.all(copy[0].running_mean == 3) and torch.all(
        model[0].running_mean == 0
    )
    assert not copy.training and not model.training and copy[1].training is False


def test_manipulation():
    rows = {
        s: {
            "sigma_0.2": 71.2,
            "stored": {"statistic": 100},
            "recomputed": {"statistic": 105},
        }
        for s in (42, 43, 44)
    }
    assert (
        readout.level_audit(rows)["all_pass"]
        and not readout.bn_audit(rows)["repeat_count"]
    )
    rows[43]["sigma_0.2"] = 71.19
    rows[43]["recomputed"]["statistic"] = 106
    assert (
        readout.level_audit(rows)["failed_seeds"] == [43]
        and readout.bn_audit(rows)["repeat_count"]
    )


@pytest.mark.parametrize("rerun", [False, True])
def test_readout(rerun):
    x = object()
    count = SimpleNamespace(measure_count=Mock(return_value={"count": 2.0}))
    top = SimpleNamespace(
        model_topk=Mock(
            return_value={
                "fits": [
                    {
                        "seed": s,
                        "k": 16,
                        "fit": {"epoch_dead_latents": [0] * 50},
                        "error": 0.4,
                    }
                    for s in [1001, 1002]
                ]
            }
        )
    )
    r = readout.read_clean(Run("bounded", 0.03, 43), x, "ncsa", 12, count, top, rerun)
    assert len(count.measure_count.call_args_list) == 8
    for i, call in enumerate(count.measure_count.call_args_list):
        assert call.args == (
            x,
            1001 + i % 4,
            "raw" if i < 4 else "rescale",
            None if i < 4 else 12,
        )
    assert len(r["topk"]) == (0 if rerun else 2)
    assert top.model_topk.call_count == len(r["topk"])


def make_pilots():
    ag, wd = pilots()
    rows = []
    for i, r in enumerate(sorted(execute.FIRST, key=lambda r: r.prefix()), 1):
        if r.kind == "bounded":
            continue
        v = (ag if r.kind == "gaussian" else wd)[r.level]
        rows.append(
            {
                "kind": r.kind,
                "level": r.level,
                "seed": 42,
                "model_sha256": f"{i:064x}",
                "clean_pct": v.clean_pct,
                "norm_ratio": v.norm_ratio,
            }
        )
    return rows


def test_selection_readouts_and_duplicates():
    rows = make_pilots()
    assert len(execute.FIRST) == 12
    assert execute.select(rows)["levels"] == (0.12, 0.25, 0.5)
    with pytest.raises(ValueError):
        execute.select(rows + rows[:1])
    rows[0]["count"] = 1000
    with pytest.raises(ValueError):
        execute.select(rows)


def test_marker_required(monkeypatch):
    plan = {
        "status": "REVIEWED_FOR_EXECUTION",
        "runtime": execute.EXPECTED,
        "training_runtime": execute.TRAINING,
        "registration": "a" * 40,
        "prereg_sha256": "b" * 64,
    }
    monkeypatch.setattr(execute, "document", lambda *x: plan)
    monkeypatch.setattr(execute, "committed", lambda *x: b"no marker")
    with pytest.raises(ValueError, match="registration"):
        execute.authorize("a" * 40)


@pytest.mark.parametrize(
    ("ref", "slope", "minimum"),
    [("ncsa", 149.80884, 2.961332), ("t4", 143.82798, 2.884648)],
)
def test_historical_clean(ref, slope, minimum):
    x = report.archived(ref, "rescale")
    assert x["interval"]["df"] == 10
    assert x["interval"]["estimate"] == pytest.approx(slope)
    assert x["minimum_adversarial_factor"] == pytest.approx(minimum)


def test_failed_manipulation():
    base = {42: 10, 43: 9.9, 44: 10.1}
    failed = {42: 40, 43: 39, 44: 41}
    old = report.archived("ncsa", "rescale")
    x = report.outcomes(
        base,
        {0.1: base, 0.2: failed, 0.3: base},
        {0.1: True, 0.2: False, 0.3: True},
        "gaussian",
        "rescale",
        old,
        {0.1: 86, 0.2: 84, 0.3: 78},
    )
    assert (
        x["slope"] is None and x["rising_levels"] == [0.2] and not x["bounded_levels"]
    )
    assert 0.2 in x["levels"] and x["reading"] == "level increase only (unadjusted)"


@pytest.mark.parametrize(
    "accuracy,passes,expected",
    [(84.5, True, [0.2]), (84.51, True, []), (78, False, [])],
)
def test_only_passing_levels_can_bound(accuracy, passes, expected):
    base = {42: 10, 43: 9.9, 44: 10.1}
    out = report.outcomes(
        base,
        {0.1: base, 0.2: base, 0.3: base},
        {0.1: False, 0.2: passes, 0.3: False},
        "gaussian",
        "rescale",
        report.archived("ncsa", "rescale"),
        {0.1: 85, 0.2: accuracy, 0.3: 71},
    )
    assert out["bounded_levels"] == expected and list(out["upper_factors"]) == expected
    assert out["slope"] is None and len(out["levels"]) == 3


def test_fail_closed_wrong_training_gpu(monkeypatch):
    assert execute.TRAINING["gpu"] == "Quadro RTX 6000"
    assert execute.EXPECTED["gpu"] == "NVIDIA A100 80GB PCIe"
    plan = {
        "status": "REVIEWED_FOR_EXECUTION",
        "runtime": execute.EXPECTED,
        "training_runtime": execute.EXPECTED,
    }
    monkeypatch.setattr(execute, "document", lambda *args: plan)
    with pytest.raises(ValueError, match="runtime"):
        execute.authorize("a" * 40)


def test_comparable_units():
    cs = {1: {"difference": {"low": -0.1, "high": 1.9}}}
    assert report.reading(cs, None, 2.88, True) == "unresolved"
    assert "bounded" in report.reading(cs, None, 2.96, True)
    assert report.reading(cs, None, 2.96, False) == "unresolved"
    cs[1]["difference"]["low"] = 0.01
    assert "level" in report.reading(cs, None, 2.96, True)
    assert "trend" in report.reading(cs, {"low": 1.0}, 2.96, True)


def test_reference_paths_match_legacy():
    import json
    from pathlib import Path

    ref = json.loads((SCRIPTS / "references.json").read_bytes())
    legacy = json.loads(
        (SCRIPTS.parent / "week4_a7/final_verification.json").read_bytes()
    )
    t4 = json.loads(
        (SCRIPTS.parent / "week10_c5_layer3_refit/checkpoint110.json").read_bytes()
    )
    assert len({e["sha256"] for g in ref.values() for e in g}) == 6
    for i in range(3):
        assert ref["ncsa"][i]["sha256"] == legacy["runs"][i]["sha256"]["model.pt"]
        assert ref["t4"][i]["sha256"] == t4[ref["t4"][i]["path"]]
    assert Path(execute.ROOT) == KIT


def screen_pair(accuracy, norm):
    return {
        "stored": {"statistic": 100, "clean_pct": accuracy, "mean_norm": norm},
        "recomputed": {"statistic": 100, "clean_pct": accuracy, "mean_norm": norm},
        "sigma_0.2": 71.2,
    }


def test_bn_mode_specific_denominator_and_flags():
    refs = {s: screen_pair(89, 1) for s in (42, 43, 44)}
    rows = {s: screen_pair(84, 1.18) for s in refs}
    for r in refs.values():
        r["recomputed"]["mean_norm"] = 2
    for r in rows.values():
        r["recomputed"].update(clean_pct=84.50, mean_norm=2.34)
    a = readout.paired_summary(rows, refs)
    assert a["recomputed"]["norm_ratio"] == pytest.approx(1.17)
    assert a["norm_crossing"] and not a["accuracy_shift"]
    rows[43]["recomputed"]["clean_pct"] = 84.51
    assert readout.paired_summary(rows, refs)["accuracy_shift"]
    assert readout.paired_summary({42: rows[42]}, refs)["norm_crossing"]
    assert not readout.bn_audit(rows)["repeat_count"]


@pytest.mark.parametrize(
    "low,high,passed,span,close",
    [
        (84, 78.7, True, True, True),
        (83.99, 78.7, True, False, False),
        (84, 78.71, True, False, False),
        (84, 66, False, True, False),
        (84, 78, False, True, True),
    ],
)
def test_final_reading_uses_three_stored_seeds(
    tmp_path, low, high, passed, span, close
):
    g, d = pilots()
    choice = arm.decide(g, d)
    _, final = arm.planned_runs(choice)
    ref = {}
    levels = {}
    for r in list(final) + [report.Baseline("ncsa", s) for s in (42, 43, 44)]:
        key = r.identity()
        k, x = key["kind"], key["level"]
        acc = {0.12: low, 0.5: high}.get(x, 80)
        row = screen_pair(acc + (43 - r.seed), 1.18)
        row["recomputed"]["clean_pct"] = 88
        if x == 0.5 and not passed and r.seed == 43:
            row["sigma_0.2"] = 71.19
        if k == "ncsa":
            row = screen_pair(89, 1)
            ref[r.seed] = row
        else:
            levels.setdefault((k, x), {})[r.seed] = row
        execute.save(
            tmp_path / "screen" / k / str(x) / f"{r.seed}.json",
            {"identity": {"model": key}, "values": row},
        )
    audit = readout.final_audits(levels, ref)
    result = report.screen_report(tmp_path, final, choice, audit)["gaussian"]
    assert result["covers_accuracy_range"] == span
    assert result["comparable_cost_supported"] == close
    assert result["high_below_tolerance"] == (high < 77.7)
    assert 0.5 in result["levels_at_norm_threshold"]
    audit[0]["repeat_count"] = True
    with pytest.raises(ValueError, match="paired screen replay"):
        report.screen_report(tmp_path, final, choice, audit)


def test_full_scalar_replay(tmp_path):
    import json

    choice = execute.select(make_pilots())
    selection = json.loads(json.dumps({"choice": choice, "pilots": make_pilots()}))
    _, final = arm.planned_runs(choice)
    ref = {}
    by_level = {}
    for r in list(final) + [report.Baseline("ncsa", i) for i in (42, 43, 44)]:
        key = r.identity()
        kind, level = key["kind"], key["level"]
        acc = {0.12: 84.0, 0.5: 78.7}.get(level, 82.0)
        v = screen_pair(acc, 1.18 if level == 0.12 else 1.0)
        if kind == "bounded":
            v["recomputed"]["statistic"] = 106
        if kind == "ncsa":
            ref[r.seed] = v
        else:
            by_level.setdefault((kind, level), {})[r.seed] = v
        execute.save(
            tmp_path / "screen" / kind / str(level) / f"{r.seed}.json",
            {"identity": {"model": key}, "values": v},
        )
    audit = readout.final_audits(by_level, ref)
    execute.save(tmp_path / "audits.json", {"values": audit})
    for ref in ("ncsa", "t4"):
        baselines = [report.Baseline(ref, i) for i in [42, 43, 44]]
        for r in list(final) + baselines:
            for bn in [False, True] if getattr(r, "kind", "") == "bounded" else [False]:
                m = 1 + (r.seed - 42) / 100 + getattr(r, "level", 0)
                item = {
                    "identity": arm.clean_plan(r, ref, bn),
                    "reference_norm": 1.0,
                    "counts": {
                        c: {
                            "mean": m,
                            "fits": [
                                {"count": m, "fit": {"seed": s}}
                                for s in range(1001, 1005)
                            ],
                        }
                        for c in ["raw", "rescale"]
                    },
                    "topk": {
                        c: {
                            "error": {16: m},
                            "fits": [
                                {
                                    "k": 16,
                                    "seed": s,
                                    "error": m,
                                    "fit": {"epoch_dead_latents": [0] * 50},
                                }
                                for s in (1001, 1002)
                            ],
                        }
                        for c in ["rescale", "standardize"]
                    },
                }
                ident = {
                    "model": r.identity(),
                    "reference": ref,
                    "ref_norm": 1.0,
                    "bn_recomputed": bn,
                }
                execute.save(
                    tmp_path / r.result(ref, bn) / "measure.json",
                    {"identity": ident, "values": item},
                )
    out = report.replay(tmp_path, selection)
    coverage = out["screens"]["gaussian"]
    assert coverage["covers_accuracy_range"] and coverage["comparable_cost_supported"]
    assert coverage["levels_at_norm_threshold"] == [0.12]
    assert out["screens"]["ncsa_baseline"]["stored"]["norm_ratio"] == 1
    assert len(out["t4"]["recomputed_counts"]) == 3
    assert out["ncsa"]["rescale"]["gaussian"]["reading"] == "positive trend"
    assert out["ncsa"]["rescale"]["gaussian"]["slope"]["df"] == 10
    corrupt = next(tmp_path.rglob("measure.json"))
    doc = json.loads(corrupt.read_bytes())
    doc["values"]["counts"]["raw"]["mean"] += 1
    corrupt.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="count replay"):
        report.replay(tmp_path, selection)


@pytest.mark.parametrize(
    "epoch, mult",
    [(0, 0.33), (39, 0.33), (40, 0.66), (99, 0.66), (100, 1.0), (199, 1.0)],
)
def test_literal_ramp(epoch, mult):
    for r in (noise, uniform):
        assert arm.strength(r, epoch) == r.level * mult


@pytest.mark.parametrize("run", [noise, uniform, Run("double_clean", 2.0, 42)])
def test_independent_sgd(run, inputs):
    from copy import deepcopy

    torch.manual_seed(282)
    m = (
        torch.nn.Sequential(torch.nn.BatchNorm1d(4), torch.nn.Linear(4, 2))
        .double()
        .eval()
    )
    ref = deepcopy(m).train()

    def optimizer(net):
        return torch.optim.SGD(
            net.parameters(), lr=0.03, momentum=0.9, weight_decay=0.0005
        )

    opt, expected = optimizer(m), optimizer(ref)
    ce = torch.nn.CrossEntropyLoss()

    def original(net, loader, o, loss, *unused):
        net.train()
        o.zero_grad()
        v = loss(net(x), y)
        v.backward()
        o.step()
        return {"loss": v.item()}

    for epoch, mult in [(39, 0.33), (100, 1.0)]:
        x = torch.rand(8, 4, dtype=torch.double)
        y = torch.arange(8) % 2
        state = torch.get_rng_state()
        actual = train_epoch_control(
            run,
            epoch,
            m,
            [(x, y)],
            opt,
            ce,
            inputs[2],
            original,
            attacks["generate_adversarial_examples"],
        )
        after = torch.get_rng_state()
        torch.set_rng_state(state)
        expected.zero_grad()
        clean = ce(ref(x), y)
        size = run.level * mult
        if run.kind == "double_clean":
            loss = 2 * clean
        else:
            z = (
                x + size * torch.randn_like(x)
                if run.kind == "gaussian"
                else (x + torch.empty_like(x).uniform_(-size, size)).clamp(0, 1)
            )
            loss = 0.5 * clean + 1.5 * ce(ref(z), y)
        loss.backward()
        expected.step()
        assert torch.equal(after, torch.get_rng_state())
        assert actual["loss"] == pytest.approx(loss.item(), abs=1e-12, rel=0)
        torch.testing.assert_close(m.state_dict(), ref.state_dict(), rtol=0, atol=1e-12)


def test_two_seed_sensitivity_keeps_all_controls():
    row = report.contrast({42: 1, 43: 10, 44: 10}, {42: 22, 43: 8, 44: 8})
    assert row["seeds_43_44_direction"] == "higher"


@pytest.mark.parametrize("low", [-0.01, 0, 0.001])
def test_extra_wave_only_after_ncsa_trigger(monkeypatch, tmp_path, low):
    monkeypatch.setitem(sys.modules, "report", report)
    monkeypatch.setattr(
        report, "size_evidence", lambda *args: ({"test": "hash"}, {"low": low})
    )
    monkeypatch.setattr(execute, "authorize", lambda *args: ({}, set(), {}))
    monkeypatch.setattr(execute, "git", lambda *args: b"")
    record = execute.followup_record(tmp_path, "p", "s", {})
    monkeypatch.setattr(execute, "document", lambda *args: record)

    def wave():
        return execute.wave(tmp_path, "p", "s", "f")[1]

    if low > 0:
        assert wave() == {Run("double_clean", 2.0, s) for s in [42, 43, 44]}
    else:
        with pytest.raises(ValueError):
            wave()
    record["selection_commit"] = "stale"
    with pytest.raises(ValueError):
        wave()


@pytest.mark.parametrize("rise", [True, False])
def test_joint_bound_and_levels(rise):
    gaussian = {
        "reading": "bounded relative to observed minimum",
        "bounded_levels": [0.25],
        "rising_levels": [],
        "upper_factors": {0.25: 1.5},
        "levels": {0.25: 42},
    }
    size = {"rising_levels": [0.03] if rise else [], "bounded_levels": []}
    result = report.joint_reading({"bounded": size, "gaussian": gaussian})
    assert result["size_matched_rise"] == rise
    assert bool(gaussian["bounded_levels"]) != rise
    assert bool(gaussian["upper_factors"]) != rise
    assert gaussian["levels"] == {0.25: 42}
    assert result["attribution"] == "open"
    size.update(rising_levels=[], bounded_levels=[0.03])
    gaussian.update(rising_levels=[0.25], reading="level increase only (unadjusted)")
    assert report.joint_reading({"bounded": size, "gaussian": gaussian})[
        "gaussian_rise_with_bounded_size_control"
    ]


def test_followup_start_limit(tmp_path):
    from datetime import timedelta

    limit = execute.START_BEFORE
    with pytest.raises(ValueError, match="cutoff"):
        execute.check_start(tmp_path, {}, None, limit)
    execute.check_start(tmp_path, {}, None, limit - timedelta(seconds=1))
    execute.check_start(tmp_path, {}, "checkpoint", limit)
    with pytest.raises(ValueError, match="checkpoint"):
        execute.check_start(tmp_path, {}, None, limit)
    with pytest.raises(ValueError, match="invalid"):
        execute.check_start(tmp_path, {"wrong": True}, "checkpoint", limit)
