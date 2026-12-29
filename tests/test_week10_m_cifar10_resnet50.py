"""Week 10 M: the CIFAR-10 ResNet-50 runner's paths, platform guard, stage shape, report and late-decline check, on
fabricated records and random weights. No checkpoint, dataset or GPU is used."""

import importlib.util
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "scripts" / "set_a" / "week10_m_cifar10_resnet50"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


m = _load("week10_m_measure_test", FOLDER / "measure.py")
ld = _load("week10_m_late_decline_test", FOLDER / "late_decline.py")

TOPK = {"0": 0.30, "0.25": 0.29, "0.5": 0.28, "1.0": 0.26}


def curve(decline: float) -> list[float]:
    """50 epoch losses whose decline over epochs 41 to 50 is `decline`."""
    losses = [1.0 - 0.01 * i for i in range(40)] + [0.5] * 10
    losses[49] = 0.5 * (1 - decline)
    return losses


def records(declines=None, gpu=m.GPU, torch_version=m.TORCH):
    """Fabricated saved records for the four models; declines[label] = (seed 1001, seed 1002)."""
    declines = declines or {e: (0.010, 0.011) for e in m.LABELS}
    out = {}
    for i, e in enumerate(m.LABELS):
        d = m.result_dir(e)
        out[f"{d}/stats.json"] = {"gpu": gpu, "torch": torch_version, "allow_tf32": False,
                                  "clean": {"mean_norm": 2.0 + i}, "top1_accuracy": 95.0 - 4 * i,
                                  "accuracy_check": {"published_top1": 95.0 - 4 * i}}
        for j, c in enumerate(m.COUNT_CONDITIONS):
            out[f"{d}/count_{c}.json"] = {"count": 1000.0 - 100 * i + j}
        for c in m.TOPK_CONDITIONS:
            fits = [{"k": k, "seed": s, "error": TOPK[e] + 0.1 * (16 - k) / 8,
                     "fit": {"epoch_losses": curve(declines[e][n]), "epochs_run": 50}}
                    for k in (8, 16, 32) for n, s in enumerate((1001, 1002))]
            out[f"{d}/topk_{c}.json"] = {"error": {"8": TOPK[e] + 0.1, "16": TOPK[e], "32": TOPK[e] - 0.1},
                                         "fits": fits}
    return out


def test_result_paths():
    assert m.result_dir("0.25") == "set_a_c6/cifar10_resnet50/eps_0.25/layer4"
    assert len(m.files_for("1.0")) == 6
    with pytest.raises(ValueError):
        m.result_dir("0.75")


def test_platform_guard():
    m.check_platform("NVIDIA A100-SXM4-40GB", "2.11.0+cu130")
    for gpu, version in (("NVIDIA A100-SXM4-80GB", "2.11.0+cu130"), ("NVIDIA A100-SXM4-40GB", "2.14.1+cu130"),
                         ("Tesla T4", "2.11.0+cu130")):
        with pytest.raises(SystemExit):
            m.check_platform(gpu, version)


def test_layer4_gives_160000_rows_of_2048_channels():
    from iuha.measures import count
    loader = m._loader()
    torch.manual_seed(0)
    model = count.load_for_measurement(m.normalized(loader.build_resnet50(), loader))
    images = torch.randint(0, 256, (2, 3, 32, 32), dtype=torch.uint8)
    acts = count.extract_activations(model, images, f"net.{m.STAGE}", batch_size=2)
    assert tuple(acts.shape) == (2, 2048, 16)
    with pytest.raises(ValueError):
        m.check_rows(acts)


def test_report_slopes_and_sides():
    s = m.build_report(records().__getitem__)
    assert s["values"]["topk_standardize_k16"] == [TOPK[e] for e in m.LABELS]
    r = s["responses"]["topk"]["r_p"]
    assert r["estimate"] < 0 and r["side"] in ("negative", "unresolved")
    assert s["responses"]["count"]["r_p"]["side"] == "negative"
    assert "Normalized slopes" in m.markdown(s)


def test_report_rejects_another_platform():
    with pytest.raises(ValueError):
        m.build_report(records(gpu="NVIDIA A100-SXM4-80GB").__getitem__)


def test_late_decline_no_refit_within_seed_spread():
    result = ld.run(records().__getitem__)
    assert result["refit_needed"] is False
    assert all(not c["exceeds_seed_spread"] for c in result["checks"])


def test_late_decline_refit_when_direction_points_to_zero():
    # epsilon = 0 declines much more: longer training moves the (negative) slope up, toward zero.
    declines = {"0": (0.050, 0.051), "0.25": (0.010, 0.011), "0.5": (0.010, 0.011), "1.0": (0.010, 0.011)}
    result = ld.run(records(declines).__getitem__)
    for c in result["checks"]:
        assert c["exceeds_seed_spread"] and c["longer_training_moves_slope"] == "up"
        assert c["refit"] == (c["interval"]["low"] < 0)
    assert "refit" in result["verdict"].lower()


def test_loader_check_runs_on_every_model_before_any_is_measured(monkeypatch):
    import types

    import set_a_measure as sam
    loader = m._loader()
    measured = {"0": 95.25, "0.25": 92.77, "0.5": 88.0, "1.0": 81.62}       # eps 0.5 is 2.83 points low
    order = iter(m.LABELS)
    monkeypatch.setattr(loader, "load_model", lambda d, label: (loader.build_resnet50(), {}))
    monkeypatch.setattr(sam, "accuracy", lambda *args: measured[next(order)])
    hub = types.SimpleNamespace(files=set())
    a = types.SimpleNamespace(model_dir=Path("."))
    with pytest.raises(SystemExit, match="0.5 failed the loader check"):
        m.check_accuracies(a, hub, loader, None, None, torch.device("cpu"))
    measured["0.5"] = 90.83
    order = iter(m.LABELS)
    assert set(m.check_accuracies(a, hub, loader, None, None, torch.device("cpu"))) == set(m.LABELS)


def test_refit_summary_ratio_and_epoch50_check():
    rf = _load("week10_m_refit_test", FOLDER / "refit.py")
    err = {("0", 50): 0.30, ("0", 150): 0.28, ("1.0", 50): 0.24, ("1.0", 150): 0.22}
    state = {"fits": {rf.fit_key(e, c, s): {"error_at": {"50": err[e, 50], "150": err[e, 150]}}
                      for e in rf.MODELS for c in rf.CONDITIONS for s in rf.SEEDS},
             "run_epoch50": rf.run_epoch50_errors(records().__getitem__)}
    # the fabricated 50-epoch run gives every fit of a model its k = 16 error
    assert state["run_epoch50"]["0"]["standardize"] == {"1001": TOPK["0"], "1002": TOPK["0"]}
    s = rf.summarize(state)
    r = s["conditions"][0]
    assert r["at"]["50"]["ratio"] == pytest.approx(0.24 / 0.30)
    assert r["at"]["150"]["ratio"] == pytest.approx(0.22 / 0.28)
    assert r["ratio_moved"] == "down"
    assert r["epoch50_check"]["eps0_s1001"]["relative_difference"] == pytest.approx(0.0)
    assert "ratio moved" in rf.markdown(s, {"platform": {"gpu": m.GPU, "torch": m.TORCH, "commit": "abc"}})
