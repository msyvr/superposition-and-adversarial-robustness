"""Fixture validation only. No downloads, fits or uploads."""

import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = (
    Path(__file__).resolve().parents[1] / "scripts/set_a/week9_full_epsilon_execution"
)
a = SimpleNamespace(**runpy.run_path(str(HERE / "refit.py")))
M = a.M
PROPOSAL = json.loads((HERE / "execution_manifest_PROPOSAL.json").read_bytes())


def test_proposal_stays_inactive():
    with pytest.raises(ValueError, match="source"):
        a.validate(PROPOSAL)


def snapshot(series):
    plan = M["plan"](*series)
    recipe = M["recipe"](PROPOSAL, *series)
    data = {}
    for i, item in enumerate(plan):
        pin = item["checkpoint"]
        base = {
            "execution_recipe": recipe,
            "checkpoint_pin": pin,
            "runtime": recipe["runtime"],
            "allow_tf32": False,
            "stage": "layer4",
            "images": 10000,
            "arch": series[0],
            "norm": series[1],
            "epsilon_pixel_fraction": item["epsilon_pixel_fraction"],
        }
        for path in item["files"]:
            rec = data[path] = base.copy()
            name = Path(path).stem
            if name == "stats":
                correct = float(M["published_accuracy"](pin)[0] or 70)
                rec.update(
                    clean={"mean_norm": 17 + i},
                    top1_accuracy=correct,
                    accuracy_check=M["accuracy_check"](pin, correct),
                )
                if i == 0:
                    ref = M["fresh_reference"](rec, path, recipe, pin)
                continue
            kind, cond = name.split("_")
            rescale = cond == "rescale"
            tr = {
                "condition": cond,
                "mean_activation_norm": 17 + i,
                "reference_norm": 17 if rescale else None,
            }
            if rescale:
                tr["scale"] = 17 / (17 + i)
            rec.update(
                condition=cond,
                reference_norm=tr["reference_norm"],
                fresh_reference=ref,
                seeds=[1001, 1002],
            )
            if kind == "count":
                rec.update(
                    count=50 + i,
                    fits=[
                        {
                            "ae_config": recipe["count_config"],
                            "fit": {"seed": s, "fit_rows": 10000},
                            "count": 50 + i,
                            "transform": tr,
                        }
                        for s in rec["seeds"]
                    ],
                )
            else:
                value = (16 + i) / 128
                rec.update(
                    rows=490000,
                    config=recipe["topk_config"],
                    transform=tr,
                    error={str(k): value for k in (8, 16, 32)},
                    fits=[
                        {
                            "seed": s,
                            "k": k,
                            "error": value,
                            "fit": {
                                "seed": s,
                                "k": k,
                                "rows": 490000,
                                "epochs_run": 50,
                                "stopped_early": False,
                                "epoch_losses": [1.0] * 49 + [1.0 - 0.01 * i],
                            },
                        }
                        for s in rec["seeds"]
                        for k in (8, 16, 32)
                    ],
                )
    return SimpleNamespace(files=data, read_json=data.__getitem__), {
        p: M["digest"](data[p]) for p in plan[0]["files"]
    }


@pytest.mark.parametrize("series", list(M["GRIDS"]))
def test_trigger(series):
    hub, _ = snapshot(series)
    labels = list(M["GRIDS"][series])
    check = a.diagnose(PROPOSAL, *series, labels, hub.files)
    assert check["triggered"]
    decision = {
        "status": "ENDPOINT_REFIT",
        "reference": "test only",
        "diagnostic_sha256": M["digest"](check),
    }
    a.permit(check, dict(check), decision)
    for key, val in (
        ("reference", ""),
        ("status", "none"),
        ("diagnostic_sha256", "stale"),
    ):
        with pytest.raises(ValueError):
            a.permit(check, check, decision | {key: val})
    with pytest.raises(ValueError):
        a.permit(check, check | {"snapshot": "stale"}, decision)
    for row in hub.files.values():
        if "error" in row:
            for g in row["fits"]:
                g["fit"]["epoch_losses"] = [1.0] * 50
    stable = a.diagnose(PROPOSAL, *series, labels, hub.files)
    assert not stable["triggered"]
    with pytest.raises(ValueError):
        a.permit(stable, stable, decision)


@pytest.mark.parametrize("series", list(M["GRIDS"]))
def test_bad_selection_or_fit(series):
    hub, _ = snapshot(series)
    labels = list(M["GRIDS"][series])
    for bad in (labels[:-1], labels[1:], labels[::-1], labels + labels):
        with pytest.raises(ValueError):
            a.inventory(*series, bad)
    target = M["plan"](*series)[-1]["files"][-1]
    hub.files[target]["fits"][2]["fit"]["epoch_losses"][40] = float("nan")
    with pytest.raises(ValueError):
        a.diagnose(PROPOSAL, *series, labels, hub.files)


def test_repeat_is_visible():
    old = {"k": 16, "seed": 1002, "error": 0.25, "fit": {"epoch_losses": [1.0] * 50}}
    fit = {
        "k": 16,
        "seed": 1002,
        "stopped_early": False,
        "rows": 490000,
        "epochs_run": 150,
        "epoch_losses": [1.0] * 150,
        "epoch_scores": [{"error": 0.125}] * 150,
    }
    assert a.compare(fit, old)["drift"] == -0.125
    for key, val in (
        ("k", 8),
        ("seed", 1001),
        ("epochs_run", 50),
        ("stopped_early", True),
        ("epoch_losses", [1.0] * 149),
    ):
        with pytest.raises(ValueError):
            a.compare(fit | {key: val}, old)


def test_zero_evidence_and_scope(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    launcher = runpy.run_path(str(HERE / "launch_reviewed.py"))
    records = {}
    selection = {
        "manifest_sha256": M["digest"](PROPOSAL),
        "reference": "test",
        "decided_utc": "2026-12-23T10:00Z",
        "zeros": {},
        "series": {},
    }
    for series, grid in M["GRIDS"].items():
        name = "/".join(series)
        hub, pins = snapshot(series)
        records.update(hub.files)
        selection["zeros"][name] = {"seconds": 5, "records": pins}
        selection["series"][name] = list(grid)
    fn = launcher["validate_zeros"]
    fn(selection, PROPOSAL, records.__getitem__)
    with pytest.raises(ValueError):
        fn(selection | {"zeros": {}}, PROPOSAL, records.__getitem__)
    selection["zeros"]["resnet18/l2"]["seconds"] = 0
    with pytest.raises(ValueError):
        fn(selection, PROPOSAL, records.__getitem__)
    selection["zeros"]["resnet18/l2"]["seconds"] = 5
    records[next(iter(records))]["edited"] = True
    with pytest.raises(ValueError):
        fn(selection, PROPOSAL, records.__getitem__)
