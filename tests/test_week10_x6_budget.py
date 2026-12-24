"""No fitting. Check pairing, saved references, negative gates and report arithmetic."""

import csv
import importlib.util
import io
import json
import sys
import tarfile
from pathlib import Path

import pytest

D = Path(__file__).resolve().parents[1] / "scripts/set_c/week10_x6_budget"
sys.path.insert(0, str(D))


def module(name):
    spec = importlib.util.spec_from_file_location(name, D / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


x = module("diagnostic")
p = c = module("replay")
sys.path.pop(0)

R = D.parent / "week10_x6"


def data():
    old = x.baseline(R / "records", x.evidence())
    fake = {}
    for (a, c, k, j), fit in old.items():
        first = {"error": fit["error"], "dead_latents": fit["dead_latents"]}
        second = {
            "error": fit["error"] * (0.5 if a == "CL" else 0.75),
            "dead_latents": fit["dead_latents"],
        }
        fake[a, c, k, j] = {
            "k": k,
            "rows": 5000,
            "epochs_run": 150,
            "n_latents": 2048,
            "seed": j,
            "epoch_scores": [first] * 50 + [second] * 100,
            "epoch_losses": list(range(150, 0, -1)),
        }
    return old, fake


def test_saved_50_and_synthetic_150():
    old, fake = data()
    result = x.summarize(old, fake)
    assert len(result["individual"]) == 36
    assert all(v["drift"] == 0 for v in result["individual"])
    with (R / "paired.csv").open() as f:
        tables = {
            (r["condition"], int(r["metric"])): r
            for r in csv.DictReader(f)
            if r["metric"].isdigit()
        }
    for c, k in x.itertools.product(x.MODES, x.KS):
        g = result["gaps"][c][str(k)]
        assert g["at50"] == g["registered"]
        assert g["at50"]["mean"] == pytest.approx(
            float(tables[c, k]["mean_NCL_minus_CL"]), abs=1e-9
        )
        for n, j in enumerate(x.SEEDS):
            v = 0.75 * float(tables[c, k][f"NCL_{j}"]) - 0.5 * float(
                tables[c, k][f"CL_{j}"]
            )
            assert g["at150"]["by_seed"][n] == pytest.approx(v, abs=1e-9)


@pytest.mark.parametrize(
    "change", ["missing", "wrongseed", "badloss", "short", "invalid", "wrongbudget"]
)
def test_corrupt(change):
    old, fake = data()
    h = fake[x.KEYS[0]]
    if change == "missing":
        fake.pop(x.KEYS[0])
    if change == "wrongseed":
        h["seed"] = 987
    if change == "badloss":
        h["epoch_losses"][13] = float("nan")
    if change == "short":
        h["epoch_scores"].pop()
    if change == "invalid":
        h["epoch_scores"][-1]["error"] = float("inf")
    if change == "wrongbudget":
        h["epochs_run"] = 50
    with pytest.raises(ValueError):
        x.summarize(old, fake)


@pytest.mark.parametrize("reason", ["missing", "stale", "no_decision"])
def test_no_fit(reason):
    args = {
        "pins": x.hashes(),
        "approved_by_mentor": True,
        "decision_reference": "test-only",
    }
    if reason == "missing":
        args = {}
    if reason == "stale":
        args["pins"]["X6_dated_section.md"] = "0" * 64
    if reason == "no_decision":
        args["decision_reference"] = ""
    with pytest.raises(ValueError):
        x.authorize(args)


@pytest.mark.parametrize(
    "values,decision",
    [((0.01, 0.02), "lower"), ((0.01, 1.0), "mixed"), ((0.01, 0.0), "unresolved")],
)
def test_signs(values, decision):
    old, new = data()
    for seed, value in zip(x.SEEDS, values, strict=True):
        high = new["NCL", "rescale", 16, seed]
        low = new["CL", "rescale", 16, seed]
        high["epoch_scores"][-1]["error"] = value or low["epoch_scores"][-1]["error"]
    g = x.summarize(old, new)["gaps"]["rescale"]["16"]
    assert g["at150"]["direction"] == decision
    assert g["registered"]["direction"] == "higher"
    assert g["within_refit_reversal"][0]


def test_stale_registration(monkeypatch):
    monkeypatch.setattr(x.subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(x.subprocess, "check_output", lambda *a: b"unrelated section")
    with pytest.raises(ValueError, match="dated text"):
        x.registration({"registration_commit": "1" * 40})
    with pytest.raises(ValueError, match="missing registration"):
        x.registration({})


def test_badk():
    old, new = data()
    new["CL", "raw", 8, 1001]["k"] = 16
    with pytest.raises(ValueError, match="fit"):
        x.summarize(old, new)


def archive(case):
    old, fits = data()
    report = c.x.summarize(old, fits)
    report["approval"] = json.loads((c.HERE / "decision118.json").read_bytes())
    items = {
        name: (c.HERE / name).read_bytes()
        for name in ("decision118.json", "launch.sha256")
    }
    items["jobid"] = (c.JOB + "\n").encode()
    if case == "gap":
        report["gaps"]["raw"]["8"]["at150"]["mean"] = 99
    items["diagnostic_only/report.json"] = json.dumps(report).encode()
    for (a, m, k, j), h in fits.items():
        items[f"diagnostic_only/{a}_{m}_k{k}_{j}.json"] = json.dumps(h).encode()
    if case == "missing":
        items.popitem()
    if case == "id":
        items["jobid"] = b"0"
    b = io.BytesIO()
    with tarfile.open(fileobj=b, mode="w:gz") as t:
        for name, raw in items.items():
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            t.addfile(info, io.BytesIO(raw))
    return b.getvalue()


def test_valid():
    assert "36/36" in c.render(c.validate(archive("ok")))


@pytest.mark.parametrize("case", ["missing", "gap", "id"])
def test_archive_rejected(case):
    with pytest.raises(ValueError):
        c.validate(archive(case))


def test_pairs():
    report = p.validate(archive("ok"))
    text = p.paired(report)
    assert (
        text.count("|Mean|") == 9 and text.count("|1001|") == text.count("|1002|") == 9
    )
    report["gaps"]["standardize"]["16"]["at50"]["mean"] += 0.001
    with pytest.raises(ValueError, match="paired gap"):
        p.paired(report)


def test_direction():
    assert p.transition(1, 0) == "tie present"
    assert p.transition(-1, 1) == "reversed"
    assert p.transition(-1, -2) == "unchanged"


def test_published_x6_diagnostic():
    p.main()
