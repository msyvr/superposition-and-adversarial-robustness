"""scripts/set_c/week5_b3: set (c)'s measures (B3), robustness readouts (B4) and the Kaggle kernel that runs them."""

import ast
import base64
import hashlib
import importlib.util
import json
import sys

import pytest

from iuha.config import ROOT


def load(name: str, *parts: str):
    spec = importlib.util.spec_from_file_location(name, ROOT.joinpath("scripts", *parts))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


scm = load("set_c_measure", "set_c", "week5_b3", "set_c_measure.py")
scr = load("set_c_readouts", "set_c", "week5_b3", "set_c_readouts.py")
kernel = load("set_c_build_kernel", "set_c", "week5_b3", "build_kernel.py")
c1 = scm.c1


class FakeHub:
    """Hugging Face as a dict of path -> JSON object."""

    def __init__(self, store: dict):
        self.store = store
        self.files = set(store)

    def read_json(self, path: str):
        return self.store[path]


def fit(label: str, norm: float, reference: float) -> dict:
    return {"input": label, "transform": {"reference_norm": reference, "mean_activation_norm": norm,
                                          "scale": reference / norm}}


def store_for(group: str, run: int, value: float) -> dict:
    """One model's result files, with values offset by `value` so each model is recognizable."""
    d = scm.result_dir(scm.REFERENCE, group, 0.0, run, scm.STAGE)
    out = {f"{d}/stats_all.json": {"accuracy": {"clean": 80.0 + value, "adversarial": None},
                                   "gpu": "Tesla T4", "torch": "2.6.0"},
           scm.norms_path(group, run): {"group": group, "run": run, "model": scm.GROUPS[group][run][2],
                                        "model_sha256": "ab" * 32, "gpu": "Tesla T4", "torch": "2.6.0",
                                        "norms": {scm.STAGE: {"clean": 5.0 + value, "adversarial": 5.0 + value}}}}
    for cond in c1.CONDITIONS:
        out[f"{d}/count_{cond}.json"] = {
            "count": 50.0 + value, "clean_mean": 49.0 + value, "adversarial_mean": 51.0 + value,
            "fit_counts": [49.0, 49.0, 51.0, 51.0], "adversarial_equals_clean": True,
            "fits": [fit("clean", 5.0 + value, 5.5), fit("adversarial", 5.0 + value, 5.5)]}
        out[f"{d}/comparison_{cond}.json"] = {"statistic": 190.0 + value, "clean": {"statistic": 190.0 + value},
                                              "adversarial": None}
    for cond in c1.TOPK_CONDITIONS:
        out[f"{d}/topk_{cond}.json"] = {"error": {"8": 0.03 + value, "16": 0.02 + value, "32": 0.01 + value}}
    return out


def full_store() -> dict:
    store = {scm.REFERENCE_PATH: {"reference_norms": {scm.STAGE: {"clean": 5.5, "adversarial": 5.5}}}}
    for i, (group, models) in enumerate(scm.GROUPS.items()):
        for _, run, _ in models:
            store.update(store_for(group, run, i + run / 10))
    return store


# --- the models -------------------------------------------------------------------------------------------------


def test_six_models_three_seeds_per_set():
    assert set(scm.GROUPS) == {"robust", "non_robust"}
    for group, models in scm.GROUPS.items():
        assert [(eps, run) for eps, run, _ in models] == [(0.0, 0), (0.0, 1), (0.0, 2)]
        assert all(f"/{scm.SETS[group]}/run_{run}/model.pt" in path for _, run, path in models)


def test_every_model_has_week4s_recorded_sha256():
    expected = scm.expected_sha256()
    paths = {path for models in scm.GROUPS.values() for _, _, path in models}
    assert set(expected) == paths
    assert all(len(sha) == 64 for sha in expected.values())
    assert len(set(expected.values())) == 6


def test_register_adds_set_c_to_c1_without_touching_set_b():
    before = dict(c1.GROUPS)
    scm.register()
    assert c1.selected("robust", None, scm.RUNS) == scm.GROUPS["robust"]
    assert c1.selected("non_robust", None, scm.RUNS) == scm.GROUPS["non_robust"]
    assert all(c1.GROUPS[g] == models for g, models in before.items())
    assert c1.result_dir("set_c", "robust", 0.0, 1, "layer4.1") == "set_c/week5_b3/measures/robust/run_1/layer4.1"


def test_results_stay_out_of_set_bs_folder():
    paths = [scm.result_dir(scm.REFERENCE, g, 0.0, r, scm.STAGE) for g in scm.GROUPS for r in scm.RUNS]
    paths += [scm.norms_path(g, r) for g in scm.GROUPS for r in scm.RUNS] + [scm.REFERENCE_PATH]
    assert len(set(paths)) == len(paths)
    assert all(p.startswith("set_c/week5_b3/") for p in paths)


# --- the reference ----------------------------------------------------------------------------------------------


def test_reference_is_the_mean_norm_of_all_six_and_adversarial_equals_clean():
    records = [scm.norm_record(n) for n in (4.0, 5.0, 6.0, 7.0, 8.0, 9.0)]
    refs = scm.reference(records)
    assert refs[scm.STAGE]["clean"] == pytest.approx(6.5)
    assert refs[scm.STAGE]["adversarial"] == refs[scm.STAGE]["clean"]


def test_reference_needs_all_six():
    with pytest.raises(ValueError, match="six"):
        scm.reference([scm.norm_record(5.0)] * 5)


def test_measure_arguments_are_c1s_registered_ones():
    a = scm.measure_arguments(["robust"])
    assert a.stages == [scm.STAGE] and a.runs == list(scm.RUNS) and a.epsilons is None
    assert tuple(a.conditions) == c1.CONDITIONS and tuple(a.topk_conditions) == c1.TOPK_CONDITIONS
    assert a.topk is True and a.reference == scm.REFERENCE and a.groups == ["robust"]


# --- the report -------------------------------------------------------------------------------------------------


def test_report_rows_one_per_model_and_condition():
    rows, models = scm.collect(FakeHub(full_store()))
    assert len(rows) == 6 * 3 and len(models) == 6
    first = rows[0]
    assert (first["group"], first["set"], first["run"], first["training_seed"]) == ("robust", "robust_CIFAR", 0, 42)
    assert first["condition"] == "raw" and first["count"] == 50.0 and first["comparison"] == 190.0
    assert first["topk_k16"] is None                      # the TopK error has no raw condition
    rescale = next(r for r in rows if r["group"] == "non_robust" and r["run"] == 2 and r["condition"] == "rescale")
    assert rescale["topk_k16"] == pytest.approx(0.02 + 1.2)
    assert rescale["reference_norm_clean"] == 5.5 and rescale["scale_clean"] == pytest.approx(5.5 / 6.2)
    assert rescale["mean_norm_clean"] == pytest.approx(6.2)


def test_report_models_carry_norm_accuracy_hash_and_platform():
    _, models = scm.collect(FakeHub(full_store()))
    m = models[-1]
    assert (m["group"], m["run"]) == ("non_robust", 2)
    assert m["mean_norm_clean"] == pytest.approx(6.2) and m["accuracy_clean"] == pytest.approx(81.2)
    assert m["model_sha256"] == "ab" * 32 and m["gpu"] == "Tesla T4" and m["torch"] == "2.6.0"


def test_report_refuses_an_unfinished_model():
    store = full_store()
    del store[f"{scm.result_dir(scm.REFERENCE, 'robust', 0.0, 1, scm.STAGE)}/topk_rescale.json"]
    with pytest.raises(ValueError, match="robust run 1.*topk_rescale"):
        scm.collect(FakeHub(store))


def test_report_refuses_a_second_platform():
    store = full_store()
    store[scm.norms_path("robust", 0)]["gpu"] = "A100"
    with pytest.raises(ValueError, match="one platform"):
        scm.collect(FakeHub(store))


def test_written_report(tmp_path):
    scm.write_report(FakeHub(full_store()), tmp_path)
    values = (tmp_path / "set_c_values.csv").read_text(encoding="utf-8").splitlines()
    assert len(values) == 1 + 18 and values[0].startswith("reference,group,set,")
    rescale = json.loads((tmp_path / "set_c_rescale.json").read_text(encoding="utf-8"))
    assert rescale["reference_norms"][scm.STAGE]["clean"] == 5.5 and len(rescale["models"]) == 6
    assert "| robust | 0 | raw | 50.00 | 190.00 |" in (tmp_path / "set_c_values.md").read_text(encoding="utf-8")


# --- the readouts -----------------------------------------------------------------------------------------------


def test_readouts_are_c2s_attack_and_c1s_noise():
    c2 = load("manipulation_check", "set_b", "week4_c2", "manipulation_check.py")
    assert (scr.ATTACK_EPSILON, scr.PGD_STEPS, scr.PGD_ALPHA, scr.ATTACK_SEED) == (
        c2.ATTACK_EPSILON, c2.PGD_STEPS, c2.PGD_ALPHA, c2.ATTACK_SEED)
    assert scr.SIGMAS == (0.05, 0.1, 0.2, 0.4) == scr.noise_robustness.SIGMAS
    assert scr.NOISE_SEED == scr.noise_robustness.NOISE_SEED


def readout(group: str, run: int, value: float) -> dict:
    return {"group": group, "set": scm.SETS[group], "run": run, "clean": 80.0 + value, "pgd20": value,
            "pgd20_clean": 80.0 + value, **{f"sigma_{s:g}": 70.0 + value for s in scr.SIGMAS},
            "gpu": "Tesla T4", "torch": "2.6.0", "mean_input_norm": 29.0994}


def test_readout_summary_mean_and_sd_per_set():
    rows = [readout(g, r, 10.0 * i + r) for i, g in enumerate(scm.GROUPS) for r in scm.RUNS]
    summary = scr.summarize(rows)
    assert summary["robust"]["pgd20"]["mean"] == pytest.approx(1.0)
    assert summary["robust"]["pgd20"]["sd"] == pytest.approx(1.0)
    assert summary["non_robust"]["clean"]["mean"] == pytest.approx(91.0)
    assert set(summary["robust"]) == {"clean", "pgd20", *[f"sigma_{s:g}" for s in scr.SIGMAS]}


def test_readout_report_needs_all_six(tmp_path):
    store = {scr.readout_path(g, r): readout(g, r, r) for g in scm.GROUPS for r in scm.RUNS}
    scr.write_report(FakeHub(store), tmp_path)
    assert len(json.loads((tmp_path / "set_c_readouts.json").read_text(encoding="utf-8"))["models"]) == 6
    del store[scr.readout_path("robust", 2)]
    with pytest.raises(ValueError, match="robust run 2"):
        scr.write_report(FakeHub(store), tmp_path)


# --- the kernel -------------------------------------------------------------------------------------------------


def test_kernel_carries_every_file_the_scripts_read():
    needed = {"config.toml", "src/iuha/__init__.py", "src/iuha/measures/__init__.py", "src/iuha/measures/count.py",
              "src/iuha/measures/comparison.py", "src/iuha/measures/topk.py",
              "scripts/set_b/week4_c1/c1_measure.py", "scripts/set_b/week5_c1/noise_robustness.py",
              "scripts/set_c/week4_b4/runs_summary.json", "scripts/set_c/week5_b3/set_c_measure.py",
              "scripts/set_c/week5_b3/set_c_readouts.py"}
    assert set(kernel.SOURCES) == needed
    assert all((ROOT / p).exists() for p in kernel.SOURCES)


def test_kernel_script_embeds_the_files_byte_for_byte():
    script = kernel.render("0" * 40)
    tree = ast.parse(script)                               # it is valid Python; nothing runs
    scope = {node.targets[0].id: ast.literal_eval(node.value) for node in tree.body
             if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
             and node.targets[0].id in ("REPO_COMMIT", "FILES", "SHA256")}
    assert scope["REPO_COMMIT"] == "0" * 40
    for path in kernel.SOURCES:
        data = base64.b64decode(scope["FILES"][path])
        assert data == (ROOT / path).read_bytes()
        assert scope["SHA256"][path] == hashlib.sha256(data).hexdigest()


def test_kernel_runs_norms_then_readouts_then_each_set_on_its_own_gpu():
    script = kernel.render("0" * 40).split("\ndef main")[1]
    assert script.index('"--norms"') < script.index("set_c_readouts.py") < script.index("run_chain")
    assert kernel.CHAINS == {0: ["robust"], 1: ["non_robust"]}


# --- the outcomes -----------------------------------------------------------------------------------------------

sco = load("set_c_outcomes", "set_c", "week5_b3", "set_c_outcomes.py")
decision = sco.decision
NOISE = (-0.01, 0.0, 0.01)


def value_rows(robust: dict, non_robust: dict) -> list[dict]:
    """CSV rows (strings, as csv.DictReader gives them): {column: {condition: level}} per group, plus seed noise."""
    rows = []
    for group, levels in (("robust", robust), ("non_robust", non_robust)):
        for run in range(3):
            for cond in ("raw", "rescale", "standardize"):
                row = {"group": group, "run": str(run), "condition": cond}
                for column, by_condition in levels.items():
                    level = by_condition.get(cond)
                    row[column] = "" if level is None else repr(level * (1 + NOISE[run]))
                rows.append(row)
    return rows


def levels(count, topk16) -> dict:
    """Column levels: `count` is (raw, rescale), `topk16` (standardize, rescale)."""
    topk = {"standardize": topk16[0], "rescale": topk16[1]}
    return {"count": {"raw": count[0], "rescale": count[1], "standardize": 3 * count[0]},
            "comparison": {"raw": 200.0, "rescale": 200.0, "standardize": 300.0},
            "topk_k8": {c: 2 * v for c, v in topk.items()}, "topk_k16": topk,
            "topk_k32": {c: v / 2 for c, v in topk.items()}}


NORMS = {"robust": [6.0, 6.1, 5.9], "non_robust": [5.0, 5.1, 4.9]}


def test_by_group_orders_by_run_and_needs_all_three():
    rows = value_rows(levels((60, 55), (0.02, 0.02)), levels((50, 50), (0.03, 0.03)))
    v = sco.by_group(list(reversed(rows)), "count", "raw")
    assert v["robust"] == pytest.approx([60 * 0.99, 60.0, 60 * 1.01])
    with pytest.raises(ValueError, match="topk_k16 in raw"):
        sco.by_group(rows, "topk_k16", "raw")
    with pytest.raises(ValueError, match="robust group needs runs"):
        sco.by_group([r for r in rows if not (r["group"] == "robust" and r["run"] == "1")], "count", "raw")


def test_rule_is_decision_pys_set_c_outcome():
    rows = value_rows(levels((60, 55), (0.02, 0.02)), levels((50, 50), (0.03, 0.03)))
    result = sco.rule(rows, NORMS)
    count = decision.set_c_outcome("count", sco.by_group(rows, "count", "raw"),
                                   sco.by_group(rows, "count", "rescale"), NORMS, NORMS)
    assert result["count"]["r_p"] == pytest.approx(sco.asdict(count.r_p))
    assert result["count"]["outcome"] is None
    assert result["count"]["norm_ratio"] == result["count"]["norm_ratio_adversarial"] == pytest.approx(1.2)
    topk = decision.set_c_outcome("topk", sco.by_group(rows, "topk_k16", "standardize"),
                                  sco.by_group(rows, "topk_k16", "rescale"), NORMS)
    assert result["topk"]["outcome"] == topk.outcome == decision.REMAINS
    assert result["topk"]["norm_ratio_adversarial"] is None
    assert (result["topk"]["p_condition"], result["topk"]["g_condition"]) == ("standardize", "rescale")


def test_rule_reports_the_uncovered_combination_with_its_values(monkeypatch):
    rows = value_rows(levels((60, 55), (0.02, 0.02)), levels((50, 50), (0.03, 0.03)))
    real = decision.set_c_outcome

    def raising(measure, *args):
        if measure == "topk":
            raise decision.UncoveredOutcome("uncovered")
        return real(measure, *args)

    monkeypatch.setattr(decision, "set_c_outcome", raising)
    result = sco.rule(rows, NORMS)["topk"]
    covered = real("topk", sco.by_group(rows, "topk_k16", "standardize"), sco.by_group(rows, "topk_k16", "rescale"),
                   NORMS)
    assert result["outcome"] == sco.UNCOVERED
    for name in ("r_p", "r_g", "delta"):
        assert result[name] == pytest.approx(sco.asdict(getattr(covered, name)), nan_ok=True)
    assert result["norm_ratio"] == pytest.approx(1.2)


def test_table_has_every_measure_and_condition_as_measured():
    rows = value_rows(levels((60, 55), (0.02, 0.025)), levels((50, 50), (0.03, 0.03)))
    table = sco.table(rows)
    assert [(t["measure"], t["condition"]) for t in table] == [
        (m, c) for m, conditions in sco.TABLE for c in conditions]
    raw = table[0]
    assert raw["robust_mean"] == pytest.approx(60.0) and raw["non_robust_mean"] == pytest.approx(50.0)
    assert raw["robust_minus_non_robust"]["estimate"] == pytest.approx(10.0)
    assert raw["robust_minus_non_robust"]["low"] < 10.0 < raw["robust_minus_non_robust"]["high"]


def test_outcomes_from_files(tmp_path):
    rows = value_rows(levels((60, 55), (0.02, 0.02)), levels((50, 50), (0.03, 0.03)))
    with (tmp_path / "set_c_values.csv").open("w", newline="", encoding="utf-8") as f:
        w = scm.csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    models = [{"group": g, "run": r, "mean_norm_clean": NORMS[g][r]} for g in NORMS for r in (2, 0, 1)]
    (tmp_path / "set_c_rescale.json").write_text(json.dumps({"models": models}), encoding="utf-8")
    result = sco.compute(tmp_path / "set_c_values.csv", tmp_path / "set_c_rescale.json")
    assert result["clean_norms"] == NORMS
    assert result["decision_py"]["same_as_merge"] is True
    text = sco.markdown(result)
    assert "| topk | standardize | rescale |" in text and "remains" in text
    assert "none (no published sign on set (c))" in text


# Interval ends go through the machine's floating-point sums and its t quantile, so two platforms can differ in the
# last bits (at most 5.7e-14 between macOS and Windows on November 15). The file prints four places; 1e-9 relative
# is far below anything reported and far above rounding.
RERUN_REL = 1e-9


def assert_same(mine, theirs, where: str = "") -> None:
    """Equal structure, keys, text, flags and whole numbers exactly; floating-point numbers within RERUN_REL."""
    assert type(mine) is type(theirs), where
    if isinstance(mine, dict):
        assert list(mine) == list(theirs), where
        for key in mine:
            assert_same(mine[key], theirs[key], f"{where}.{key}")
    elif isinstance(mine, list):
        assert len(mine) == len(theirs), where
        for i, (a, b) in enumerate(zip(mine, theirs, strict=True)):
            assert_same(a, b, f"{where}[{i}]")
    elif isinstance(mine, float):
        assert mine == pytest.approx(theirs, rel=RERUN_REL, abs=0.0, nan_ok=True), where
    else:
        assert mine == theirs, where


def test_assert_same_is_exact_except_for_floating_point_rounding():
    assert_same({"a": [1.0, "x", None, 3]}, {"a": [1.0 + 1e-13, "x", None, 3]})
    for other in ({"a": [1.0 + 1e-6, "x", None, 3]}, {"a": [1.0, "y", None, 3]}, {"a": [1.0, "x", None, 4]},
                  {"b": [1.0, "x", None, 3]}, {"a": [1.0, "x", None]}):
        with pytest.raises(AssertionError):
            assert_same({"a": [1.0, "x", None, 3]}, other)


def test_the_committed_outcomes_are_what_the_committed_values_give():
    here = ROOT / "scripts" / "set_c" / "week5_b3"
    committed = json.loads((here / "set_c_outcomes.json").read_text(encoding="utf-8"))
    again = json.loads(json.dumps(sco.compute(here / "set_c_values.csv", here / "set_c_rescale.json")))
    assert_same(again, committed)
    assert committed["rule"]["topk"]["outcome"] == decision.NOT_REPRODUCED
    assert committed["rule"]["count"]["outcome"] is None


def test_the_source_hash_ignores_crlf_line_endings():
    lf = b"import math\n\nX = 1\n"
    assert sco.source_sha256(lf.replace(b"\n", b"\r\n")) == sco.source_sha256(lf)
    assert sco.source_sha256(lf) != sco.source_sha256(lf + b"Y = 2\n")
    assert sco.decision_provenance()["same_as_merge"] is True


# --- the TopK fits' late decline ----------------------------------------------------------------------------------

scl = load("set_c_late_decline", "set_c", "week5_b3", "set_c_late_decline.py")


def test_rises_are_epochs_in_the_window_more_than_five_percent_above_the_one_before():
    losses = [1.0] * 40 + [1.0, 1.04, 1.0, 1.06, 1.0, 1.0, 1.0, 1.0, 1.0, 1.2]
    assert scl.rises(losses) == [44, 50]
    assert scl.rises([1.0] * 39 + [0.5] + [0.51] * 10) == []        # epoch 40's fall is outside the window


def test_late_decline_summary_by_group():
    fits = [{"group": g, "run": r, "condition": "standardize", "k": 16, "seed": s,
             "late_decline": base + 0.01 * i, "dead_at_last": dead, "rises": rise, "error": base}
            for g, base, dead, rise in (("robust", 0.08, 4, []), ("non_robust", 0.04, 1500, [50]))
            for r in scl.RUNS for i, s in enumerate((1001, 1002))]
    s = scl.summarize(fits, "standardize", 16)
    assert s["by_group"]["robust"]["mean"] == pytest.approx(0.085) and s["by_group"]["robust"]["fits"] == 6
    assert s["seed_spread"] == pytest.approx(0.01)
    assert s["robust_minus_non_robust"] == pytest.approx(0.04)
    assert s["difference_over_seed_spread"] == pytest.approx(4.0)
    assert s["by_group"]["non_robust"]["fits_with_a_rise"] == 6 and s["by_group"]["robust"]["fits_with_a_rise"] == 0
    assert s["by_group"]["non_robust"]["dead_at_last_mean"] == 1500
