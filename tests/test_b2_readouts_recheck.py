"""scripts/set_b/week5_b2_readouts/b2_readouts_recheck.py: sets (a) and (b)'s robustness readouts, rechecked."""

import copy
import importlib.util
import json

import pytest

from iuha.config import ROOT

spec = importlib.util.spec_from_file_location(
    "b2_readouts_recheck", ROOT / "scripts" / "set_b" / "week5_b2_readouts" / "b2_readouts_recheck.py")
rr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rr)

COLUMNS_B = (*rr.NOISE_COLUMNS, "pgd20_week4_c2")
COLUMNS_A = (*rr.NOISE_COLUMNS, "pgd20")


def set_b() -> tuple[dict, str, str, dict]:
    """Twelve models whose accuracies are whole images out of 10,000, with matching CSV, tables and C2 file."""
    models = [{"group": "t4" if e == 0 else "adversarial", "epsilon": e, "run": r,
               **{c: round(50 + 1000 * e + r + i + 0.07, 2) for i, c in enumerate(COLUMNS_B)}}
              for e in (0.0, 0.01, 0.02, 0.03) for r in (0, 1, 2)]
    summary = {"images": 10000, "mean_input_norm": 29.0, "noise_norms": {s: float(s) * 29.0 for s in rr.SIGMAS},
               "models": models}
    header = ",".join(("group", "epsilon", "run", *COLUMNS_B))
    csv_text = "\n".join([header] + [",".join(str(m[k]) for k in ("group", "epsilon", "run", *COLUMNS_B))
                                     for m in models])
    rows = [f"| {m['group']} | {m['epsilon']:g} | {m['run']} | " + " | ".join(f"{m[c]:.2f}" for c in COLUMNS_B)
            + " |" for m in models]
    means = [f"| {e:g} | " + " | ".join(
        f"{sum(m[c] for m in models if m['epsilon'] == e) / 3:.2f}" for c in COLUMNS_B) + " |"
        for e in (0.0, 0.01, 0.02, 0.03)]
    md = "\n".join(["| group | epsilon | run | clean |", "| --- | --- |", *rows, "", "| epsilon | clean |", *means])
    c2 = {"models": [{"training_epsilon": m["epsilon"], "run": m["run"], "clean_accuracy": m["clean"],
                      "pgd20_accuracy": m["pgd20_week4_c2"]} for m in models]}
    return summary, csv_text, md, c2


def set_a() -> tuple[dict, str, str, dict]:
    models = [{"l2_epsilon": e, **{c: round(70 - 3 * e + i + 0.03, 2) for i, c in enumerate(COLUMNS_A)}}
              for e in (0, 1, 3, 5)]
    summary = {"images": 10000, "mean_input_norm": 195.8, "noise_norms": {s: float(s) * 195.8 for s in rr.SIGMAS},
               "pgd": {"epsilon": 5.0, "steps": 20, "step_size": 0.625}, "models": models}
    csv_text = "\n".join([",".join(("l2_epsilon", *COLUMNS_A))]
                         + [",".join(str(m[k]) for k in ("l2_epsilon", *COLUMNS_A)) for m in models])
    md = "\n".join(f"| {m['l2_epsilon']} | " + " | ".join(f"{m[c]:.2f}" for c in COLUMNS_A) + " |" for m in models)
    c6 = {"epsilons": [0, 1, 3, 5], "top1_accuracy": [m["clean"] for m in models]}
    return summary, csv_text, md, c6


def failed(checks: list[dict]) -> list[str]:
    return [c["check"] for c in checks if not c["ok"]]


def test_table_rows_skip_headers_and_rules():
    md = "| a | b |\n| --- | --- |\n| t4 | 0 | 1.50 |\ntext\n| 0.01 | 2.25 |"
    assert rr.table_rows(md) == [["t4", "0", "1.50"], ["0.01", "2.25"]]
    assert rr.printed(rr.table_rows(md), ("t4", "0"), 1) == [1.5]
    assert rr.printed(rr.table_rows(md), ("t4", "1"), 1) is None


def test_consistent_set_b_files_pass():
    summary, csv_text, md, c2 = set_b()
    checks = rr.set_b_checks(summary, csv_text, md, md, c2)
    assert failed(checks) == [] and len(checks) == 15


def test_a_set_b_mean_that_is_not_the_three_runs_mean_fails():
    summary, csv_text, md, c2 = set_b()
    wrong = copy.deepcopy(summary)
    wrong["models"][3]["sigma_0.2"] += 3.0          # ε = 0.01, run 0: the CSV, the tables and the mean now disagree
    names = failed(rr.set_b_checks(wrong, csv_text, md, md, c2))
    assert "set (b): the CSV holds the JSON's numbers" in names
    assert "set (b): the .md's mean at ε = 0.01 is the three runs' mean" in names
    assert "set (b): the .md's mean at ε = 0.02 is the three runs' mean" not in names


def test_a_set_b_number_that_differs_from_c2_fails():
    summary, csv_text, md, c2 = set_b()
    c2["models"][0]["pgd20_accuracy"] += 1.0
    c2["models"][1]["clean_accuracy"] += 1.0
    assert failed(rr.set_b_checks(summary, csv_text, md, md, c2)) == [
        "set (b): clean accuracy equals week 4 C2's", "set (b): the PGD-20 column is week 4 C2's"]


def test_an_accuracy_that_is_not_a_whole_number_of_images_fails():
    assert rr.whole_images([88.57, 0.0, 100.0], 10000)
    assert not rr.whole_images([88.575], 10000)


def test_a_noise_norm_that_is_not_sigma_times_the_mean_norm_fails():
    summary = set_b()[0]
    assert rr.noise_norms_ok(summary)
    summary["noise_norms"]["0.2"] *= 1.001
    assert not rr.noise_norms_ok(summary)


def test_consistent_set_a_files_pass_and_a_changed_clean_accuracy_fails():
    summary, csv_text, md, c6 = set_a()
    assert failed(rr.set_a_checks(summary, csv_text, md, md, c6)) == []
    c6["top1_accuracy"][2] -= 0.5
    assert failed(rr.set_a_checks(summary, csv_text, md, md, c6)) == [
        "set (a): clean accuracy equals week 3 C6's top-1"]


def test_a_set_a_table_missing_a_model_fails():
    summary, csv_text, md, c6 = set_a()
    short = "\n".join(md.splitlines()[:-1])
    assert failed(rr.set_a_checks(summary, csv_text, short, md, c6)) == [
        "set (a): the .md prints every model's numbers"]


def test_the_committed_report_agrees_and_is_what_a_rerun_gives():
    committed = json.loads((rr.HERE / "b2_readouts_recheck.json").read_text(encoding="utf-8"))
    assert committed["agree"] is True and len(committed["checks"]) == 23
    assert {i["commit"] for i in committed["inputs"]} == {rr.C1_REF, rr.C3_REF, rr.MAIN_REF}
    text, identity = rr.git_file(rr.C1_REF, rr.SET_B + "noise_accuracy.json")
    assert identity in committed["inputs"] and json.loads(text)["images"] == 10000
