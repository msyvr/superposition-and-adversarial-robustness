"""scripts/set_b/week4_b2/b2_recheck.py: the count's adversarial-input norm ratio on every route, and the check that
every number in C4's file is reached by the recheck."""

import importlib.util
import json

import pytest

from iuha import decision
from iuha.config import ROOT

spec = importlib.util.spec_from_file_location(
    "b2_recheck", ROOT / "scripts" / "set_b" / "week4_b2" / "b2_recheck.py")
b2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b2)

EPS = [0.0, 0.0, 0.0, 0.03, 0.03, 0.03]
ADVERSARIAL = [5.0, 5.0, 5.0, 6.0, 6.3, 6.0]


def inputs() -> dict:
    return {"models": [("t4", e, r) for e, r in zip(EPS, (0, 1, 2, 0, 1, 2))], "epsilons": EPS,
            "p_values": [10.0, 10.2, 9.8, 13.0, 13.4, 12.9], "g_values": [10.0, 10.1, 9.9, 12.0, 12.3, 11.8],
            "clean_norms": [5.0, 5.1, 4.9, 6.2, 6.0, 6.1], "adversarial_norms": ADVERSARIAL}


def test_the_count_carries_its_adversarial_norm_ratio_on_routes_a_b_and_c():
    want = decision.norm_ratio(ADVERSARIAL, EPS)
    for got in (b2.through_decision(inputs(), "count"), b2.independent(inputs(), "count")):
        assert got["norm_ratio_adversarial"] == pytest.approx(want, rel=1e-15)
        assert got["adversarial_mean_norms"] == ADVERSARIAL


def test_the_topk_error_has_no_adversarial_norm_ratio():
    assert "norm_ratio_adversarial" not in b2.through_decision(inputs(), "topk")
    assert "norm_ratio_adversarial" not in b2.independent(inputs(), "topk")


def test_a_number_in_c4s_file_that_no_route_reaches_is_reported():
    expected = {"norm_ratio": 1.2, "norm_ratio_adversarial": 1.1, "adversarial_mean_norms": [5.0, 6.0],
                "r_p": {"estimate": 1.0, "df": 10}, "status": "computed"}
    got = {"norm_ratio": 1.2, "r_p": {"estimate": 1.0, "df": 10}}
    assert b2.unreached(expected, got) == ["adversarial_mean_norms", "norm_ratio_adversarial"]


def test_text_and_empty_fields_need_no_route():
    assert b2.unreached({"measure": "count", "share": None, "pending": "not yet posted"}, {}) == []


def test_an_unreached_number_fails_the_recheck():
    routes = {route: dict.fromkeys(b2.PER_MODEL, 0.0) for route in ("A", "B", "C")}
    body = {"routes": routes, "models_match": True, "clean_norms": {"A": 0.0, "B": 0.0},
            "csv_normalized_vs_file": 0.0, "unreached": ["norm_ratio_adversarial"]}
    provenance = {"same_as_merge": True, "working_tree_clean": True}
    result = b2.verdicts({"count": body}, [], provenance, decision.LEVEL)
    assert result["checks"]["count.every_number_reached"] is False
    assert not result["agree"]


# --- the four versions (week 5 B2: the NCSA baseline and the five-run primary) --------------------------------------

P_FILE = b2.Source("p.csv", "abc", "t4")
G_FILE = b2.Source("g.csv", "abc", "t4x5")
VERSION = b2.Version("test", "a test", 5, "abc", "values.csv", "primary.json",
                     (("t4", P_FILE), ("adversarial", P_FILE)), G_FILE, "t4", P_FILE)


def c1_row(reference, group, eps, run, condition, count, topk="", norm=5.0, reference_norm=5.0) -> dict:
    fits = "" if count == "" else " / ".join(f"{count + d:.4f}" for d in (-1.0, 1.0, -2.0, 2.0))
    return {"reference": reference, "group": group, "epsilon": str(eps), "run": str(run), "stage": b2.STAGE,
            "condition": condition, "count": str(count), "count_clean": str(count), "count_adversarial": str(count),
            "fit_counts": fits, "topk_k16": str(topk), "mean_norm_clean": str(norm),
            "mean_norm_adversarial": str(norm + 1), "reference_norm_clean": str(reference_norm),
            "scale_clean": str(reference_norm / norm)}


def two_files(g_norm_shift: float = 0.0) -> dict:
    """P's file (raw and standardize, reference t4, with an NCSA row to be ignored) and G's file (rescale, t4x5)."""
    models = [("t4", 0.0, 0, 4.0), ("t4", 0.0, 1, 6.0), ("adversarial", 0.03, 0, 7.0), ("adversarial", 0.03, 1, 8.0)]
    p_rows = [c1_row("t4", g, e, r, cond, 50.0 + r + 100 * e, 0.02 + e, norm)
              for g, e, r, norm in models for cond in ("raw", "standardize")]
    p_rows.append(c1_row("t4", "ncsa", 0.0, 0, "raw", 999.0, 9.0, 99.0))
    g_rows = [c1_row("t4x5", g, e, r, "rescale", 40.0 + r + 100 * e, 0.01 + e, norm + g_norm_shift)
              for g, e, r, norm in models]
    return {P_FILE: p_rows, G_FILE: g_rows}


def test_every_version_names_committed_files_and_its_reference_group():
    assert list(b2.VERSIONS) == ["t4_ref", "ncsa_ref", "ncsa_ref_same_run", "t4x5_ref", "ncsax5_ref"]
    for version in b2.VERSIONS.values():
        assert version.reference_group in version.groups()
        named = [(version.c4_ref, version.c4_values), (version.c4_ref, version.c4_primary),
                 *((source.ref, source.path) for source in version.sources())]
        for ref, path in named:         # read through git: a version may pin a pull request's head, not yet on main
            assert b2.git("cat-file", "-t", f"{ref}:{path}").decode().strip() == "blob"
    registered, same_run = b2.VERSIONS["ncsa_ref"], b2.VERSIONS["ncsa_ref_same_run"]
    assert dict(registered.p_sources)["adversarial"].reference == "t4"      # the registered run's P values
    assert dict(same_run.p_sources)["adversarial"].reference == "ncsa"
    five = b2.VERSIONS["t4x5_ref"]
    assert five.g_source.reference == "t4x5" and five.reference_source.reference == "t4"


def test_the_five_run_ncsa_baseline_takes_p_from_the_registered_and_own_fits_and_g_from_its_rescale():
    ncsa5 = b2.VERSIONS["ncsax5_ref"]
    p = dict(ncsa5.p_sources)
    assert p["adversarial"] == dict(b2.VERSIONS["t4x5_ref"].p_sources)["adversarial"]   # the registered P values
    assert p["ncsa"].reference == "ncsa" and ncsa5.g_source.reference == "ncsax5"
    assert ncsa5.reference_group == "ncsa" and ncsa5.reference_source == p["ncsa"]


def test_route_b_takes_p_from_its_groups_file_and_g_and_norms_from_the_g_file():
    got = b2.inputs_from_c1(two_files(), VERSION, "count")
    assert got["models"] == [("t4", 0.0, 0), ("t4", 0.0, 1), ("adversarial", 0.03, 0), ("adversarial", 0.03, 1)]
    assert got["p_values"] == [50.0, 51.0, 53.0, 54.0] and got["g_values"] == [40.0, 41.0, 43.0, 44.0]
    assert got["clean_norms"] == [4.0, 6.0, 7.0, 8.0] and got["adversarial_norms"] == [5.0, 7.0, 8.0, 9.0]
    topk = b2.inputs_from_c1(two_files(), VERSION, "topk")
    assert topk["p_values"] == pytest.approx([0.02, 0.02, 0.05, 0.05])
    assert topk["g_values"] == pytest.approx([0.01, 0.01, 0.04, 0.04])


def test_the_reference_group_comes_first_as_in_cs_file():
    version = b2.Version("test", "a test", 4, "abc", "values.csv", "primary.json",
                         (("ncsa", P_FILE), ("adversarial", P_FILE)), P_FILE, "ncsa", P_FILE)
    rows = [c1_row("t4", g, e, 0, cond, 50.0) for g, e in (("adversarial", 0.01), ("ncsa", 0.0))
            for cond in ("raw", "rescale")]
    assert [m[0] for m in b2.inputs_from_c1({P_FILE: rows}, version, "count")["models"]] == ["ncsa", "adversarial"]


def test_consistency_reads_the_reference_from_the_named_file_and_skips_rows_without_a_count():
    files = two_files()
    files[G_FILE].append(c1_row("t4x5", "t4", 0.0, 2, "standardize", "", 0.02))    # a condition that run did not fit
    checks = b2.c1_consistency(files, VERSION)
    assert all(c["difference"] <= c["limit"] for c in checks)
    assert not any("ncsa" in c["row"] for c in checks)
    kinds = {c["check"] for c in checks}
    assert "the P run's and the G run's clean norms agree" not in kinds     # P has no rescale rows to pair here
    assert sum(c["check"].startswith("reference norm") for c in checks) == 5         # every G row that states one


def test_a_reference_that_is_not_the_named_files_mean_fails():
    files = two_files()
    for row in files[P_FILE]:
        if row["group"] == "t4":
            row["mean_norm_clean"] = str(float(row["mean_norm_clean"]) + 0.5)
    failed = [c for c in b2.c1_consistency(files, VERSION) if c["difference"] > c["limit"]]
    assert failed and all(c["check"].startswith("reference norm") for c in failed)


def test_the_two_runs_norms_are_compared_where_both_hold_a_row():
    files = two_files(g_norm_shift=1e-3)
    files[P_FILE] += [c1_row("t4", g, e, r, "rescale", 50.0, 0.02, norm)
                      for g, e, r, norm in (("t4", 0.0, 0, 4.0), ("adversarial", 0.03, 1, 8.0))]
    remeasured = [c for c in b2.c1_consistency(files, VERSION) if c["check"].startswith("the P run's")]
    assert len(remeasured) == 2 and all(c["difference"] > c["limit"] for c in remeasured)


@pytest.mark.parametrize("name", list(b2.VERSIONS))
def test_the_committed_report_is_what_a_rerun_writes(name, tmp_path):
    assert b2.run(b2.VERSIONS[name], tmp_path) is True
    committed = ROOT / "scripts" / "set_b" / "week4_b2" / f"b2_recheck_{name}.json"
    mine, theirs = (json.loads(p.read_text(encoding="utf-8"))
                    for p in (tmp_path / f"b2_recheck_{name}.json", committed))
    for result in (mine, theirs):
        result["decision_py"].pop("head_commit")        # the checkout's HEAD moves; the blob does not
    assert mine == theirs
