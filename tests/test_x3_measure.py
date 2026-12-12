"""Offline tests for scripts/x3/week8_b2/measure.py (week 8 B2): the expected results and the registered readings."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("x3_measure", ROOT / "scripts/x3/week8_b2/measure.py")
measure = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(measure)

M = {"inputs": ["source", "xhat", "double", "tight_frame", "drop"], "autoencoder_seeds": [1001, 1002],
     "conditions": ["raw", "rescale", "standardize"], "identity_lambda": 0.05, "check_seed": 1001,
     "check_count": 52.366096958810516}
KS = (8, 16, 32)


def test_result_names_per_input():
    names = measure.result_names(M)
    assert set(names) == set(M["inputs"])
    assert len(names["source"]) == 3 * 2 + 3                         # count per condition and seed; TopK per condition
    assert "count_raw_lambda0.05_seed1001.json" in names["xhat"] and len(names["xhat"]) == 11
    assert "topk_standardize.json" in names["drop"]


def _results(count_of, topk_of):
    """Synthetic results: count_of(input, cond, seed) and topk_of(input, cond, k, seed) give the values."""
    out = {}
    for name in M["inputs"]:
        files = {}
        for c in M["conditions"]:
            for s in M["autoencoder_seeds"]:
                files[f"count_{c}_seed{s}.json"] = {"count": count_of(name, c, s)}
            files[f"topk_{c}.json"] = {"fits": [{"k": k, "seed": s, "error": topk_of(name, c, k, s)}
                                                for k in KS for s in M["autoencoder_seeds"]]}
        out[name] = files
    for s in M["autoencoder_seeds"]:
        out["xhat"][f"count_raw_lambda0.05_seed{s}.json"] = {"count": 75.0 + s % 2}
    return out


def _as_registered(name, cond, seed):
    base = 52.366096958810516 if (name, cond, seed) == ("source", "raw", 1001) else 50.0 + seed % 3
    if name == "double":
        return base * 1.45 if cond == "raw" else base * 1.001
    return {"tight_frame": base - 4, "drop": base - 6}.get(name, base)


def test_readings_as_registered():
    res = _results(_as_registered, lambda n, c, k, s: {"tight_frame": 0.01, "drop": 0.012, "double": 0.0201}.get(n, 0.02))
    out = measure.readings(res, M, KS)
    assert out["pipeline_check"]["met"]
    primary = [r for r in out["readings"] if r["primary"]]
    assert len(primary) == 18 and all(r["reading"] == "met" for r in primary)
    assert len(out["readings"]) == 18 + 2 * 9                         # TopK also at k 8 and 32, as secondary
    assert out["identity"]["reading"] == "met"
    assert out["identity"]["doubled_mean"] == pytest.approx(sum(out["identity"]["doubled_raw_count"].values()) / 2)


def test_a_reading_against_its_expectation_is_reported_as_such():
    res = _results(lambda n, c, s: 60.0 if n == "tight_frame" else _as_registered(n, c, s), lambda *a: 0.02)
    out = measure.readings(res, M, KS)
    tf = [r for r in out["readings"] if r["input"] == "tight_frame" and r["measure"] == "count"]
    assert {r["reading"] for r in tf} == {"not met"}


def test_readings_are_withheld_when_the_pipeline_check_fails():
    res = _results(lambda n, c, s: 60.0 if n == "source" else 50.0, lambda *a: 0.02)
    out = measure.readings(res, M, KS)
    assert not out["pipeline_check"]["met"]
    assert out["readings"] is None and out["identity"] is None


def test_missing_results_are_named():
    res = _results(_as_registered, lambda *a: 0.02)
    del res["drop"]["topk_raw.json"]
    with pytest.raises(SystemExit, match="drop/topk_raw.json"):
        measure.check_complete(res, M)


def test_results_from_another_construction_are_named():
    res = _results(_as_registered, lambda *a: 0.02)
    for files in res.values():
        for result in files.values():
            result["construction_sha256"] = "a" * 64
    measure.check_construction(res, "a" * 64)
    res["drop"]["topk_raw.json"]["construction_sha256"] = "b" * 64       # measured on an earlier build
    del res["xhat"]["count_raw_seed1001.json"]["construction_sha256"]    # or not recorded at all
    with pytest.raises(SystemExit, match="drop/topk_raw.json") as stopped:
        measure.check_construction(res, "a" * 64)
    assert "xhat/count_raw_seed1001.json" in str(stopped.value)


def test_results_from_two_measure_versions_are_refused():
    res = _results(_as_registered, lambda *a: 0.02)
    for files in res.values():
        for name, result in files.items():
            result["version"] = "topk.py v2" if name.startswith("topk") else "count.py v2"
            result["commit"] = "c" * 40
    assert measure.provenance(res) == {"result_commits": ["c" * 40], "count_versions": ["count.py v2"],
                                       "topk_versions": ["topk.py v2"]}
    res["drop"]["count_raw_seed1002.json"]["commit"] = "d" * 40          # a rerun from a rebuilt kernel: recorded
    assert measure.provenance(res)["result_commits"] == ["c" * 40, "d" * 40]
    res["drop"]["topk_raw.json"]["version"] = "topk.py v3"               # another measure version: refused
    with pytest.raises(SystemExit, match="topk"):
        measure.provenance(res)


def test_missing_on_the_hub_names_every_missing_file():
    names = measure.result_names(M)
    present = {name: set(files) for name, files in names.items()}
    present["drop"].discard("topk_raw.json")
    present["xhat"].discard("count_raw_lambda0.05_seed1002.json")
    assert measure.missing_results(M, lambda name, files: present[name]) == [
        "xhat/count_raw_lambda0.05_seed1002.json", "drop/topk_raw.json"]
    assert measure.missing_results(M, lambda name, files: set(files)) == []


def test_only_the_registered_gpu_measures():
    measure.check_gpu("Tesla T4", "Tesla T4")
    for other in ("Tesla P100-PCIE-16GB", None):                         # another GPU type, or the CPU
        with pytest.raises(SystemExit, match="Tesla T4"):
            measure.check_gpu(other, "Tesla T4")


def test_values_table_has_a_row_per_fit():
    res = _results(_as_registered, lambda *a: 0.02)
    rows = measure.values_table(res, M, KS)
    assert len(rows) == 5 * 3 * 2 + 5 * 3 * 3 * 2 + 2                  # counts, TopK fits, the half-penalty counts
    assert {"input", "measure", "condition", "seed", "k", "lambda", "value"} <= set(rows[0])


def test_the_registration_guard(tmp_path):
    doc = tmp_path / "prereg.md"
    heading = "### December 5, 2026: X3's expected readings (week 8 B1; B, Mahesh; proposed for review; revised December 8)\n"
    doc.write_text(heading + "\n**Revised December 8, 2026,** after Monica's and Indranil's reviews.\n")
    measure.require_registration(doc)
    doc.write_text("no such section\n")
    with pytest.raises(SystemExit, match="registered"):
        measure.require_registration(doc)
    doc.write_text("### December 5, 2026: X3's expected readings (week 8 B1; B, Mahesh; proposed for review)\n")
    with pytest.raises(SystemExit, match="December 8"):                # the section as it stood before its revision
        measure.require_registration(doc)


def test_fit_reads_each_result_name(monkeypatch):
    from iuha.measures import count, topk
    calls = []
    monkeypatch.setattr(count, "measure_count",
                        lambda acts, seed, cond, ref, cfg=None, device=None: calls.append(
                            ("count", seed, cond, ref, cfg.l1_lambda)) or {"count": 1.0})
    monkeypatch.setattr(topk, "model_topk",
                        lambda acts, seeds, ks, cond, ref, device=None: calls.append(
                            ("topk", tuple(seeds), tuple(ks), cond, ref)) or {"fits": []})
    measure.fit("xhat", "count_rescale_seed1002.json", None, M, 5.0, "cpu")
    measure.fit("xhat", "count_raw_lambda0.05_seed1001.json", None, M, 5.0, "cpu")
    measure.fit("drop", "topk_standardize.json", None, M, 5.0, "cpu")
    measure.fit("drop", "topk_rescale.json", None, M, 5.0, "cpu")
    assert calls == [("count", 1002, "rescale", 5.0, 0.1), ("count", 1001, "raw", None, 0.05),
                     ("topk", (1001, 1002), topk.K_VALUES, "standardize", None),
                     ("topk", (1001, 1002), topk.K_VALUES, "rescale", 5.0)]


def test_readings_markdown():
    res = _results(_as_registered, lambda n, c, k, s: {"tight_frame": 0.01, "drop": 0.012}.get(n, 0.02))
    text = measure.readings_markdown(measure.readings(res, M, KS))
    assert "Pipeline check" in text and "| tight_frame | count | raw |  | falls |" in text
    assert "32 (secondary)" in text and "identity" in text and "two-seed means" in text
    bad = _results(lambda n, c, s: 60.0 if n == "source" else 50.0, lambda *a: 0.02)
    assert "readings withheld" in measure.readings_markdown(measure.readings(bad, M, KS))
