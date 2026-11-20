"""scripts/set_b/week5_b2/b2_ncsa_late_decline.py: the late decline on the fits the five-run NCSA baseline reads."""

import importlib.util
import json

from iuha.config import ROOT

HERE = ROOT / "scripts" / "set_b" / "week5_b2"
spec = importlib.util.spec_from_file_location("b2_ncsa_late_decline", HERE / "b2_ncsa_late_decline.py")
ncsa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ncsa)


def test_the_twenty_models_are_the_five_ncsa_and_the_fifteen_adversarial():
    assert len(ncsa.MODELS) == 20
    assert [m for m in ncsa.MODELS if m[1] == 0.0] == [("ncsa", 0.0, r) for r in range(5)]
    assert {m[0] for m in ncsa.MODELS if m[1] > 0} == {"adversarial"}


def test_p_reads_the_ncsa_models_own_fits_and_the_registered_fits_for_the_rest():
    assert ncsa.model_path("ncsa", 0.0, 3, "standardize") == \
        "week4_c1/ncsa_ref/ncsa/eps_0.0/run_3/layer4.1/topk_standardize.json"
    assert ncsa.model_path("adversarial", 0.03, 0, "standardize") == \
        "week4_c1/t4_ref/adversarial/eps_0.03/run_0/layer4.1/topk_standardize.json"


def test_g_reads_the_five_run_ncsa_rescale_for_every_model():
    for group, eps, run in ncsa.MODELS:
        assert ncsa.model_path(group, eps, run, "rescale") == \
            f"week4_c1/ncsax5_ref/{group}/eps_{eps}/run_{run}/layer4.1/topk_rescale.json"


def test_new_fits_are_the_ones_the_registered_check_did_not_read():
    new = [(m, c) for m in ncsa.MODELS for c in ncsa.CONDITIONS if ncsa.is_new(m[0], c)]
    assert len(new) == 25      # five standardized NCSA fits' files and all twenty rescaled ones
    assert not ncsa.is_new("adversarial", "standardize")


def test_committed_values_are_keyed_by_model_and_condition_from_the_file_each_fit_belongs_to():
    values = ncsa.committed_topk_values()
    assert len(values) == 40
    assert all((*m, c) in values for m in ncsa.MODELS for c in ncsa.CONDITIONS)


def test_the_committed_report_read_forty_files_without_a_problem():
    result = json.loads((HERE / "b2_ncsa_late_decline.json").read_text(encoding="utf-8"))
    assert len(result["files"]) == 40 and result["problems"] == []
    assert len(result["summaries"]) == len(ncsa.CONDITIONS) * len(ncsa.x2.KS)
    assert all(s["runs"] == [0, 1, 2, 3, 4] for s in result["summaries"])
    assert len(result["fits"]) == 40 * len(ncsa.x2.KS) * 2
