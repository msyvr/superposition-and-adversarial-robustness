"""X6 saved-record replay only. No model or data access."""
import csv
import importlib.util
import io
import json
import shutil
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1] / "scripts/set_c/week10_x6"
spec = importlib.util.spec_from_file_location("x6_saved_replay", HERE / "replay.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_replay_leaves_other_readouts_alone():
    paths, previous = sys.path[:], sys.modules.get("readout")
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
    assert sys.path == paths
    assert sys.modules.get("readout") is previous


def test_table_and_pairing():
    text = module.replay()
    assert text == (HERE / "paired.csv").read_text(encoding="utf8")
    rows = list(csv.DictReader(io.StringIO(text)))
    assert len(rows) == 12
    for r in rows:
        for seed in ("1001", "1002"):
            delta = float(r[f"NCL_{seed}"]) - float(r[f"CL_{seed}"])
            assert delta == pytest.approx(float(r[f"delta_{seed}"]), abs=2e-10)
        assert float(r["NCL_mean"]) - float(r["CL_mean"]) == pytest.approx(
            float(r["mean_NCL_minus_CL"]), abs=2e-10
        )


@pytest.mark.parametrize("change", ["bytes", "missing", "report", "reference", "pair", "runtime"])
def test_reject_corrupt_copy(tmp_path, change):
    folder = tmp_path / "copy"
    shutil.copytree(HERE, folder)
    record = folder / "records/NCL_raw_topk.json"
    if change == "bytes":
        record.write_bytes(record.read_bytes() + b" ")
    elif change == "missing":
        record.rename(record.with_suffix(".bak"))
    elif change == "report":
        p = folder / "summary.json"
        data = json.loads(p.read_bytes())
        data["rows"][0]["mean_delta"] *= -1
        p.write_text(json.dumps(data))
    else:
        p = folder / "evidence.json"
        data = json.loads(p.read_bytes())
        if change == "reference":
            data["CL_reference_mean_norm"] *= 2
        if change == "pair":
            data["pair"]["CL"] = data["pair"]["NCL"]
        if change == "runtime":
            data["extraction"]["TF32"] = True
        p.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        module.replay(folder)


@pytest.mark.parametrize("field", [
    "original_manifest", "revised_manifest_entries", "original_review_packet_sha256",
    "revised_entries_sha256", "pipeline_commit", "runtime_check",
])
def test_reject_changed_provenance(tmp_path, field):
    rev = json.loads((HERE / "x6_revision.json").read_bytes())
    if field == "runtime_check":
        rev[field]["sha256"] = "0" * 64
    elif field == "pipeline_commit":
        rev[field] = "0" * 40
    else:
        rev[field][next(iter(rev[field]))] = "0" * 64
    (tmp_path / "x6_revision.json").write_bytes(json.dumps(rev).encode())
    with pytest.raises(ValueError):
        module.verify_revision(tmp_path, json.loads((HERE / "evidence.json").read_bytes()))

def test_training_loss_table():
    source = importlib.util.spec_from_file_location("x6_training_loss", HERE / "training_loss.py")
    diagnostic = importlib.util.module_from_spec(source)
    source.loader.exec_module(diagnostic)
    table = diagnostic.loss_table(HERE)
    assert table in (HERE / "diagnostics.md").read_text(encoding="utf-8")
    assert len(table.splitlines()) == 11
    assert "| standardize | 50 | 0.18832 | 0.28578 | +0.09745 | 1.5175 |" in table
