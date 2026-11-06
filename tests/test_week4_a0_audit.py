"""Check segment boundaries, absent replay evidence and metric comparisons."""

import importlib.util
import json
from pathlib import Path

PATH = Path(__file__).resolve().parents[1] / "scripts/set_b/week4_a0/audit.py"
SPEC = importlib.util.spec_from_file_location("execution_audit", PATH)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def metadata():
    return {"gpu": "Quadro RTX 6000", "torch": "2.6.0+cu124",
            "repo_commit": audit.PIN, "allow_tf32": False, "training_seed": 42}


def epoch(number, seconds=177, loss=0.2):
    return (f"Epoch {number:03d}/200 | train loss {loss:.4f} | val loss 0.6000"
            f" | val acc  80.00% | lr 1e-01 | clean acc (1000)  79.00%"
            f" | PGD acc (1000)  30.00% | {seconds} s")


def test_replayed_epoch_compares_metrics_and_separates_timing():
    start = "run: " + json.dumps(metadata())
    log = "\n".join([start, epoch(30), epoch(31), start,
                     "Resumed from /scratch/ckpt_epoch030.pt: 30/200 epochs done",
                     epoch(31, seconds=180)])
    segments, checks = audit.build({"0.03:0": log}, [])
    assert len(segments) == 2
    assert segments[1]["first_logged_epoch"] == 31
    assert checks[0]["first_repeated_epoch"] == 31
    assert checks[0]["scientific_fields_equal_at_logged_precision"]
    assert checks[0]["differences"]["seconds"] == 3


def test_no_prior_completed_epoch_is_not_a_passing_resume_check():
    start = "run: " + json.dumps(metadata())
    log = "\n".join([start, epoch(30), start,
                     "Resumed from /scratch/ckpt_epoch030.pt: 30/200 epochs done", epoch(31)])
    _, checks = audit.build({"0.03:0": log}, [])
    assert checks[0]["status"] == "no_completed_repeated_epoch_available"
    assert "scientific_fields_equal_at_logged_precision" not in checks[0]


def test_mismatched_commit_and_repeated_loss_are_retained():
    info = metadata()
    start = "run: " + json.dumps(info)
    info["repo_commit"] = "unexpected"
    log = "\n".join([start, epoch(31), "run: " + json.dumps(info),
                     "Resumed from /scratch/ckpt_epoch030.pt: 30/200 epochs done",
                     epoch(31, loss=0.3)])
    segments, checks = audit.build({"0.03:0": log}, [])
    assert not segments[1]["metadata_matches_launch"]
    assert not checks[0]["scientific_fields_equal_at_logged_precision"]
    assert checks[0]["differences"]["train_loss"] > 0
