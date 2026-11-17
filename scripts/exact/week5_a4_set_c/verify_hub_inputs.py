"""Check the pinned set(c) Hub snapshots against PR75's CSV."""

import argparse
import csv
import hashlib
import io
import json
import math
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repo", type=Path, default=HERE.parents[2])
args = parser.parse_args()
pin = "d4d7bbe948d57116b545f0fb3517c1c02c441d0a"
raw = subprocess.check_output(
    [
        "git",
        "-C",
        str(args.repo),
        "show",
        f"{pin}:scripts/set_c/week5_b3/set_c_values.csv",
    ]
)
rows = list(csv.DictReader(io.StringIO(raw.decode())))
manifest = json.loads((HERE / "hub_verification.json").read_text())
for record in manifest["records"]:
    p = (
        HERE
        / "inputs/hub_records"
        / Path(record["path"]).relative_to("set_c/week5_b3/measures")
    )
    assert (
        hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        == record["sha256"]
    ), str(p)
for row in rows:
    prefix = (
        HERE / "inputs/hub_records" / row["group"] / f"run_{row['run']}" / "layer4.1"
    )
    d = json.loads((prefix / f"count_{row['condition']}.json").read_text())
    assert d["adversarial_equals_clean"] and d["epsilon"] == 0
    assert d["seeds"] == [1001, 1002, 1003, 1004] and d["gpu"] == "Tesla T4"
    assert d["allow_tf32_matmul"] is False and d["allow_tf32_cudnn"] is False
    assert math.isclose(d["count"], float(row["count"]), rel_tol=1e-12)
    assert math.isclose(sum(d["fit_counts"]) / 4, d["count"], rel_tol=1e-12)
    assert math.isclose(d["clean_mean"], float(row["count_clean"]), rel_tol=1e-12)
    assert math.isclose(
        d["adversarial_mean"], float(row["count_adversarial"]), rel_tol=1e-12
    )
    if row["condition"] != "raw":
        d = json.loads((prefix / f"topk_{row['condition']}.json").read_text())
        assert d["gpu"] == "Tesla T4" and d["seeds"] == [1001, 1002]
        assert d["allow_tf32_matmul"] is False and d["allow_tf32_cudnn"] is False
        assert {(f["k"], f["seed"]) for f in d["fits"]} == {
            (k, seed) for k in (8, 16, 32) for seed in (1001, 1002)
        }
        assert all(f["fit"]["epochs_run"] == 50 for f in d["fits"])
        for k in (8, 16, 32):
            assert math.isclose(
                d["error"][str(k)], float(row[f"topk_k{k}"]), rel_tol=1e-12
            )
            assert math.isclose(
                sum(f["error"] for f in d["fits"] if f["k"] == k) / 2,
                d["error"][str(k)],
                rel_tol=1e-12,
            )
print(
    "30 pinned Hub records match the CSV; hashes, zero-radius slot and count metadata check out."
)
