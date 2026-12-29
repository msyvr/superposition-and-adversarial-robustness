"""Check the saved synthetic GPU record against this draft without running training."""

import ast
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECORD = "424a07b6b91a9ad641ee892c36ffadb3fc20632e6580f2aed716fc4a94ad20ab"


def check(ok, field):
    if not ok:
        raise ValueError(f"GPU record mismatch: {field}")


def lf(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


def definitions(source):
    return {
        node.name: ast.dump(node)
        for node in ast.parse(source).body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
    }


def verify():
    raw = lf(HERE / "checks/13549704.json")
    check(hashlib.sha256(raw).hexdigest() == RECORD, "saved JSON digest")
    data = json.loads(raw)
    check(data["job"] == "13549704" and data["tf32"] is False, "job or TF32")
    check(
        data["runtime"]
        == {
            "python": "3.12.7",
            "gpu": "NVIDIA A100 80GB PCIe",
            "torch": "2.6.0+cu124",
            "vision": "0.21.0+cu124",
        },
        "runtime",
    )
    files = {
        name: HERE / name
        for name in ("smoke.py", "runtime.py", "kit_adapter.py", "upstream.json")
    }
    files["ckpt_train.py"] = HERE.parent / "week2_c5/ckpt_train.py"
    files["runtime.py"] = HERE / "checks/runtime_13549704.py.txt"
    files["arm.py"] = HERE / "checks/arm_13549704.py.txt"
    check(
        {name: hashlib.sha256(lf(path)).hexdigest() for name, path in files.items()}
        == data["hashes"],
        "submitted sources",
    )
    before = definitions(lf(files["arm.py"]))
    current = definitions(lf(HERE / "arm.py"))
    check(before.keys() == current.keys(), "definition names")
    check(
        {key for key in before if before[key] != current[key]}
        == {"decide", "planned_runs"},
        "changes to top-level classes and functions",
    )
    rows = data["records"]
    check(
        len(rows) == 3
        and {row["arm"] for row in rows} == {"bounded", "gaussian", "weight_decay"},
        "arm identities",
    )
    for row in rows:
        clean = row["arm"] == "weight_decay"
        expected = ["monitor_clean", "monitor_pgd03"]
        if not clean:
            expected.insert(1, "monitor_noise")
        check(row["monitor_keys"] == expected, "monitors")
        check(row["resume_exact"] is True and len(row["rms"]) == 2, "resume or epochs")
        check(
            all(math.isfinite(x) and (x == 0 if clean else x > 0) for x in row["rms"]),
            "RMS",
        )
        print(row["arm"], *row["rms"])
    print("Verified job 13549704 against the submitted sources. No GPU run performed.")


if __name__ == "__main__":
    verify()
