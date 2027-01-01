"""Check the saved synthetic GPU record against this draft without running training."""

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
        f"{name}.py": HERE / f"checks/{name}_13549704.py.txt"
        for name in ("arm", "smoke", "runtime", "kit_adapter")
    }
    files["upstream.json"] = HERE / "upstream.json"
    # JSON lines preserve the original spaces on blank lines in the kit header.
    submitted = json.loads((HERE / "checks/ckpt_train_13549704.py.json").read_bytes())
    hashes = {
        name: hashlib.sha256(lf(path)).hexdigest() for name, path in files.items()
    }
    hashes["ckpt_train.py"] = hashlib.sha256("".join(submitted).encode()).hexdigest()
    check(
        hashes == data["hashes"],
        "submitted sources",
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


def verify_weighted():
    raw = lf(HERE / "checks/13592142.json")
    check(
        hashlib.sha256(raw).hexdigest()
        == "39c507b5d7b849971e0de2c67b9b7d12b0384ac2808368acaf861257ec977b7d",
        "weighted record digest",
    )
    data = json.loads(raw)
    check(data["job"] == "13592142" and data["tf32"] is False, "weighted job or TF32")
    check(
        data["runtime"]
        == {
            "python": "3.12.7",
            "gpu": "Quadro RTX 6000",
            "torch": "2.6.0+cu124",
            "vision": "0.21.0+cu124",
        },
        "training runtime",
    )
    files = [
        HERE / name
        for name in (
            "arm.py",
            "smoke.py",
            "runtime.py",
            "kit_adapter.py",
            "upstream.json",
        )
    ]
    files.append(HERE.parent / "week2_c5/ckpt_train.py")
    check(
        {p.name: hashlib.sha256(lf(p)).hexdigest() for p in files} == data["hashes"],
        "current training sources",
    )
    rows = data["records"]
    check(
        len(rows) == 4
        and {r["arm"] for r in rows}
        == {"gaussian", "bounded", "weight_decay", "double_clean"},
        "four modes",
    )
    for row in rows:
        noisy = row["arm"] in ("gaussian", "bounded")
        keys = ["monitor_clean", "monitor_pgd03"]
        if noisy:
            keys.insert(1, "monitor_noise")
        check(row["monitor_keys"] == keys, "weighted monitors")
        rms = row["rms"]
        check(row["resume_exact"] is True and len(rms) == 2, "weighted replay")
        check(
            all(math.isfinite(x) and (x > 0 if noisy else x == 0) for x in rms),
            "weighted RMS",
        )
        if row["arm"] == "bounded":
            check(max(rms) <= 0.03 * 0.33 + 1e-6, "size-matched bound")
    print("Verified job 13592142 and the six current source hashes offline.")


if __name__ == "__main__":
    verify()
    verify_weighted()
