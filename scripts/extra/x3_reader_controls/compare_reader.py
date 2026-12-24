"""Compare both readers for CIFAR network 1, source 1003 with the saved panel.

Use only on output of the unchanged reader.py invocation documented in README.
Report all discrepancies even when a tolerance check fails.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def compare(result, reference):
    expected = {
        row["reader"]: row
        for row in reference["cifar10"]
        if (row["network"], row["source"]) == (1, 1003)
    }
    if sorted(expected) != [1001, 1002] or sorted(
        r["reader"] for r in result["readers"]
    ) != [1001, 1002]:
        raise ValueError("expected both reader seeds once")
    rows = []
    for measured in result["readers"]:
        seed = measured["reader"]
        saved = expected[seed]
        for field in ("B", "F", "R", "M", "P", "MM", "MR", "RM", "RR"):
            ref = saved[field] if len(field) == 1 else saved["head"][field]
            obs = measured[field] if len(field) == 1 else measured["head"][field]
            tol = 1e-7 if len(field) == 1 else 1e-9
            if not math.isfinite(obs):
                raise ValueError("nonfinite reading")
            rows.append(
                {
                    "reader": seed,
                    "field": field,
                    "saved": ref,
                    "rerun": obs,
                    "absolute_error": abs(obs - ref),
                    "exact": obs == ref,
                    "within_tolerance": abs(obs - ref) <= tol,
                }
            )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    b = (HERE / "readings.json").read_bytes().replace(b"\r\n", b"\n")
    if (
        hashlib.sha256(b).hexdigest()
        != "5fa77714c84661bb0ef35a039f7935bac16985d608e119ba7df193814becb0eb"
    ):
        raise ValueError("readings digest")
    raw = args.result.read_bytes()
    rows = compare(json.loads(raw), json.loads(b))
    ok = all(r["within_tolerance"] for r in rows)
    print(
        json.dumps(
            {
                "result_sha256": hashlib.sha256(raw).hexdigest(),
                "rows": rows,
                "exact": sum(r["exact"] for r in rows),
                "within_tolerance": ok,
            },
            indent=2,
            allow_nan=False,
        )
    )
    if not ok:
        raise SystemExit(1)
