"""Adapt committed B8 manifests and B7 inclusion without changing their values."""

import argparse
import hashlib
import json
from pathlib import Path

import run as measurement

from iuha.config import load

FIELDS = ("arm", "sparsity_index", "sparsity", "restart", "weights_sha256", "fpd", "code_mean_norm")
SNAPSHOT = "fbf6a73809eff6353174557bed00d04dcc36089e"
INCLUSION_SHA256 = "712fa9a7fef853d0831db6b5795bb669c085353678142867662eba3e9d3accd5"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--freeze-commit", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    freeze = measurement.freeze_gate(args.freeze_commit)
    cfg = load()["exact"]["week3_a2"]
    inclusion_path = args.source_dir / "inclusion.json"
    original = json.loads(inclusion_path.read_text(encoding="utf-8"))
    if sha(inclusion_path) != INCLUSION_SHA256:
        raise ValueError("B7 inclusion source differs from its independent verification")
    expected = {(i, j) for i in range(30) for j in range(1, 11)}
    if set(original["kept"]) | set(original["excluded"]) != set(range(30)):
        raise ValueError("B7 inclusion must cover the full grid")
    if set(original["kept"]) & set(original["excluded"]):
        raise ValueError("Conflicting B7 inclusion")
    inclusion = {
        "kept_sparsity_indices": original["kept"], "excluded_sparsity_indices": original["excluded"],
        "fixed_before_other_readouts": True,
        "evidence": "Mahesh B7 commit dd8b2bf and posted inclusion before other penalty readouts; "
                    f"source snapshot {SNAPSHOT}",
        "source_inclusion_sha256": sha(inclusion_path),
        "limitation": "Preserves the committed/reported timing; does not inspect private uncommitted activity.",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"freeze": freeze, "arms": [], "inclusion": inclusion}
    for arm in cfg["allowed_arms"]:
        path = args.source_dir / f"readouts_{arm}.json"
        source = json.loads(path.read_text(encoding="utf-8"))
        keys = [(row["sparsity_index"], row["restart"]) for row in source["models"]]
        if len(keys) != len(set(keys)) or set(keys) != expected:
            raise ValueError("Missing or duplicated model keys")
        rows = []
        for row in source["models"]:
            if row["arm"] != arm:
                raise ValueError("Incorrect arm metadata")
            filename = f"s{row['sparsity_index']:02d}_r{row['restart']:02d}.npz"
            measurement.checkpoint(args.checkpoint_root / arm / filename, row, cfg)
            rows.append({key: row[key] for key in FIELDS})
        adapted = {"source_snapshot": SNAPSHOT, "source_sha256": sha(path),
                   "source_generating_code": source["code"],
                   "settings": {"grid_points": 30, "restarts": 10}, "models": rows}
        (args.out / f"{arm}_manifest.json").write_text(json.dumps(adapted, indent=2) + "\n")
        report["arms"].append({"arm": arm, "models": len(rows), "source_sha256": sha(path),
                               "hash_metadata_dimensions_fpd_checks": "pass"})
    (args.out / "inclusion.json").write_text(json.dumps(inclusion, indent=2) + "\n")
    (args.out / "input_verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
