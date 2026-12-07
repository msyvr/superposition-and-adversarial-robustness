"""Remove unregistered C5 direction labels, replaying only pinned saved results.

The November 6 review of PR41 requires slopes/intervals without outcome labels
for the count at earlier stages. No fit, network access, source-value change or primary
reclassification occurs. Historical numerical results remain byte-for-byte
the same JSON values after an independent CSV-to-slope check.
"""
import argparse
import csv
import importlib.util
import io
import json
import math
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
SOURCE_COMMIT = "34773f84c0f1032593dc360cc8dcc46664be9475"
STAGES = ("relu", "layer1.1", "layer2.1", "layer3.1")
spec = importlib.util.spec_from_file_location("c4_secondary_reporting", ROOT / "scripts/set_b/week4_c4/c4_primary.py")
c4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c4)


def historical(path):
    return subprocess.check_output(["git", "show", f"{SOURCE_COMMIT}:{path}"], cwd=ROOT).decode("utf-8")


def replay(stage):
    stem = f"scripts/set_b/week4_c5/c5_primary_{stage}_t4_ref"
    report = json.loads(historical(stem + ".json"))
    csv_path = f"scripts/set_b/week4_c5/c5_values_{stage}_t4_ref.csv"
    pinned_csv = historical(csv_path)
    assert (ROOT / csv_path).read_text(encoding="utf-8") == pinned_csv, "saved per-model values changed"
    rows = list(csv.DictReader(io.StringIO(pinned_csv)))
    assert len(rows) == 12 and {r["measure"] for r in rows} == {"count"}
    assert {(float(r["epsilon"]), int(r["run"])) for r in rows} == {
        (e, run) for e in (0.0, 0.01, 0.02, 0.03) for run in range(3)}
    fresh = c4.effect_summary([float(r["p_value"]) for r in rows], [float(r["g_value"]) for r in rows],
                              [float(r["epsilon"]) for r in rows], None,
                              [float(r["clean_mean_norm"]) for r in rows], stage)
    saved = report["measures"]["count"]
    for key in ("r_p", "r_g", "delta"):
        for field in ("estimate", "low", "high", "df"):
            assert math.isclose(fresh[key][field], saved[key][field], rel_tol=1e-12, abs_tol=1e-12), (stage, key, field)
        assert fresh[key]["df"] == 10
    assert math.isclose(fresh["norm_ratio"], saved["norm_ratio"], rel_tol=1e-12)
    for key in ("published_sign", "outcome", "share", "uncovered_reason"):
        report["measures"]["count"].pop(key, None)
    report["count_directional_outcome_registered"] = False
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for stage in STAGES:
        report = replay(stage)
        stem = f"c5_primary_{stage}_t4_ref"
        (args.out / f"{stem}.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
        lines = [f"# Week 4 C5 (secondary): set (b), {stage}, three T4 baseline models", "",
                 "No directional outcome or scale-share classification is registered for the count at these earlier stages.",
                 "Values and intervals are unchanged from the pinned saved computation; only interpretation labels are removed.", "",
                 "Slopes use each condition's own epsilon-zero normalization, 95% t intervals and 10 degrees of freedom.",
                 "Delta is the paired per-model raw-minus-rescaled slope.", "",
                 *c4.table_lines(report["measures"], stage), "",
                 "GPU metadata retained: " + ", ".join(report["gpus"]) + ".",
                 "TopK measurement remains incomplete; no TopK trend is read here."]
        (args.out / f"{stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        c4.plot(args.out / f"c5_slopes_{stage}_t4_ref.png", report["measures"], "t4", stage, "Week 4 C5 (secondary)")
        print(f"{stage}: all saved intervals reproduced; directional labels removed")


if __name__ == "__main__":
    main()
