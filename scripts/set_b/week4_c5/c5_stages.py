"""Week 4 C5: C1's and C4's computation repeated at relu, layer1.1, layer2.1 and layer3.1, as secondary results.

Runs, in order, with the same Python as this script:
  1. C1's table at the four stages: c1_measure.py --report --stages <the four> --out scripts/set_b/week4_c5
     (c5_values_<reference>_ref.csv and .md: every model's count and comparison statistic);
  2. C4's computation at each stage: c4_primary.py --stage <stage>
     (c5_primary_<stage>_<reference>_ref.json/.md, c5_values_<stage>_<reference>_ref.csv,
     c5_slopes_<stage>_<reference>_ref.png).
Both only read C1's results from Hugging Face, so no GPU is needed. A stage whose results are incomplete is reported
and skipped; the others still run. The TopK error appears once C1's TopK stage has measured it.

From the repository root, HF_TOKEN set:
  uv run --with huggingface_hub --with matplotlib --with scipy python scripts/set_b/week4_c5/c5_stages.py
  (A7's NCSA baseline, once measured at these stages: add --reference ncsa)
"""

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
C1 = ROOT / "scripts/set_b/week4_c1/c1_measure.py"
C4 = ROOT / "scripts/set_b/week4_c4/c4_primary.py"
STAGES = ("layer3.1", "layer2.1", "layer1.1", "relu")


def run(args: list[str]) -> bool:
    print(f"\n$ python {' '.join(str(x) for x in args)}", flush=True)
    return subprocess.run([sys.executable, *map(str, args)], check=False, cwd=ROOT).returncode == 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", choices=("t4", "ncsa"), default="t4",
                    help="the epsilon = 0 baseline: t4 (registered) or ncsa (A7)")
    ap.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    a = ap.parse_args()
    for script in (C1, C4):
        if not script.exists():
            sys.exit(f"{script.relative_to(ROOT)} is not on this branch; C5 needs both C1's and C4's scripts")

    status = {"C1 table": run([C1, "--report", "--reference", a.reference, "--stages", *a.stages, "--out", HERE])}
    for stage in a.stages:
        status[f"C4 at {stage}"] = run([C4, "--stage", stage, "--reference", a.reference, "--out", HERE])

    print("\nC5 summary:")
    for step, ok in status.items():
        print(f"  {step}: {'done' if ok else 'stopped (see its message above)'}")
    if not all(status.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()