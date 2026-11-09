"""Week 3 C7, P2: does the standardized TopK error at k = 16 fall from l2 epsilon = 0 to epsilon = 5 at the deepest
stage of set (a), as in Gorton and Lewis's Figure 5?

Reads C6's results (set_a_measure.py; Hugging Face, set_a_c6/<arch>/eps_<e>/layer4/topk_standardize.json) and
compares the epsilon = 5 model's error with the epsilon = 0 model's. Writes set_a_c7_<arch>.json and .md next to this
script with the answer to post.

The task's rule: if it does not fall, and the authors have not said which models they measured, repeat C6's measures
and this check on the four released ResNet-18 models at the deepest stage (set_a_measure.py --arch resnet18, then
this script with --arch resnet18), and set (a) uses whichever architecture reproduces the figure.

From the repository root, HF_TOKEN set (no GPU):
  uv run --with huggingface_hub python scripts/set_a/week3_c7/p2_topk_check.py
"""

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS_REPO = "algoverse-iua/week2-c1-checkpoints"
EPSILONS = (0, 1, 3, 5)
K = "16"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", choices=("resnet50", "resnet18"), default="resnet50")
    ap.add_argument("--authors-said", action="store_true",
                    help="Gorton and Lewis have said which models they measured (then no ResNet-18 repeat)")
    ap.add_argument("--out", type=Path, default=HERE)
    a = ap.parse_args()
    token = os.environ.get("HF_TOKEN") or sys.exit("set HF_TOKEN in the environment")

    from huggingface_hub import HfApi, hf_hub_download
    files = set(HfApi(token=token).list_repo_files(RESULTS_REPO))
    paths = {e: f"set_a_c6/{a.arch}/eps_{e}/layer4/topk_standardize.json" for e in EPSILONS}
    missing = [p for p in paths.values() if p not in files]
    if missing:
        sys.exit("C6's TopK results are missing (run set_a_measure.py first):\n  " + "\n  ".join(missing))
    errors = {e: json.loads(Path(hf_hub_download(RESULTS_REPO, p, token=token)).read_text(encoding="utf-8"))
              ["error"][K] for e, p in paths.items()}
    falls = errors[5] < errors[0]
    if falls:
        action = f"P2 reproduced on {a.arch}: set (a) uses {a.arch}."
    elif a.authors_said:
        action = "P2 not reproduced; the authors have said which models they measured, so no repeat."
    elif a.arch == "resnet50":
        action = ("P2 not reproduced on resnet50 and the authors have not said which models they measured: repeat "
                  "C6's measures and this check on the released ResNet-18s (--arch resnet18).")
    else:
        action = "P2 not reproduced on resnet18 either: post both, and the track owner decides."
    summary = {"arch": a.arch, "k": int(K), "condition": "standardize",
               "errors": {str(e): v for e, v in errors.items()},
               "falls_from_0_to_5": falls, "change": errors[5] - errors[0], "action": action,
               "sources": list(paths.values())}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"set_a_c7_{a.arch}.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    lines = [f"# Week 3 C7, P2: standardized TopK error at k = {K}, set (a) {a.arch}, deepest stage", "",
             "| l2 ε | error |", "| --- | --- |", *(f"| {e} | {v:.5f} |" for e, v in errors.items()), "",
             (f"From ε = 0 to ε = 5: {errors[0]:.5f} → {errors[5]:.5f} ({errors[5] - errors[0]:+.5f}). "
              f"Falls, as in Gorton and Lewis's Figure 5: **{'yes' if falls else 'no'}**."), "", f"**{action}**"]
    (a.out / f"set_a_c7_{a.arch}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
