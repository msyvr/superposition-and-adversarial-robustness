"""Week 5 C1: robustness readouts on set (b). Accuracy under Gaussian noise for the twelve set (b) models.

For each model (the T4 epsilon = 0 trio and the nine adversarially trained models, runs 0-2), top-1 accuracy on the
10,000 CIFAR-10 test images week 4's tasks use (Bereska et al.'s loader at acd8e77, order fixed by seed 42), clean
and with Gaussian noise added at sigma in {0.05, 0.1, 0.2, 0.4} times the mean input norm.

  * The mean input norm is the mean l2 norm of the 10,000 test images as the model receives them (the loader's
    tensors, the space the PGD epsilon is defined in), computed once and used for every model.
  * Noise: for each image, a standard Gaussian draw of the image's shape, scaled to l2 norm sigma x the mean input
    norm (so every image gets noise of exactly that norm), added to the image; nothing is clipped. One draw per image
    from a fixed seed (0), scaled to each sigma, the same for every model, so the models see identical inputs.
PGD-20 accuracy, the other readout, is week 4 C2's (scripts/set_b/week4_c2/manipulation_check.json); it is copied
into the table beside the noise columns, not recomputed.

Writes noise_accuracy.json, .csv and .md next to this script. One GPU for all twelve models, TF32 off.

From the repository root, on a GPU, HF_TOKEN set:
  uv run --with torchvision --with nnsight --with huggingface_hub python scripts/set_b/week5_c1/noise_robustness.py
On Colab, use Colab's own Python with torch pinned to 2.11.0 (uv run builds a fresh environment with the latest
torch), and MPLBACKEND=Agg (the authors' loader imports matplotlib, which rejects Colab's inline backend):
  pip install -q nnsight huggingface_hub
  MPLBACKEND=Agg python scripts/set_b/week5_c1/noise_robustness.py
"""

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "set_b" / "week4_c1"))
import c1_measure as c1

SIGMAS = (0.05, 0.1, 0.2, 0.4)
NOISE_SEED = 0
GROUPS = ("t4", "adversarial")
C2_JSON = ROOT / "scripts" / "set_b" / "week4_c2" / "manipulation_check.json"


def pgd20() -> dict:
    """Week 4 C2's PGD-20 accuracy per (training epsilon, run), or {} if its file is not in the checkout."""
    if not C2_JSON.exists():
        return {}
    return {(m["training_epsilon"], m["run"]): m["pgd20_accuracy"]
            for m in json.loads(C2_JSON.read_text(encoding="utf-8"))["models"]}


def mean_input_norm(images) -> float:
    """Mean l2 norm of the images, each flattened, in float64."""
    return float(images.flatten(1).double().norm(dim=1).mean())


def noise(images, scale: float, seed: int):
    """A Gaussian draw per image, scaled to l2 norm `scale`, from a fixed CPU generator."""
    import torch
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(images.shape, generator=g, dtype=torch.float64)
    z = z / z.flatten(1).norm(dim=1).view(-1, *([1] * (z.dim() - 1)))
    return (z * scale).to(images.dtype)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, default=Path.home() / "c1_work")
    ap.add_argument("--out", type=Path, default=HERE)
    a = ap.parse_args()

    import torch
    if not torch.cuda.is_available():
        sys.exit("no GPU")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    gpu = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu}; torch {torch.__version__}; TF32 off", flush=True)

    a.work.mkdir(parents=True, exist_ok=True)
    hub = c1.Hub(c1.hf_token(), a.work)
    setb = c1.SetB(hub, a.work)
    images = setb.images
    norm = mean_input_norm(images)
    print(f"{len(images)} test images, shape {tuple(images.shape[1:])}, range [{float(images.min()):.3f}, "
          f"{float(images.max()):.3f}], mean l2 norm {norm:.4f}", flush=True)
    noisy = {s: images + noise(images, s * norm, NOISE_SEED) for s in SIGMAS}

    c2 = pgd20()
    if not c2:
        print(f"note: {C2_JSON} not found; the PGD-20 column is left empty", flush=True)
    rows = []
    for group in GROUPS:
        for eps, run, path in c1.GROUPS[group]:
            model = setb.load(path)
            row = {"group": group, "epsilon": eps, "run": run, "training_seed": 42 + run, "model": path,
                   "clean": setb.accuracy(model, images)}
            for s in SIGMAS:
                row[f"sigma_{s:g}"] = setb.accuracy(model, noisy[s])
            row["pgd20_week4_c2"] = c2.get((eps, run))
            rows.append(row)
            print(f"{group} eps {eps} run {run}: clean {row['clean']:.2f} | "
                  + " | ".join(f"sigma {s:g}: {row[f'sigma_{s:g}']:.2f}" for s in SIGMAS), flush=True)
            del model
            torch.cuda.empty_cache()

    a.out.mkdir(parents=True, exist_ok=True)
    summary = {"sigmas": list(SIGMAS), "mean_input_norm": norm, "noise_norms": {f"{s:g}": s * norm for s in SIGMAS},
               "noise": ("one standard Gaussian draw per image (seed below), scaled to l2 norm sigma x the mean "
                         "input norm for each sigma; not clipped"),
               "noise_seed": NOISE_SEED, "images": len(images), "images_fingerprint": setb.fingerprint,
               "image_seed": c1.IMAGE_SEED, "authors_commit": c1.AUTHORS_COMMIT, "gpu": gpu,
               "torch": torch.__version__, "allow_tf32": False,
               "pgd20": "copied from week 4 C2's manipulation_check.json (column pgd20_week4_c2)", "models": rows}
    (a.out / "noise_accuracy.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    with (a.out / "noise_accuracy.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    cols = ["clean", *[f"sigma_{s:g}" for s in SIGMAS], "pgd20_week4_c2"]

    def fmt(v):
        return "" if v is None else f"{v:.2f}"

    def mean(vs):
        return None if None in vs else sum(vs) / len(vs)

    lines = ["# Week 5 C1: set (b) accuracy under Gaussian noise", "",
             (f"Top-1 accuracy (%) on the 10,000 CIFAR-10 test images; noise of l2 norm sigma x the mean input norm "
              f"({norm:.4f}), one fixed draw per image (seed {NOISE_SEED}) scaled to each sigma, not clipped. "
              "PGD-20 (l-inf 0.03) is copied from week 4 C2's manipulation_check.json."), "",
             "| group | epsilon | run | clean | " + " | ".join(f"sigma {s:g}" for s in SIGMAS) + " | PGD-20 |",
             "| --- " * (5 + len(SIGMAS)) + "|"]
    lines += [f"| {r['group']} | {r['epsilon']:g} | {r['run']} | " + " | ".join(fmt(r[c]) for c in cols) + " |"
              for r in rows]
    by_eps = {}
    for r in rows:
        by_eps.setdefault(r["epsilon"], []).append(r)
    lines += ["", "Mean over the three runs:", "", "| epsilon | clean | "
              + " | ".join(f"sigma {s:g}" for s in SIGMAS) + " | PGD-20 |", "| --- " * (3 + len(SIGMAS)) + "|"]
    lines += [f"| {e:g} | " + " | ".join(fmt(mean([r[c] for r in rs])) for c in cols) + " |"
              for e, rs in sorted(by_eps.items())]
    lines += ["", f"GPU: {gpu}; torch {torch.__version__}; TF32 off."]
    (a.out / "noise_accuracy.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
