"""Week 5 C3: robustness readouts on set (a). PGD-20 and Gaussian-noise accuracy for the four MadryLab models.

For each released ImageNet model (l2 epsilon 0, 1, 3, 5), top-1 accuracy on the 10,000-image validation subset (week
3 C5), loaded and preprocessed as week 3 C6 (scripts/set_a/week3_c6/set_a_stats.py: resize 256, center crop 224,
ImageNet's mean and std applied inside the model):
  * clean;
  * Gaussian noise as week 5 C1: in [0, 1] pixel space (before the normalization), a standard Gaussian draw per image
    scaled to l2 norm sigma x the mean input norm, sigma in {0.05, 0.1, 0.2, 0.4}, the mean input norm being the
    subset's mean l2 norm in [0, 1] pixel space; not clipped; one draw per image from a fixed seed (0), batch by batch
    in the subset's order, scaled to each sigma, so every model sees the same noisy images;
  * PGD-20, l2, epsilon 5 by default (--eps), in [0, 1] pixel space, as the robustness library's L2 attack: a random
    start on the epsilon sphere (seed 0, the same for every model), 20 steps of size 2.5 x epsilon / 20 along the
    l2-normalized gradient of the cross-entropy, each followed by projection onto the epsilon ball and clipping to
    [0, 1]; the final iterate is scored. The model is in eval mode throughout.

Writes set_a_robustness_<arch>.json, .csv and .md next to this script (scripts/set_a/week5_c3/). Nothing goes to
Hugging Face. One GPU for all four models, TF32 off.

From the repository root, on a GPU, HF_TOKEN set (and HF_TOKEN_IMAGENET if HF_TOKEN's account has not accepted the
ImageNet terms):
  uv run --with torchvision --with huggingface_hub --with pyarrow --with pillow \\
      python scripts/set_a/week5_c3/set_a_robustness.py
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "set_a" / "week3_c6"))
import set_a_stats as base

EPSILONS = (0, 1, 3, 5)
SIGMAS = (0.05, 0.1, 0.2, 0.4)
NOISE_SEED = 0
ATTACK_SEED = 0
PGD_STEPS = 20
BATCH = 100


def pixel_model(model):
    """The classifier with ImageNet's normalization in front, taking float images in [0, 1]."""
    import torch
    from torch import nn

    class Pixel(nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net
            self.register_buffer("mean", torch.tensor(base.MEAN).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor(base.STD).view(1, 3, 1, 1))

        def forward(self, x):
            return self.net((x - self.mean) / self.std)

    return Pixel(model).eval()


def mean_input_norm(images, batch: int = 500) -> float:
    """Mean l2 norm of the uint8 images in [0, 1] pixel space, in float64."""
    total = 0.0
    for i in range(0, len(images), batch):
        total += float((images[i:i + batch].double() / 255).flatten(1).norm(dim=1).sum())
    return total / len(images)


def unit_l2(x):
    """Each row of x scaled to l2 norm 1."""
    return x / x.flatten(1).norm(dim=1).clamp_min(1e-12).view(-1, *([1] * (x.dim() - 1)))


def l2_pgd(model, x, y, eps: float, steps: int, step_size: float, gen):
    """The robustness library's l2 PGD from a random start on the eps sphere; returns the final iterate."""
    import torch
    import torch.nn.functional as F
    start = unit_l2(torch.randn(x.shape, generator=gen).to(x.device))
    adv = (x + eps * start).clamp(0, 1)
    for _ in range(steps):
        adv = adv.detach().requires_grad_(True)
        loss = F.cross_entropy(model(adv), y)
        (grad,) = torch.autograd.grad(loss, adv)
        with torch.no_grad():
            adv = adv + step_size * unit_l2(grad)
            delta = adv - x
            norm = delta.flatten(1).norm(dim=1).view(-1, 1, 1, 1)
            delta = delta * torch.clamp(eps / norm.clamp_min(1e-12), max=1.0)
            adv = (x + delta).clamp(0, 1)
    return adv.detach()


def evaluate(model, images, labels, device, norm: float, eps: float) -> dict:
    """Clean, noisy (each sigma) and PGD-20 top-1 accuracy (%), batch by batch."""
    import torch
    noise_gen = torch.Generator().manual_seed(NOISE_SEED)
    attack_gen = torch.Generator().manual_seed(ATTACK_SEED)
    correct = {"clean": 0, **{f"sigma_{s:g}": 0 for s in SIGMAS}, "pgd20": 0}
    step = 2.5 * eps / PGD_STEPS
    for i in range(0, len(images), BATCH):
        x = images[i:i + BATCH].to(device).float() / 255
        y = labels[i:i + BATCH].to(device)
        with torch.no_grad():
            correct["clean"] += int((model(x).argmax(1) == y).sum())
            z = unit_l2(torch.randn(x.shape, generator=noise_gen)).to(device)
            for s in SIGMAS:
                correct[f"sigma_{s:g}"] += int((model(x + s * norm * z).argmax(1) == y).sum())
        adv = l2_pgd(model, x, y, eps, PGD_STEPS, step, attack_gen)
        with torch.no_grad():
            correct["pgd20"] += int((model(adv).argmax(1) == y).sum())
    return {k: 100.0 * v / len(images) for k, v in correct.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", choices=("resnet50", "resnet18"), default="resnet50")
    ap.add_argument("--eps", type=float, default=5.0, help="the PGD-20 attack's l2 epsilon in [0, 1] pixel space")
    ap.add_argument("--work", type=Path, default=Path.home() / "set_a_work")
    ap.add_argument("--out", type=Path, default=HERE)
    a = ap.parse_args()
    token = base.hf_token()
    read_token = os.environ.get("HF_TOKEN_IMAGENET") or token   # reads ImageNet and MadryLab's models

    import torch
    if not torch.cuda.is_available():
        sys.exit("no GPU")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    gpu = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu}; torch {torch.__version__}; TF32 off; PGD-{PGD_STEPS} l2 eps {a.eps:g}, "
          f"step {2.5 * a.eps / PGD_STEPS:g}", flush=True)
    a.work.mkdir(parents=True, exist_ok=True)
    images, labels, ids = base.load_subset_images(read_token, a.work)
    norm = mean_input_norm(images)
    print(f"{len(ids)} images; mean l2 norm in [0, 1] pixel space {norm:.4f}; noise norms "
          + ", ".join(f"{s * norm:.3f}" for s in SIGMAS), flush=True)

    rows, t0 = [], time.perf_counter()
    for eps in EPSILONS:
        model, info = base.load_model(read_token, a.arch, eps, a.work)
        acc = evaluate(pixel_model(model).to(device), images, labels, device, norm, a.eps)
        rows.append({"arch": a.arch, "l2_epsilon": eps, "checkpoint": info["file"], "sha256": info["sha256"], **acc})
        print(f"{a.arch} eps {eps}: " + " | ".join(f"{k} {v:.2f}" for k, v in acc.items())
              + f" | {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
        del model
        torch.cuda.empty_cache()

    cols = ["clean", *[f"sigma_{s:g}" for s in SIGMAS], "pgd20"]
    summary = {
        "arch": a.arch, "models_repo": base.MODELS_REPO, "models_revision": base.MODELS_REVISION,
        "images": len(ids), "mean_input_norm": norm, "sigmas": list(SIGMAS),
        "noise_norms": {f"{s:g}": s * norm for s in SIGMAS}, "noise_seed": NOISE_SEED,
        "noise": "[0, 1] pixel space, a standard Gaussian draw per image scaled to l2 norm sigma x the mean input "
                 "norm; not clipped",
        "pgd": {"norm": "l2", "epsilon": a.eps, "steps": PGD_STEPS, "step_size": 2.5 * a.eps / PGD_STEPS,
                "random_start": "on the epsilon sphere", "seed": ATTACK_SEED, "space": "[0, 1] pixels, clipped",
                "scored": "final iterate"},
        "allow_tf32": False, "torch": torch.__version__, "gpu": gpu, "models": rows,
    }
    a.out.mkdir(parents=True, exist_ok=True)
    stem = f"set_a_robustness_{a.arch}"
    (a.out / f"{stem}.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    with (a.out / f"{stem}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = [f"# Week 5 C3: set (a) robustness, {a.arch}", "",
             (f"Top-1 accuracy (%) on the 10,000-image ImageNet validation subset. Noise: l2 norm sigma x the mean "
              f"input norm ({norm:.2f} in [0, 1] pixel space), one fixed draw per image (seed {NOISE_SEED}) scaled "
              f"to each sigma, not clipped. PGD-20: l2 epsilon {a.eps:g}, step {2.5 * a.eps / PGD_STEPS:g}, "
              f"random start (seed {ATTACK_SEED}), final iterate."), "",
             ("| training l2 ε | clean | " + " | ".join(f"sigma {s:g}" for s in SIGMAS)
              + f" | PGD-20 (ε {a.eps:g}) |"),
             "| --- " * (3 + len(SIGMAS)) + "|"]
    lines += [f"| {r['l2_epsilon']} | " + " | ".join(f"{r[c]:.2f}" for c in cols) + " |" for r in rows]
    lines += ["", f"GPU: {gpu}; torch {torch.__version__}; TF32 off."]
    (a.out / f"{stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
