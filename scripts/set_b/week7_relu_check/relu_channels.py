"""Set (b)'s relu stage: are the channels with zero spread dead, or is the hook reading the wrong tensor? (#11, asked
October 31; to settle before set (b)'s relu fits run.)

The relu stage is torchvision ResNet-18's top-level `relu`, which Bereska et al.'s CIFAR-10 adaptation keeps: in
`forward` it is called once, right after `bn1`, and it is in place (`nn.ReLU(inplace=True)`). The measurement reads it
with `iuha.measures.count.extract_activations(model, images, "relu")`. For every model this script runs the test images
through that same function while a second hook keeps a copy of `bn1`'s output (a copy, since the in-place ReLU then
overwrites that tensor), and checks:

  1. the measured hook fires exactly once per forward pass;
  2. what it captures equals max(bn1 output, 0) at every entry (largest absolute difference);
  3. which channels have zero spread over all image x position rows, by count.py's own rule (standard deviation at
     most 1e-12 x the largest channel's), and for each: its largest relu output, its largest bn1 output, and bn1's
     weight, bias, running mean and running variance.

A zero-spread channel is dead if its bn1 output is at most 0 on every row (so the ReLU outputs 0 everywhere), while 1
and 2 hold. If 1 or 2 fails, the hook is reading the wrong tensor.

Uses Bereska et al.'s code at the pinned commit for loading and the test set (as week 4 C2's manipulation_check.py),
the 10,000 CIFAR-10 test images, eval mode, TF32 off. Writes relu_channels.json and relu_channels.md next to this
script. No fits; forward passes only (about a minute per model on a GPU).

From the repository root, HF_TOKEN set:
  uv run --with torchvision --with nnsight --with huggingface_hub python scripts/set_b/week7_relu_check/relu_channels.py
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

HF_REPO = "algoverse-iua/week2-c1-checkpoints"
CIFAR_HF_PATH = "data/cifar-10-batches-py"
AUTHORS_REPO = "https://github.com/leonardbereska/superposition-measurement"
AUTHORS_COMMIT = "acd8e776a7a484488726378724f4b1b047837947"
EPSILONS = (0.0, 0.01, 0.02, 0.03)
STAGE = "relu"
MATCH_TOL = 1e-6          # largest allowed |captured - max(bn1, 0)|
ZERO_SPREAD = 1e-12       # count.py's rule for constant channels


def model_path(eps: float, run: int) -> str:
    """As week 4 C2's manipulation_check.py: epsilon = 0 from week 2 C1, epsilon > 0 from the A100 grid."""
    if eps == 0.0:
        return f"week2_c1/cifar10_resnet18/batch128/eps_0.0/run_{run}/model.pt"
    return f"set_b/cifar10_resnet18/batch128/eps_{eps}/run_{run}/model.pt"


def hf_token() -> str:
    token = os.environ.get("HF_TOKEN")
    if not token and (Path.home() / ".hf_token").exists():
        token = (Path.home() / ".hf_token").read_text().strip()
    if not token:
        sys.exit("set HF_TOKEN in the environment, or put it in ~/.hf_token (chmod 600)")
    return token


def check_model(model, test_loader, device):
    import torch

    from iuha.measures.count import extract_activations

    calls, bn1_out = [0], []
    h_count = model.relu.register_forward_hook(lambda m, i, o: calls.__setitem__(0, calls[0] + 1))
    h_bn1 = model.bn1.register_forward_hook(lambda m, i, o: bn1_out.append(o.detach().clone()))
    c = model.bn1.num_features
    s = torch.zeros(c, dtype=torch.float64)
    sq = torch.zeros(c, dtype=torch.float64)
    relu_max = torch.full((c,), -float("inf"), dtype=torch.float64)
    bn1_max = torch.full((c,), -float("inf"), dtype=torch.float64)
    rows, forwards, max_diff, calls_per_forward = 0, 0, 0.0, set()
    try:
        for images, _ in test_loader:
            calls[0] = 0
            bn1_out.clear()
            acts = extract_activations(model, images, STAGE, batch_size=len(images), device=device)  # [b, C, HW]
            forwards += 1
            calls_per_forward.add(calls[0])
            pre = bn1_out[0].flatten(2).cpu()                                          # [b, C, HW]
            max_diff = max(max_diff, float((acts.double() - pre.double().clamp_min(0)).abs().max()))
            a = acts.double()
            s += a.sum(dim=(0, 2))
            sq += a.pow(2).sum(dim=(0, 2))
            rows += a.shape[0] * a.shape[2]
            relu_max = torch.maximum(relu_max, a.amax(dim=(0, 2)))
            bn1_max = torch.maximum(bn1_max, pre.double().amax(dim=(0, 2)))
    finally:
        h_count.remove()
        h_bn1.remove()

    mean = s / rows
    std = (sq / rows - mean ** 2).clamp_min(0).sqrt()
    constant = (std <= ZERO_SPREAD * max(float(std.max()), 1.0)).nonzero().flatten().tolist()
    bn = model.bn1
    channels = [{
        "channel": ch, "relu_max": float(relu_max[ch]), "bn1_max": float(bn1_max[ch]),
        "dead": bool(bn1_max[ch] <= 0),
        "bn1_weight": float(bn.weight[ch]), "bn1_bias": float(bn.bias[ch]),
        "bn1_running_mean": float(bn.running_mean[ch]), "bn1_running_var": float(bn.running_var[ch]),
    } for ch in constant]
    hook_ok = calls_per_forward == {1} and max_diff <= MATCH_TOL
    return {
        "rows": rows, "channels": c, "hook_calls_per_forward": sorted(calls_per_forward),
        "max_abs_diff_vs_relu_of_bn1": max_diff, "hook_reads_relu_output": hook_ok,
        "zero_spread_channels": len(constant), "all_zero_spread_dead": all(x["dead"] for x in channels),
        "zero_spread": channels,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epsilons", type=float, nargs="+", default=list(EPSILONS))
    ap.add_argument("--work", type=Path, default=Path.home() / "relu_check_work")
    ap.add_argument("--out", type=Path, default=HERE)
    a = ap.parse_args()
    token = hf_token()

    import torch
    from huggingface_hub import hf_hub_download, snapshot_download

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    a.work.mkdir(parents=True, exist_ok=True)
    authors = a.work / "superposition-measurement"
    if not (authors / ".git").exists():
        subprocess.run(["git", "clone", "-q", AUTHORS_REPO, str(authors)], check=True)
    subprocess.run(["git", "-C", str(authors), "checkout", "-q", AUTHORS_COMMIT], check=True)
    sys.path.insert(0, str(authors / "experiments" / "adversarial"))
    from config import get_default_config
    from main import create_dataloaders_from_config
    from training import load_model

    data = a.work / "data"
    if not (data / "cifar-10-batches-py" / "test_batch").exists():
        snapshot_download(HF_REPO, repo_type="model", token=token, allow_patterns=f"{CIFAR_HF_PATH}/*",
                          local_dir=a.work / "hf_data")
        data.mkdir(parents=True, exist_ok=True)
        (a.work / "hf_data" / CIFAR_HF_PATH).rename(data / "cifar-10-batches-py")
    cfg = get_default_config(testing_mode=False, dataset_type="cifar10", selected_classes=tuple(range(10)))
    cfg["data_dir"] = str(data)
    _, test_loader = create_dataloaders_from_config(cfg)

    results = []
    for eps in a.epsilons:
        for run in a.runs:
            path = model_path(eps, run)
            model, _ = load_model(hf_hub_download(HF_REPO, path, repo_type="model", token=token), device=device)
            model.eval()
            r = {"training_epsilon": eps, "run": run, "model": path, **check_model(model, test_loader, device)}
            results.append(r)
            print(f"eps {eps} run {run}: hook calls {r['hook_calls_per_forward']}, max diff "
                  f"{r['max_abs_diff_vs_relu_of_bn1']:.2e}, zero-spread {r['zero_spread_channels']}, "
                  f"all dead {r['all_zero_spread_dead']}", flush=True)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    hook_ok = all(r["hook_reads_relu_output"] for r in results)
    dead_ok = all(r["all_zero_spread_dead"] for r in results)
    verdict = ("dead channels: the hook reads the relu output, and every zero-spread channel's bn1 output is at most 0"
               " on every row" if hook_ok and dead_ok else
               "the hook does not read the relu output" if not hook_ok else
               "the hook reads the relu output, but some zero-spread channel has a positive bn1 output: look closer")
    summary = {"question": "#11: zero-spread channels at set (b)'s relu stage", "stage": STAGE, "verdict": verdict,
               "hook_reads_relu_output": hook_ok, "all_zero_spread_dead": dead_ok, "match_tolerance": MATCH_TOL,
               "zero_spread_rule": f"std <= {ZERO_SPREAD:g} x the largest channel's (count.py)",
               "authors_commit": AUTHORS_COMMIT, "allow_tf32": False, "torch": torch.__version__,
               "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", "models": results}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "relu_channels.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")

    lines = ["# Set (b), relu stage: zero-spread channels (#11)", "", f"**Verdict:** {verdict}.", "",
             ("| training ε | run | hook calls per forward | max abs diff vs max(bn1, 0) | zero-spread channels | "
              "all dead (bn1 ≤ 0 on every row) |"), "| --- | --- | --- | --- | --- | --- |"]
    for r in results:
        lines.append(f"| {r['training_epsilon']:g} | {r['run']} | {r['hook_calls_per_forward']} | "
                     f"{r['max_abs_diff_vs_relu_of_bn1']:.1e} | {r['zero_spread_channels']} | "
                     f"{'yes' if r['all_zero_spread_dead'] else 'no'} |")
    lines += ["", "Zero-spread channels (channel: largest bn1 output; bn1 weight, bias):", ""]
    for r in results:
        if r["zero_spread"]:
            cells = "; ".join(f"{x['channel']}: {x['bn1_max']:.3g} (w {x['bn1_weight']:.3g}, b {x['bn1_bias']:.3g})"
                              for x in r["zero_spread"])
            lines.append(f"- ε {r['training_epsilon']:g}, run {r['run']}: {cells}")
    lines += ["", (f"{len(results)} models, 10,000 CIFAR-10 test images, eval mode, TF32 off; "
                   f"device {summary['device']}, torch {torch.__version__}.")]
    (a.out / "relu_channels.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
