"""Week 4 B2: run 0's ε = 0 and ε = 0.03 models refit for 150 epochs at k = 16 (added to B2 on November 6).

Written by team iuha (Track B). The late decline differs by ε (b2_topk_late_decline.md): the ε = 0 fits are the
furthest from converged at epoch 50. For run 0's ε = 0 (T4) and ε = 0.03 models at layer4.1, clean inputs, in both
registered conditions (standardize; rescale to the T4 trio's clean norm) and at both seeds (1001, 1002), one k = 16
TopK fit of 150 epochs, scored on every row after every epoch (topk.fit_topk's track_error), so the same fit gives
its error at epoch 50 and at epoch 150, on one platform. Reported: the rise between the two models, as the ratio
(ε = 0.03 over ε = 0, the form the primary's normalized slopes read) and the difference, at epoch 50 and at 150; and
each fit's epoch-50 error beside C1's, as a platform check.

The models, images and activations come through C1's own code (c1_measure.SetB: Bereska et al.'s code at acd8e77,
the C2/C3 order of the 10,000 test images, model.pt from Hugging Face); topk.py v2 with max_epochs = 150 and every
other setting at its default. The rescale's reference norm is C1's committed one (c1_rescale_t4_ref.json).

  HF_TOKEN=... uv run --with torchvision --with nnsight --with huggingface_hub --with matplotlib \\
      python scripts/set_b/week4_b2/b2_topk_refit.py --work <a folder outside the repository>

Writes b2_topk_refit.json after each fit (a rerun skips finished fits), then b2_topk_refit.md and .png once all
eight are done. On CUDA, Apple MPS or the CPU; about 15 minutes per fit on an M-series Mac. --smoke runs one fit for
two epochs into --work and writes nothing here.
"""

import argparse
import json
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "set_b" / "week4_c1"))
# C1's own loader, so the activations are C1's
import c1_measure

STAGE = "layer4.1"
K = 16
SEEDS = (1001, 1002)
EPOCHS = 150
COMPARE_AT = (50, EPOCHS)
CONDITIONS = ("standardize", "rescale")
MODELS = [("t4", 0.0, 0), ("adversarial", 0.03, 0)]
C1_FINGERPRINT = "a903dedb0eb5cfd3"  # C1's images_fingerprint (every topk_<condition>.json)
REFERENCE_FILE = ROOT / "scripts" / "set_b" / "week4_c1" / "c1_rescale_t4_ref.json"
LATE_DECLINE_FILE = HERE / "b2_topk_late_decline.json"  # C1's per-fit errors at epoch 50
OUT = HERE / "b2_topk_refit.json"


def fit_key(group: str, eps: float, run: int, condition: str, seed: int) -> str:
    return f"{group}/eps_{eps}/run_{run}/{condition}/seed_{seed}"


def pick_device():
    import torch
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def platform_record(device) -> dict:
    import torch
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else None
    return {"device": device.type, "gpu": gpu, "torch": torch.__version__, "machine": platform.platform(),
            "tf32": None if device.type != "cuda" else torch.backends.cuda.matmul.allow_tf32}


def model_path(group: str, eps: float, run: int) -> str:
    return next(p for e, r, p in c1_measure.GROUPS[group] if (e, r) == (eps, run))


def activations(setb, group: str, eps: float, run: int) -> tuple:
    """The model's clean layer4.1 activations, extracted as C1 extracts them, with their mean norm."""
    from iuha.measures import count
    model = setb.load(model_path(group, eps, run))
    acts = count.extract_activations(model, setb.images, STAGE)
    del model
    return acts, count.mean_activation_norm(acts)


def one_fit(acts, condition: str, reference_norm: float, seed: int, epochs: int, device) -> dict:
    """One k = 16 fit, scored after every epoch; the per-epoch record and the errors at the compared epochs."""
    from iuha.measures import topk
    from iuha.measures.count import apply_condition, to_rows
    x, info = apply_condition(acts, condition, reference_norm if condition == "rescale" else None)
    rows = to_rows(x)
    del x
    cfg = topk.TopKConfig(max_epochs=epochs)
    _, rec = topk.fit_topk(rows, K, seed, cfg, device, track_error=True)
    errors = [s["error"] for s in rec["epoch_scores"]]
    return {"k": K, "seed": seed, "condition": condition, "transform": info, "rows": rows.shape[0],
            "topk_version": topk.VERSION, "config": {"max_epochs": epochs, "stop_early": cfg.stop_early},
            "error_at": {str(e): errors[e - 1] for e in COMPARE_AT if e <= len(errors)},
            "epoch_errors": errors, "epoch_losses": rec["epoch_losses"],
            "epoch_dead_latents": rec["epoch_dead_latents"], "rule_epoch": rec["rule_epoch"],
            "seconds": rec["seconds"]}


def load_state(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"fits": {}, "models": {}}


def save_state(path: Path, state: dict) -> None:
    path.write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8")


def run_fits(setb, device, reference_norm: float, epochs: int, out: Path, only_one: bool) -> dict:
    """Every fit not already in `out`, one model's activations at a time; `out` is rewritten after each fit."""
    state = load_state(out)
    for group, eps, run in MODELS:
        todo = [(c, s) for c in CONDITIONS for s in SEEDS if fit_key(group, eps, run, c, s) not in state["fits"]]
        if not todo:
            continue
        acts, norm = activations(setb, group, eps, run)
        model_info = {"model": model_path(group, eps, run), "clean_mean_norm": norm,
                      "images_fingerprint": setb.fingerprint, **platform_record(device)}
        state = {**state, "models": {**state["models"], f"{group}/eps_{eps}/run_{run}": model_info}}
        for condition, seed in todo[:1] if only_one else todo:
            t0 = time.perf_counter()
            fit = one_fit(acts, condition, reference_norm, seed, epochs, device)
            state = {**state, "fits": {**state["fits"], fit_key(group, eps, run, condition, seed): fit}}
            save_state(out, state)
            print(f"{fit_key(group, eps, run, condition, seed)}: error at {fit['error_at']} "
                  f"({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)
            if only_one:
                return state
        del acts
    return state


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--work", type=Path, required=True, help="for Bereska et al.'s code, CIFAR-10 and the models")
    parser.add_argument("--smoke", action="store_true", help="one fit, two epochs, written into --work")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    hub = c1_measure.Hub(c1_measure.hf_token(), args.work)
    setb = c1_measure.SetB(hub, args.work)
    device = pick_device()
    setb.device = device  # SetB assumes CUDA; its load() uses this
    if setb.fingerprint != C1_FINGERPRINT:
        sys.exit(f"image order {setb.fingerprint} is not C1's {C1_FINGERPRINT}")
    reference = json.loads(REFERENCE_FILE.read_text(encoding="utf-8"))["reference_norms"][STAGE]["clean"]
    out = args.work / "smoke.json" if args.smoke else OUT
    state = run_fits(setb, device, reference, 2 if args.smoke else EPOCHS, out, args.smoke)
    if args.smoke or len(state["fits"]) < len(MODELS) * len(CONDITIONS) * len(SEEDS):
        return 0
    from b2_topk_refit_report import write_report
    write_report(state, json.loads(LATE_DECLINE_FILE.read_text(encoding="utf-8")), HERE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
