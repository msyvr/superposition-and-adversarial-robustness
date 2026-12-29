"""Draft controls for the frozen week 2 loop. No command-line launch or uploads."""

import math
from copy import deepcopy

import torch
from arm import epoch_rms, perturbed, strength, zero_step_attack


def configure(cfg, run):
    draft = deepcopy(cfg)
    tr = draft["training"]
    if (tr["batch_size"], tr["n_epochs"], tr["weight_decay"]) != (128, 200, 0.0005):
        raise ValueError("expected original set (b) defaults")
    tr["weight_decay"] = run.identity()["weight_decay"]
    return draft


def train_epoch_control(
    run, epoch, model, loader, optimizer, criterion, attack, original, generate
):
    """Keep the authors' one-pass clean epoch for weight decay."""
    if run.kind in ("weight_decay", "double_clean"):
        if run.kind == "double_clean":
            clean_criterion = criterion

            def doubled(pred, target):
                return 2 * clean_criterion(pred, target)

            criterion = doubled
        result = original(model, loader, optimizer, criterion, 0.0, attack, 0.5)
        if not math.isfinite(result["loss"]):
            raise ValueError("nonfinite pilot loss")
        return {**result, "perturbation_rms": 0.0}
    bounded = zero_step_attack(attack) if run.kind == "bounded" else None
    dev = next(model.parameters()).device
    n, summed, losses = 0, torch.zeros((), device=dev, dtype=torch.float64), []
    for images, targets in loader:
        x, y = images.to(dev), targets.to(dev)
        model.train()
        optimizer.zero_grad()
        clean = criterion(model(x).squeeze(), y)
        z = (
            generate(model, x, y, strength(run, epoch), bounded)
            if bounded is not None
            else perturbed(run, x, epoch)
        )
        if z.shape != x.shape or z.device != x.device:
            raise ValueError("bad perturbation")
        summed += (z - x).detach().square().sum(dtype=torch.float64)
        n += x.numel()
        noise_loss = criterion(model(z).squeeze(), y)
        loss = clean * 0.5 + noise_loss * 1.5
        if not math.isfinite(loss.item()):
            raise ValueError("nonfinite pilot loss before update")
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    rms = epoch_rms(summed.item(), n)
    if run.kind == "bounded" and rms > strength(run, epoch) + 1e-6:
        raise ValueError("perturbation out of bounds")
    return {"loss": math.fsum(losses) / len(losses), "perturbation_rms": rms}


def monitor_control(model, run, loader, attack, evaluate, evaluate_pgd):
    """Fixed full-level monitor. Keep the kit's independent PGD diagnostic."""
    device = next(model.parameters()).device
    devices = [device.index] if device.type == "cuda" else []
    mode = model.training
    if attack.pgd_steps != 10:
        raise ValueError("monitor requires ten PGD steps")
    with torch.random.fork_rng(devices=devices):
        try:
            model.eval()
            rows = {"monitor_clean": evaluate(model, loader)["accuracy"]}
            rows["monitor_pgd03"] = evaluate_pgd(model, loader, [0.03], device, attack)[
                "0.03"
            ]
            model.eval()
            if run.kind in ("gaussian", "bounded"):
                with torch.no_grad():
                    total = correct = 0
                    for x, y in loader:
                        z = perturbed(run, x.to(device), 199)
                        correct += int((model(z).argmax(1) == y.to(device)).sum())
                        total += y.numel()
                    rows["monitor_noise"] = 100.0 * correct / total
            return rows
        finally:
            model.train(mode)


def validate_location(run, out_dir, resume, every, upload, monitor):
    from pathlib import Path

    path = Path(out_dir).resolve()
    if (
        not path.as_posix().endswith("/" + run.prefix())
        or upload is not None
        or every != 10
    ):
        raise ValueError("expected isolated local 10-epoch checkpoint folder")
    if (
        monitor is None
        or (path / "complete.json").exists()
        or (
            (path / "model.pt").exists()
            and (not resume or Path(resume).name != "ckpt_epoch200.pt")
        )
    ):
        raise ValueError("monitor required and completed models are immutable")
    prior = sorted(path.glob("ckpt_epoch*.pt"))
    if (prior[-1] if prior else None) != (Path(resume).resolve() if resume else None):
        raise ValueError("resume only from latest checkpoint in this arm")
    return path
