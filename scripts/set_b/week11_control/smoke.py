"""Two synthetic epochs. No CIFAR data, reusable network weights, or study measurements."""

import io
import json
import os
from pathlib import Path

import torch
from arm import Run
from kit_adapter import configure, monitor_control, train_epoch_control
from runtime import HERE, KIT, digest, install, require


def smoke():
    kit, cfg, runtime = install(os.environ["CONTROL_AUTHOR_DIR"], training=True)
    from attacks import generate_adversarial_examples
    from training import evaluate_model, evaluate_model_performance, train_epoch

    a = kit.create_attack_config(cfg)
    require(a.pgd_steps == 10 and a.attack_type == "pgd", "monitor")
    records = []
    for run in (
        Run("gaussian", 0.25, 42),
        Run("bounded", 0.03, 42),
        Run("weight_decay", 0.001, 42),
        Run("double_clean", 2.0, 42),
    ):
        torch.manual_seed(42)
        opt_cfg = kit.create_training_config(configure(cfg, run))
        require(opt_cfg.weight_decay == run.identity()["weight_decay"], "weight decay")
        # Small synthetic fixture, deliberately incompatible with a study checkpoint.
        x = torch.rand(128, 12, device="cuda")
        y = torch.arange(128, device="cuda") % 10
        batches = [(x, y)]
        model = torch.nn.Sequential(
            torch.nn.Linear(12, 24),
            torch.nn.BatchNorm1d(24),
            torch.nn.ReLU(),
            torch.nn.Linear(24, 10),
        ).cuda()
        opt = torch.optim.SGD(
            model.parameters(), lr=0.01, momentum=0.9, weight_decay=opt_cfg.weight_decay
        )
        loss = torch.nn.CrossEntropyLoss()

        def step(epoch, control=run, model=model, batches=batches, opt=opt, loss=loss):
            result = train_epoch_control(
                control,
                epoch,
                model,
                batches,
                opt,
                loss,
                a,
                train_epoch,
                generate_adversarial_examples,
            )
            require(
                (result["perturbation_rms"] > 0)
                == (control.kind in ("gaussian", "bounded")),
                "RMS",
            )
            state = torch.cuda.get_rng_state()
            cpu = torch.get_rng_state()
            count = int(model[1].num_batches_tracked)
            scores = monitor_control(
                model, control, batches, a, evaluate_model, evaluate_model_performance
            )
            require(
                torch.equal(state, torch.cuda.get_rng_state())
                and torch.equal(cpu, torch.get_rng_state()),
                "monitor RNG",
            )
            require(
                count == int(model[1].num_batches_tracked) and a.pgd_steps == 10,
                "monitor state",
            )
            return result, scores

        first = step(0)
        checkpoint = io.BytesIO()
        torch.save(
            {
                "arm": run.identity(),
                "seed": 42,
                "batch_size": 128,
                "run_idx": 0,
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "gpu": torch.cuda.get_rng_state(),
                "cpu": torch.get_rng_state(),
            },
            checkpoint,
        )
        second = step(1)
        expected = {k: v.clone() for k, v in model.state_dict().items()}
        checkpoint.seek(0)
        ck = torch.load(checkpoint, weights_only=True)
        run.resume(ck)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["cpu"])
        torch.cuda.set_rng_state(ck["gpu"])
        repeat = step(1)
        require(
            repeat == second
            and all(torch.equal(expected[k], v) for k, v in model.state_dict().items()),
            "resume",
        )
        require(
            int(model[1].num_batches_tracked)
            == (2 if run.kind in ("weight_decay", "double_clean") else 4),
            "BN updates",
        )
        records.append(
            {
                "arm": run.kind,
                "rms": [first[0]["perturbation_rms"], second[0]["perturbation_rms"]],
                "monitor_keys": sorted(first[1]),
                "resume_exact": True,
            }
        )
    files = [
        HERE / name
        for name in (
            "smoke.py",
            "runtime.py",
            "kit_adapter.py",
            "arm.py",
            "upstream.json",
        )
    ] + [KIT / "ckpt_train.py"]
    return {
        "fixture": "synthetic, 128 rows by 12 inputs, two epochs and replay of second",
        "tf32": False,
        "runtime": runtime,
        "records": records,
        "job": os.environ.get("SLURM_JOB_ID"),
        "hashes": {p.name: digest(p) for p in files},
    }


if __name__ == "__main__":
    result = smoke()
    with Path("synthetic_smoke.json").open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print("PASS", result["job"])
