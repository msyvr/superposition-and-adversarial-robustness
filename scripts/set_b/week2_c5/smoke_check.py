"""Smoke run of the A100 kit on any GPU, with the checks week 4 C0 needs; writes smoke_result.json.

Runs launch_a100.py --smoke (three runs at once, 2 epochs each, classes 0 and 1, a checkpoint every epoch,
uploaded under smoke_test/a100/<time>/ in the Hugging Face repository). Trains only; measures nothing. Then
checks, and records in smoke_result.json next to this script:
  * CIFAR-10 is in the Hugging Face repository at the config's cifar10_hf_path (the A100 copies it from there);
  * each run's log has one line per epoch, without the authors' per-epoch attacked accuracy ("val adv acc");
  * each run's run_info.json records per_epoch_adv_eval as the config sets it, and ckpt_train.py's version.

From the repository root, with HF_TOKEN set (on Kaggle: GPU T4, Internet on, the HF_TOKEN secret attached;
clone the repository at the branch first):
  python scripts/set_b/week2_c5/smoke_check.py
"""

import json
import os
import subprocess
import sys
import time
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
SMOKE_EPOCHS = 2                       # launch_a100.py --smoke trains this many


def hf_token() -> str:
    token = os.environ.get("HF_TOKEN")
    if not token:
        try:
            from kaggle_secrets import UserSecretsClient
            token = UserSecretsClient().get_secret("HF_TOKEN")
        except ImportError:
            pass
    if not token:
        sys.exit("set HF_TOKEN in the environment (on Kaggle: attach the HF_TOKEN secret)")
    os.environ["HF_TOKEN"] = token
    return token


def main() -> None:
    conf = tomllib.loads((HERE / "a100.toml").read_text(encoding="utf-8"))
    token = hf_token()
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    from huggingface_hub import HfApi

    head = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=False).stdout.strip() or None
    result = {"repo_commit": head, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    # 1. CIFAR-10 in the Hugging Face repository
    hf_path = conf["storage"]["cifar10_hf_path"]
    files = HfApi(token=token).list_repo_files(conf["storage"]["hf_repo"])
    cifar = sorted(f.removeprefix(hf_path + "/") for f in files if f.startswith(hf_path + "/"))
    result["cifar10_in_hf_repo"] = {"path": hf_path, "files": cifar, "ok": "test_batch" in cifar}
    print("CIFAR-10 in the repo:", cifar, flush=True)

    # 2. the smoke run, exactly as on the A100
    work = Path(conf["storage"]["work_dir"]).expanduser()
    t0 = time.time()
    launch = subprocess.run([sys.executable, str(HERE / "launch_a100.py"), "--smoke"], check=False)
    result["launcher_exit_code"] = launch.returncode
    result["seconds"] = round(time.time() - t0)

    # 3. the logs and run_info.json of this smoke run
    want = conf["training"]["per_epoch_adv_eval"]
    runs = []
    for log in sorted((work / "logs").glob("eps_*_run_*.log")):
        if log.stat().st_mtime < t0:
            continue                                  # an older run's log
        epochs = [x for x in log.read_text(encoding="utf-8").splitlines() if x.startswith("Epoch ")]
        runs.append({"log": log.name, "epoch_lines": epochs, "epochs": len(epochs),
                     "val_adv_acc_in_log": any("val adv acc" in x for x in epochs)})
    infos = {}
    for info in (work / "runs" / "smoke_test").rglob("run_info.json"):
        if info.stat().st_mtime >= t0:
            d = json.loads(info.read_text(encoding="utf-8"))
            infos[f"eps_{d['epsilon']}_run_{d['run']}.log"] = d
    for r in runs:
        d = infos.get(r["log"], {})
        r["run_info"] = {k: d.get(k) for k in ("epsilon", "run", "per_epoch_adv_eval", "ckpt_train", "gpu",
                                                "torch", "allow_tf32", "repo_commit")}
        r["ok"] = (r["epochs"] == SMOKE_EPOCHS and not r["val_adv_acc_in_log"]
                   and d.get("per_epoch_adv_eval") == want)
    result["per_epoch_adv_eval_config"] = want
    result["runs"] = runs
    result["ok"] = (result["cifar10_in_hf_repo"]["ok"] and launch.returncode == 0 and len(runs) > 0
                    and all(r["ok"] for r in runs))

    out = HERE / "smoke_result.json"
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    for r in runs:
        print(f"{r['log']}: {r['epochs']} epoch lines, 'val adv acc' in log: {r['val_adv_acc_in_log']}, "
              f"per_epoch_adv_eval: {r['run_info']['per_epoch_adv_eval']} -> {'ok' if r['ok'] else 'NOT OK'}")
    print("smoke check:", "PASSED" if result["ok"] else "FAILED", "->", out)
    sys.exit(0 if result["ok"] else 1)


if __name__ == "__main__":
    main()
