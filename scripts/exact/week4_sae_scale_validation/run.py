"""One supplementary c=3 scale/penalty test. Scientific fitting is gated.

Stages: inspect, references, predict, targets, report. Large artifacts stay in
--work and optionally HF. Only a numerical forecast is committed in this task.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime as dt
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
from pathlib import Path

from iuha.config import load
from iuha.measures import count

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TASK = HERE.relative_to(ROOT).as_posix()
FORECAST = f"{TASK}/forecast.json"
AUTHORIZATION = f"{TASK}/authorization.json"
USER_AUTHORIZATION = f"{TASK}/user_execution_authorization.json"
SOURCE_FILES = [f"{TASK}/run.py", "src/iuha/measures/count.py"]
COUNT_REVISION = HERE / "count_source_revision_2026-12-19.json"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_sha(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_new(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")


def utc():
    return dt.datetime.now(dt.UTC).isoformat()


def git(*args, root=ROOT):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def committed_json(commit, path, root=ROOT):
    return json.loads(git("show", f"{commit}:{path}", root=root))


def protocol(config=None):
    cfg = load()["exact"]["week4_sae_scale_validation"] if config is None else config
    if cfg["seeds"] != [1001, 1002, 1003, 1004, 1005]:
        raise ValueError("The one five-seed comparison is fixed")
    if cfg["scale"] != 3.0 or cfg["target_lambda"] != 0.1 or cfg["relative_tolerance"] != 0.05:
        raise ValueError("The one c=3 comparison and its gate are fixed")
    if cfg["seeds"] != load()["seeds"]["p5_autoencoder"]:
        raise ValueError("P5 seed configuration differs")
    if cfg["autoencoder"] != dataclasses.asdict(count.AEConfig()):
        raise ValueError("Shared SAE defaults changed; review a new protocol")
    count_source_state(cfg)
    return cfg


def count_source_state(cfg, path=None, revision_file=None):
    """'pinned' if count.py is the November 3 pin; 'revised' if it is the current source of the dated revision record
    (count_source_revision_2026-12-19.json, #107: output bit for bit the same); anything else raises."""
    current = source_sha(path or ROOT / "src/iuha/measures/count.py")
    if current == cfg["count_sha256"]:
        return "pinned"
    revision_file = Path(revision_file or COUNT_REVISION)
    if revision_file.exists():
        rev = json.loads(revision_file.read_text(encoding="utf-8"))
        if (rev.get("previous_count_sha256") == cfg["count_sha256"] and rev.get("current_count_sha256") == current
                and rev.get("protocol_sha256") == digest(cfg)):
            return "revised"
    raise ValueError("Shared count.py differs from the reviewed source pin")


def require_execution_authority(cfg, path=None, revision_file=None):
    """Fitting, prediction and reporting run only on the pinned source: the revision record authorizes no execution."""
    if count_source_state(cfg, path, revision_file) == "revised":
        rev = json.loads(Path(revision_file or COUNT_REVISION).read_text(encoding="utf-8"))
        if not rev.get("execution_authorization"):
            raise ValueError("count.py is the dated revision's source (#107); executing this protocol on it needs an "
                             "execution authorization of its own")


def check_approval(cfg, commit, root=ROOT, execution_mode="reviewed-main"):
    """Validate the exact source/protocol and the stated execution authority.

    This validates the record; it does not independently verify the review URL
    or absence of private runs. Those are human responsibilities in the README.
    """
    if not commit:
        raise ValueError("An execution protocol commit is required before fitting")
    full = git("rev-parse", f"{commit}^{{commit}}", root=root)
    if execution_mode == "reviewed-main":
        subprocess.run(["git", "-C", str(root), "merge-base", "--is-ancestor", full, "origin/main"], check=True)
    elif execution_mode != "user-authorized-branch":
        raise ValueError("Unknown execution authority")
    subprocess.run(["git", "-C", str(root), "merge-base", "--is-ancestor", full, "HEAD"], check=True)
    for name in SOURCE_FILES:
        frozen = subprocess.check_output(["git", "-C", str(root), "show", f"{full}:{name}"])
        if frozen.replace(b"\r\n", b"\n") != (root / name).read_bytes().replace(b"\r\n", b"\n"):
            raise ValueError(f"Source changed after the execution protocol commit: {name}")
    import tomllib
    frozen_cfg = tomllib.loads(git("show", f"{full}:config.toml", root=root))["exact"]["week4_sae_scale_validation"]
    if frozen_cfg != cfg:
        raise ValueError("Protocol configuration differs from the execution commit")
    if execution_mode == "user-authorized-branch":
        auth = committed_json(full, USER_AUTHORIZATION, root=root)
        if auth.get("user_authorized") is not True or auth.get("protocol_sha256") != digest(cfg):
            raise ValueError("Explicit user authority for this exact protocol is missing")
        if auth.get("mentor_approval_received") is not False or auth.get("owner_confirmation_received") is not False:
            raise ValueError("Branch authority must not fabricate mentor approval or an owner attestation")
        if auth.get("team_review_status") != "pending" or not auth.get("instruction_excerpt_as_reported_by_parent"):
            raise ValueError("The authority and pending team review must be disclosed")
        audit = committed_json(full, f"{TASK}/hf_execution_audit.json", root=root)
        if audit.get("matching_c3_or_reference_or_followup_paths") != [] or not audit.get("revision"):
            raise ValueError("The pre-execution accessible HF audit is not clear")
        return full, auth
    auth = committed_json(full, AUTHORIZATION, root=root)
    if auth.get("protocol_sha256") != digest(cfg) or auth.get("approved") is not True:
        raise ValueError("Missing reviewed authorization for this exact protocol")
    for key in ("mentor_review_url", "owner_name", "owner_confirmation_utc", "hf_snapshot_revision"):
        if not isinstance(auth.get(key), str) or not auth[key].strip():
            raise ValueError(f"Missing authorization evidence: {key}")
    if auth.get("reference_unseen") is not True or auth.get("target_unseen") is not True:
        raise ValueError("Owner must attest both reference and target are unseen")
    if auth.get("hf_matching_paths") != []:
        raise ValueError("HF snapshot must have no existing matching fits")
    return full, auth


def validate_record(cfg, path, stage, seed, protocol_commit):
    scale = 1.0 if stage == "references" else cfg["scale"]
    lam = cfg["target_lambda"] / cfg["scale"] if stage == "references" else cfg["target_lambda"]
    record = json.loads(path.read_text(encoding="utf-8"))
    if (record["seed"], record["scale"], record["lambda"]) != (seed, scale, lam):
        raise ValueError("Incorrect seed, scale or full-precision penalty")
    if record["protocol_commit"] != protocol_commit or record["protocol_sha256"] != digest(cfg):
        raise ValueError("Fit was produced under another protocol")
    if record["activation_sha256"] != cfg["activation_sha256"]:
        raise ValueError("Fit input provenance differs")
    expected_cfg = {**cfg["autoencoder"], "l1_lambda": lam}
    if record["ae_config"] != expected_cfg or record["count_sha256"] != cfg["count_sha256"]:
        raise ValueError("Fit SAE recipe or source differs")
    if (record["matmul_allow_tf32"], record["cudnn_allow_tf32"]) != (cfg["allow_tf32"], cfg["allow_tf32"]):
        raise ValueError("Fit precision flags differ from the fixed protocol")
    if (record["model"], record["layer"], record["shape"]) != (cfg["model"], cfg["layer"], cfg["activation_shape"]):
        raise ValueError("Fit model, layer or activation dimensions differ")
    if not math.isfinite(record["count"]) or record["count"] <= 0:
        raise ValueError("All five counts must be defined and positive")
    if sha(path.with_name("sae.pt")) != record["weights_sha256"]:
        raise ValueError("Weight hash mismatch")
    return record


def configure_precision(cfg):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = cfg["allow_tf32"]
    torch.backends.cudnn.allow_tf32 = cfg["allow_tf32"]


def validate_records(cfg, work, stage, protocol_commit):
    paths = []
    for seed in cfg["seeds"]:
        path = Path(work) / stage / f"seed_{seed}" / "fit.json"
        paths.append((path, validate_record(cfg, path, stage, seed, protocol_commit)))
    return paths


def forecast_from_references(cfg, work, protocol_commit):
    records = validate_records(cfg, work, "references", protocol_commit)
    modes = {r.get("execution_mode", "reviewed-main") for _, r in records}
    if len(modes) != 1:
        raise ValueError("Reference fits mix execution authorities")
    mode = modes.pop()
    return {
        "created_utc": utc(), "kind": "reference-fit-assisted; not original X5",
        "protocol_commit": protocol_commit, "protocol_sha256": digest(cfg),
        "scale": cfg["scale"], "target_lambda": cfg["target_lambda"],
        "reference_lambda": cfg["target_lambda"] / cfg["scale"],
        "predicted_mean_count": statistics.mean(r["count"] for _, r in records),
        "relative_tolerance": cfg["relative_tolerance"], "denominator": "predicted reference mean",
        "activation_sha256": cfg["activation_sha256"],
        "execution_mode": mode,
        "team_review_status": "pending" if mode == "user-authorized-branch" else "reviewed",
        "references": [{"seed": r["seed"], "count": r["count"], "fit_sha256": sha(p),
                        "weights_sha256": r["weights_sha256"]} for p, r in records],
        "target_records_read_by_predictor": False,
    }


def prediction_gate(cfg, work, protocol_commit, prediction_commit, root=ROOT):
    if not prediction_commit:
        raise ValueError("Targets require the numerical forecast commit")
    full = git("rev-parse", f"{prediction_commit}^{{commit}}", root=root)
    subprocess.run(["git", "-C", str(root), "merge-base", "--is-ancestor", protocol_commit, full], check=True)
    subprocess.run(["git", "-C", str(root), "merge-base", "--is-ancestor", full, "HEAD"], check=True)
    forecast = committed_json(full, FORECAST, root=root)
    expected = forecast_from_references(cfg, work, protocol_commit)
    for key in expected:
        if key != "created_utc" and forecast.get(key) != expected[key]:
            raise ValueError(f"Committed forecast differs from verified references: {key}")
    return full, forecast


@contextlib.contextmanager
def run_lock(work, stage):
    path = Path(work) / f".{stage}.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    try:
        yield
    finally:
        path.unlink()


def fit_stage(cfg, work, activation_file, device, stage, protocol_commit, prediction_commit=None, upload=False,
              execution_mode="reviewed-main"):
    import torch
    configure_precision(cfg)
    if upload and not os.environ.get("HF_TOKEN"):
        raise ValueError("Configure HF_TOKEN privately before fitting with upload")
    remote = remote_files(cfg) if upload else {}
    if sha(activation_file) != cfg["activation_sha256"]:
        raise ValueError("Activation hash differs from the existing P5 inputs")
    acts = torch.load(activation_file, map_location="cpu", weights_only=True)["activations"]
    if list(acts.shape) != cfg["activation_shape"]:
        raise ValueError("Activation dimensions differ")
    scale = 1.0 if stage == "references" else cfg["scale"]
    lam = cfg["target_lambda"] / cfg["scale"] if stage == "references" else cfg["target_lambda"]
    ae_cfg = count.AEConfig(**{**cfg["autoencoder"], "l1_lambda": lam})
    x, _ = count.apply_condition(acts * scale, "raw")
    for seed in cfg["seeds"]:
        dest = Path(work) / stage / f"seed_{seed}"
        if dest.exists():
            # Never overwrite a partial/failed or unexplained previous fit.
            if not (dest / "fit.json").exists():
                raise ValueError(f"Partial fit needs review before reuse: {dest}")
            validate_record(cfg, dest / "fit.json", stage, seed, protocol_commit)
            if upload:
                upload_files(cfg, dest, stage, seed)
            continue
        remote_prefix = f"{cfg['hf_prefix']}/{stage}/seed_{seed}/"
        if any(name.startswith(remote_prefix) for name in remote):
            raise ValueError("Remote fit already exists: retrieve/verify it instead of fitting a duplicate")
        dest.mkdir(parents=True)
        try:
            rows = count.draw_fit_rows(x, ae_cfg.n_fit_rows, seed)
            dictionary_size = int(acts.shape[1] * ae_cfg.expansion)
            sae, fit = count.fit_autoencoder(rows, dictionary_size, seed, ae_cfg, torch.device(device))
            value, entropy, alive = count.count_from_atom_totals(count.atom_totals(sae, x, torch.device(device)))
            torch.save({k: v.cpu() for k, v in sae.state_dict().items()}, dest / "sae.pt")
            write_new(dest / "fit.json", {
                "created_utc": utc(), "stage": stage, "seed": seed, "scale": scale, "lambda": lam,
                "count": value, "entropy": entropy, "atoms_firing": alive, "fit": fit,
                "ae_config": dataclasses.asdict(ae_cfg), "protocol_commit": protocol_commit,
                "execution_mode": execution_mode,
                "team_review_status": "pending" if execution_mode == "user-authorized-branch" else "reviewed",
                "protocol_sha256": digest(cfg), "prediction_commit": prediction_commit,
                "activation_sha256": cfg["activation_sha256"], "count_sha256": cfg["count_sha256"],
                "weights_sha256": sha(dest / "sae.pt"), "torch": torch.__version__,
                "python": platform.python_version(), "device": str(device),
                "gpu": torch.cuda.get_device_name(device) if str(device).startswith("cuda") else None,
                "count_version": count.VERSION,
                "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                "model": cfg["model"], "layer": cfg["layer"], "shape": list(acts.shape),
            })
            if upload:
                upload_files(cfg, dest, stage, seed)
        except Exception as exc:
            write_new(dest / "failure.json", {"created_utc": utc(), "exception": type(exc).__name__, "message": str(exc)})
            raise
    records = validate_records(cfg, work, stage, protocol_commit)
    manifest = {"stage": stage, "protocol_commit": protocol_commit, "protocol_sha256": digest(cfg),
                "execution_mode": execution_mode,
                "team_review_status": "pending" if execution_mode == "user-authorized-branch" else "reviewed",
                "fits": [{"seed": r["seed"], "fit_sha256": sha(p), "weights_sha256": r["weights_sha256"]}
                         for p, r in records]}
    path = Path(work) / f"{stage}_manifest.json"
    if not path.exists():
        write_new(path, manifest)
    elif json.loads(path.read_text()) != manifest:
        raise ValueError("Retained manifest differs from current fit artifacts")
    if upload:
        upload_files(cfg, Path(work), stage, None)


def remote_files(cfg):
    from huggingface_hub import HfApi
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise ValueError("HF_TOKEN must be configured privately for upload")
    api = HfApi(token=token)
    return {item.rfilename: item for item in api.model_info(cfg["hf_repo"], files_metadata=True).siblings}


def upload_files(cfg, dest, stage, seed):
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ["HF_TOKEN"])
    remote = remote_files(cfg)
    names = ("sae.pt", "fit.json") if seed is not None else (f"{stage}_manifest.json",)
    for name in names:
        target = f"{cfg['hf_prefix']}/{stage}/seed_{seed}/{name}" if seed is not None else f"{cfg['hf_prefix']}/{name}"
        if target in remote:
            item, data = remote[target], (dest / name).read_bytes()
            if item.lfs:
                expected = item.lfs.sha256 if hasattr(item.lfs, "sha256") else item.lfs["sha256"]
                matches = hashlib.sha256(data).hexdigest() == expected
            else:
                # Git's blob object ID for small non-LFS JSON files.
                matches = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == item.blob_id
            if not matches:
                raise ValueError("Refusing to overwrite a different remote artifact")
            continue
        api.upload_file(path_or_fileobj=str(dest / name), path_in_repo=target,
                        repo_id=cfg["hf_repo"], repo_type="model", commit_message=f"Supplementary c3 {stage} {'manifest' if seed is None else f'seed {seed}'}")


def replay_counts(cfg, work, activation_file, stage, protocol_commit, device="cpu"):
    """Independent inference replay before prediction/report, never training."""
    import torch
    configure_precision(cfg)
    if sha(activation_file) != cfg["activation_sha256"]:
        raise ValueError("Replay requires the same hashed P5 activations")
    acts = torch.load(activation_file, map_location="cpu", weights_only=True)["activations"]
    if list(acts.shape) != cfg["activation_shape"]:
        raise ValueError("Replay activation dimensions differ")
    x = acts if stage == "references" else acts * cfg["scale"]
    discrepancies = []
    for path, record in validate_records(cfg, work, stage, protocol_commit):
        state = torch.load(path.with_name("sae.pt"), map_location="cpu", weights_only=True)
        sae = count.TiedSAE(acts.shape[1], state["encoder.weight"].shape[0]).to(device)
        sae.load_state_dict(state)
        value, _, _ = count.count_from_atom_totals(count.atom_totals(sae, x, device))
        error = abs(value - record["count"])
        if error > cfg["count_replay_absolute_tolerance"]:
            raise ValueError("Replayed count differs from the retained fit")
        discrepancies.append({"seed": record["seed"], "absolute_count_difference": error})
    return discrepancies


def report(cfg, work, protocol_commit, prediction_commit):
    prediction_commit, forecast = prediction_gate(cfg, work, protocol_commit, prediction_commit)
    targets = validate_records(cfg, work, "targets", protocol_commit)
    if any(r["prediction_commit"] != prediction_commit for _, r in targets):
        raise ValueError("Every target fit must cite the committed forecast")
    if any(r.get("execution_mode", "reviewed-main") != forecast["execution_mode"] for _, r in targets):
        raise ValueError("Targets and references cite different execution authorities")
    observed = statistics.mean(r["count"] for _, r in targets)
    predicted = forecast["predicted_mean_count"]
    residuals = [{"seed": r["seed"], "reference_count": ref["count"], "target_count": r["count"],
                  "relative_residual": (r["count"] - ref["count"]) / ref["count"]}
                 for (_, r), ref in zip(targets, forecast["references"])]
    return {"created_utc": utc(), "protocol_commit": protocol_commit, "prediction_commit": prediction_commit,
            "execution_mode": forecast["execution_mode"], "team_review_status": forecast["team_review_status"],
            "predicted_mean": predicted, "observed_mean": observed,
            "absolute_relative_error": abs(observed - predicted) / predicted,
            "relative_tolerance": cfg["relative_tolerance"],
            "passed": abs(observed - predicted) / predicted <= cfg["relative_tolerance"],
            "paired_seed_residuals": residuals, "scope": "One CNN/layer; five SAE seeds; no P3 or old X5 rescue"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("inspect", "references", "predict", "targets", "report"))
    ap.add_argument("--work", type=Path, default=ROOT / "results/week4_sae_scale_validation")
    ap.add_argument("--activations", type=Path)
    ap.add_argument("--protocol-commit")
    ap.add_argument("--execution-mode", choices=("reviewed-main", "user-authorized-branch"), default="reviewed-main")
    ap.add_argument("--prediction-commit")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--upload", action="store_true")
    args = ap.parse_args()
    cfg = protocol()
    if args.stage == "inspect":
        print(json.dumps({"protocol_sha256": digest(cfg), "reference_lambda": cfg["target_lambda"] / cfg["scale"],
                          "source_count_sha256": cfg["count_sha256"], "count_source_state": count_source_state(cfg),
                          "this_inspection_runs_no_fits": True}, indent=2))
        return
    require_execution_authority(cfg)
    approved, _ = check_approval(cfg, args.protocol_commit, execution_mode=args.execution_mode)
    if args.stage == "predict":
        if (args.work / "targets").exists():
            raise ValueError("A forecast cannot be generated after local target records exist")
        if args.activations is None:
            ap.error("Prediction requires --activations for a no-training reference replay")
        replay_counts(cfg, args.work, args.activations, "references", approved)
        write_new(ROOT / FORECAST, forecast_from_references(cfg, args.work, approved))
    elif args.stage == "report":
        if args.activations is None:
            ap.error("Reporting requires --activations for a no-training target replay")
        replay_counts(cfg, args.work, args.activations, "targets", approved)
        write_new(args.work / "outcome.json", report(cfg, args.work, approved, args.prediction_commit))
    else:
        if args.activations is None:
            ap.error("Fitting requires --activations pointing to the existing hashed P5 file")
        if not args.upload:
            ap.error("Scientific fitting requires --upload so existing remote fits are checked and artifacts preserved")
        prediction = None
        if args.stage == "targets":
            prediction, _ = prediction_gate(cfg, args.work, approved, args.prediction_commit)
        with run_lock(args.work, args.stage):
            fit_stage(cfg, args.work, args.activations, args.device, args.stage, approved, prediction, args.upload,
                      args.execution_mode)


if __name__ == "__main__":
    main()
