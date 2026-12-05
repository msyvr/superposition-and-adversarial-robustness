"""X3's source dictionary and three synthetic sets (week 7, B1 and B2).

Written by team iuha (Track B). Settings are config.toml's [x3]; the constructions are src/iuha/x3.py.

  B1  The source: P5's stored layer4.1 activations of set (b)'s epsilon = 0 run 0 (clean inputs, 10,000 test
      images) and P5's seed-1005 l1 autoencoder, fit with count.py's settings. No new extraction or fit: both are
      downloaded at a pinned revision and checked against their SHA-256. D is the tied decoder; z = relu(W x + b).
  B2  x' = D'z over the atoms that fire on at least one row, for D' = D (x-hat, the baseline), 2D, the nearest
      equal-norm tight frame, and D less a random quarter of its columns.

Each set is saved as P5's activations are ({"activations": [N, C, P] float32, ...}) and uploaded to the team's
private Hugging Face repository under [x3].hf_prefix, with D' and the column indices in dictionaries.pt. An upload
never overwrites a different file. construction.json records every hash, norm and the frame's convergence; it is
the one file committed (scripts/x3/week7_b2/construction.json). No count or TopK error is computed here.

  HF_TOKEN=... uv run --with huggingface_hub python scripts/x3/week7_b2/construct.py --work /tmp/x3 --out out
On Kaggle it runs as the kernel's construct stage (scripts/x3/build_kernel.py).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import torch

from iuha import x3
from iuha.config import load
from iuha.measures import count

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SETS = ("xhat", "double", "tight_frame", "drop")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def commit() -> str:
    env = os.environ.get("IUHA_REPO_COMMIT")
    if env:
        return env
    return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()


def fetch(cfg: dict, key: str, work: Path, token: str) -> Path:
    """One source file at the pinned revision, checked against its SHA-256."""
    from huggingface_hub import hf_hub_download
    path = Path(hf_hub_download(cfg["hf_repo"], cfg[f"{key}_hf_path"], revision=cfg["source_hf_revision"],
                                token=token, local_dir=work / "source"))
    if sha256(path) != cfg[f"{key}_sha256"]:
        sys.exit(f"{cfg[f'{key}_hf_path']} does not match its SHA-256")
    return path


def changed_dictionaries(cfg: dict, d_live: torch.Tensor):
    """{set: (D', positions within the firing columns)} and the tight frame's record."""
    every = torch.arange(d_live.shape[1])
    frame, record = x3.nearest_equal_norm_tight_frame(d_live, cfg["frame_iterations"], cfg["frame_tolerance"])
    if not record["converged"]:
        sys.exit(f"the tight frame did not converge: {record}")
    kept, dropped = x3.drop_columns(d_live.shape[1], cfg["drop_fraction"], cfg["drop_seed"])
    sets = {"xhat": (d_live, every), "double": (x3.scaled(d_live, cfg["scale"]), every),
            "tight_frame": (frame, every), "drop": (d_live[:, kept], kept)}
    return sets, record, dropped


def squared_gap(a: torch.Tensor, b: torch.Tensor, chunk: int = 1000) -> float:
    """sum((a - b)^2) / sum(b^2), in float64."""
    num = den = 0.0
    for i in range(0, a.shape[0], chunk):
        x, y = a[i:i + chunk].double(), b[i:i + chunk].double()
        num += (x - y).pow(2).sum().item()
        den += y.pow(2).sum().item()
    return num / den


def build(cfg: dict, acts: torch.Tensor, state: dict, work: Path):
    """Write the four sets and dictionaries.pt into work/sets; return the record of what was built."""
    w, b = state["encoder.weight"], state["encoder.bias"]
    live = x3.firing_columns(acts, w, b)
    sets, frame, dropped = changed_dictionaries(cfg, x3.dictionary(state)[:, live])
    out_dir = work / "sets"
    out_dir.mkdir(parents=True, exist_ok=True)
    source_norm = count.mean_activation_norm(acts)
    record = {"atoms": int(w.shape[0]), "atoms_firing": len(live), "dropped_columns": len(dropped),
              "tight_frame": frame, "source_mean_norm": source_norm, "sets": {}}
    xhat = x3.synthesize(acts, w, b, live, sets["xhat"][0])            # SETS starts with the baseline
    xhat_norm = count.mean_activation_norm(xhat)
    for name in SETS:
        d_prime, cols = sets[name]
        x_new = xhat if name == "xhat" else x3.synthesize(acts, w, b, live[cols], d_prime)
        path = out_dir / f"{name}.pt"
        torch.save({"activations": x_new, "layout": "[N, C, P]", "layer": cfg["layer"], "model": cfg["model"],
                    "set": name, "source_sae_seed": cfg["sae_seed"]}, path)
        norm = count.mean_activation_norm(x_new)
        record["sets"][name] = {"sha256": sha256(path), "mean_norm": norm, "norm_over_xhat": norm / xhat_norm,
                                "squared_gap_to_xhat": squared_gap(x_new, xhat)}
    record["xhat_squared_gap_to_source"] = squared_gap(xhat, acts)
    torch.save({"firing_columns": live, "dropped_positions": dropped,
                **{name: sets[name][0] for name in SETS}}, out_dir / "dictionaries.pt")
    record["dictionaries_sha256"] = sha256(out_dir / "dictionaries.pt")
    return record


def same_file(remote_item, local: Path) -> bool:
    """Whether a Hub file is byte-identical to `local`: LFS files by SHA-256, small files by git's blob SHA-1."""
    lfs = remote_item.lfs
    if lfs:
        return (lfs.sha256 if hasattr(lfs, "sha256") else lfs["sha256"]) == sha256(local)
    data = local.read_bytes()
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == remote_item.blob_id


def upload(cfg: dict, folder: Path, names, token: str) -> None:
    """Upload each file under [x3].hf_prefix unless an identical one is there; never overwrite a different one."""
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    remote = {s.rfilename: s for s in api.model_info(cfg["hf_repo"], files_metadata=True).siblings}
    for name in names:
        target, local = f"{cfg['hf_prefix']}/{name}", folder / name
        if target in remote:
            if not same_file(remote[target], local):
                sys.exit(f"refusing to overwrite a different {target}")
            print(f"{target}: already uploaded", flush=True)
            continue
        api.upload_file(path_or_fileobj=str(local), path_in_repo=target, repo_id=cfg["hf_repo"], repo_type="model",
                        commit_message=f"X3 week 7 B2: {name}")
        print(f"{target}: uploaded", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work", type=Path, required=True, help="scratch folder for downloads and the sets")
    ap.add_argument("--out", type=Path, required=True, help="where construction.json is written")
    args = ap.parse_args()
    cfg = load()["x3"]
    token = os.environ.get("HF_TOKEN") or sys.exit("set HF_TOKEN: the source files are private")
    torch.backends.cuda.matmul.allow_tf32 = cfg["allow_tf32"]
    torch.backends.cudnn.allow_tf32 = cfg["allow_tf32"]
    acts = torch.load(fetch(cfg, "activation", args.work, token), map_location="cpu",
                      weights_only=True)["activations"]
    if list(acts.shape) != cfg["activation_shape"]:
        sys.exit(f"activations are {tuple(acts.shape)}, expected {cfg['activation_shape']}")
    state = torch.load(fetch(cfg, "sae", args.work, token), map_location="cpu", weights_only=True)
    record = build(cfg, acts, state, args.work)
    record.update(config=cfg, commit=commit(), x3_version=x3.VERSION, count_version=count.VERSION,
                  torch=torch.__version__, python=platform.python_version(), device="cpu")
    upload(cfg, args.work / "sets", [f"{name}.pt" for name in SETS] + ["dictionaries.pt"], token)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "construction.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    upload(cfg, args.out, ["construction.json"], token)
    print(json.dumps({k: record[k] for k in ("atoms_firing", "dropped_columns", "xhat_squared_gap_to_source")}),
          flush=True)


if __name__ == "__main__":
    main()
