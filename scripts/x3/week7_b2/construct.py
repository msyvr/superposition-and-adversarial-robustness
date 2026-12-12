"""X3's source dictionary and three synthetic sets (week 7, B1 and B2).

Written by team iuha (Track B). Settings are config.toml's [x3]; the constructions are src/iuha/x3.py.

  B1  The source: P5's stored layer4.1 activations of set (b)'s epsilon = 0 run 0 (clean inputs, 10,000 test
      images) and P5's seed-1005 l1 autoencoder, fit with count.py's settings. No new extraction or fit: both are
      downloaded at a pinned revision and checked against their SHA-256. D is the tied decoder; z = relu(W x + b).
  B2  x' = D'z over the atoms that fire on at least one row, for D' = D (x-hat, the baseline), 2D, the nearest
      tight frame with D's own column norms, and D less a random quarter of its columns.

Each set is saved as P5's activations are ({"activations": [N, C, P] float32, ...}). The four sets, D' and the
column indices (dictionaries.pt), and construction.json, which records every hash, norm and the frame's
convergence, are published to the team's private Hugging Face repository under [x3].hf_prefix in one commit
(src/iuha/x3_hub.py), never overwriting a different file. If construction.json is already there, it is reused only
if it was built from the current recipe (the same [x3] settings and source pins, and byte-identical x3.py,
count.py and construct.py) and the published sets match its hashes; then nothing is rebuilt. A construction
published from a different recipe stops the run: a changed construction goes under a new [x3].hf_prefix.
construction.json is the one file committed to git (scripts/x3/week7_b2/construction.json). No count or TopK error
is computed here.

  HF_TOKEN=... uv run --with huggingface_hub python scripts/x3/week7_b2/construct.py --work /tmp/x3 --out out
On Kaggle it runs as the kernel's construct stage (scripts/x3/build_kernel.py).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import torch

from iuha import x3, x3_hub
from iuha.config import load
from iuha.measures import count

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SETS = ("xhat", "double", "tight_frame", "drop")
SOURCES = ("src/iuha/x3.py", "src/iuha/measures/count.py", "scripts/x3/week7_b2/construct.py")   # they decide every x'
PUBLISHED = (*(f"{name}.pt" for name in SETS), "dictionaries.pt", "construction.json")


def commit() -> str:
    env = os.environ.get("IUHA_REPO_COMMIT")
    if env:
        return env
    return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()


def construction_config(cfg: dict) -> dict:
    """[x3] as the construction used it; week 8's [x3.measure] is not part of the construction."""
    return {k: v for k, v in cfg.items() if k != "measure"}


def recipe(cfg: dict) -> dict:
    """What decides the published files: [x3]'s settings and source pins, and the code that builds from them.

    The code is identified by the SHA-256 of each file in SOURCES, so an edit that leaves the version strings alone
    still makes a different recipe; the version strings are kept beside the hashes because they can be read.
    """
    return {"config": construction_config(cfg), "sources": {name: x3_hub.sha256(ROOT / name) for name in SOURCES},
            "x3_version": x3.VERSION, "count_version": count.VERSION}


def recipe_differences(record: dict, cfg: dict) -> list[str]:
    """The recipe entries on which a construction.json differs from the current recipe; empty if it has none."""
    current = json.loads(json.dumps(recipe(cfg)))                      # as construction.json stores it
    missing = object()
    differences = []
    for key, value in current.items():
        saved = record.get(key, missing)
        if isinstance(value, dict) and isinstance(saved, dict):
            differences += [f"{key}.{k}" for k in sorted(value.keys() | saved.keys())
                            if value.get(k, missing) != saved.get(k, missing)]
        elif saved != value:
            differences.append(key)
    return differences


def manifest(built: dict, cfg: dict) -> dict:
    """construction.json: what build() made, the recipe it was made from, and where it ran."""
    return {**built, **recipe(cfg), "commit": commit(), "torch": torch.__version__,
            "python": platform.python_version(), "device": "cpu"}


def fetch(cfg: dict, key: str, work: Path, token: str) -> Path:
    """One source file at the pinned revision, checked against its SHA-256."""
    from huggingface_hub import hf_hub_download
    path = Path(hf_hub_download(cfg["hf_repo"], cfg[f"{key}_hf_path"], revision=cfg["source_hf_revision"],
                                token=token, local_dir=work / "source"))
    if x3_hub.sha256(path) != cfg[f"{key}_sha256"]:
        sys.exit(f"{cfg[f'{key}_hf_path']} does not match its SHA-256")
    return path


def changed_dictionaries(cfg: dict, d_live: torch.Tensor):
    """{set: (D', positions within the firing columns)}, the tight frame's record, and the dropped positions."""
    every = torch.arange(d_live.shape[1])
    frame, record = x3.nearest_tight_frame_keeping_norms(d_live, cfg["frame_iterations"], cfg["frame_tolerance"],
                                                         cfg["frame_tightness"])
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


def build(cfg: dict, acts: torch.Tensor, state: dict, work: Path) -> dict:
    """Write the four sets and dictionaries.pt into work/sets; return the record of what was built."""
    w, b = state["encoder.weight"], state["encoder.bias"]
    live = x3.firing_columns(acts, w, b)
    sets, frame, dropped = changed_dictionaries(cfg, x3.dictionary(state)[:, live])
    out_dir = work / "sets"
    out_dir.mkdir(parents=True, exist_ok=True)
    record = {"atoms": int(w.shape[0]), "atoms_firing": len(live), "dropped_columns": len(dropped),
              "tight_frame": frame, "source_mean_norm": count.mean_activation_norm(acts), "sets": {}}
    xhat = x3.synthesize(acts, w, b, live, sets["xhat"][0])            # SETS starts with the baseline
    xhat_norm = count.mean_activation_norm(xhat)
    for name in SETS:
        d_prime, cols = sets[name]
        x_new = xhat if name == "xhat" else x3.synthesize(acts, w, b, live[cols], d_prime)
        path = out_dir / f"{name}.pt"
        torch.save({"activations": x_new, "layout": "[N, C, P]", "layer": cfg["layer"], "model": cfg["model"],
                    "set": name, "source_sae_seed": cfg["sae_seed"]}, path)
        norm = count.mean_activation_norm(x_new)
        record["sets"][name] = {"sha256": x3_hub.sha256(path), "mean_norm": norm, "norm_over_xhat": norm / xhat_norm,
                                "squared_gap_to_xhat": squared_gap(x_new, xhat)}
    record["xhat_squared_gap_to_source"] = squared_gap(xhat, acts)
    torch.save({"firing_columns": live, "dropped_positions": dropped,
                **{name: sets[name][0] for name in SETS}}, out_dir / "dictionaries.pt")
    record["dictionaries_sha256"] = x3_hub.sha256(out_dir / "dictionaries.pt")
    return record


def already_built(record: dict, remote: dict) -> bool:
    """Whether every published set and dictionaries.pt matches construction.json's hashes."""
    expected = {**{f"{n}.pt": record["sets"][n]["sha256"] for n in SETS}, "dictionaries.pt": record["dictionaries_sha256"]}
    for name, sha in expected.items():
        item = remote.get(name)
        lfs = item.lfs if item is not None else None
        if not lfs or (lfs["sha256"] if isinstance(lfs, dict) else lfs.sha256) != sha:
            return False
    return True


def published_record(api, cfg: dict, work: Path, token: str) -> dict | None:
    """construction.json from the Hub if this recipe's construction is complete there; None if nothing is there.

    Exits if a construction is there but was built from a different recipe, or if its sets do not match it: files
    that agree with their own construction.json are not thereby the construction asked for now.
    """
    remote = x3_hub.remote_items(api, cfg["hf_repo"], cfg["hf_prefix"], PUBLISHED)
    if "construction.json" not in remote:
        return None
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(cfg["hf_repo"], f"{cfg['hf_prefix']}/construction.json", token=token,
                           local_dir=work / "published")
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    stale = recipe_differences(record, cfg)
    if stale:
        sys.exit(f"the construction published under {cfg['hf_prefix']} was built from a different recipe "
                 f"(differs in: {', '.join(stale)}). Published files are never overwritten: publish the changed "
                 "construction under a new [x3].hf_prefix")
    if not already_built(record, remote):
        sys.exit("construction.json is published but the sets on the Hub do not match it")
    return record


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work", type=Path, required=True, help="scratch folder for downloads and the sets")
    ap.add_argument("--out", type=Path, required=True, help="where construction.json is written")
    args = ap.parse_args()
    from huggingface_hub import CommitOperationAdd, HfApi
    cfg = load()["x3"]
    token = os.environ.get("HF_TOKEN") or sys.exit("set HF_TOKEN: the source files are private")
    api = HfApi(token=token)
    args.out.mkdir(parents=True, exist_ok=True)
    record = published_record(api, cfg, args.work, token)
    if record is None:
        torch.backends.cuda.matmul.allow_tf32 = cfg["allow_tf32"]
        torch.backends.cudnn.allow_tf32 = cfg["allow_tf32"]
        acts = torch.load(fetch(cfg, "activation", args.work, token), map_location="cpu",
                          weights_only=True)["activations"]
        if list(acts.shape) != cfg["activation_shape"]:
            sys.exit(f"activations are {tuple(acts.shape)}, expected {cfg['activation_shape']}")
        state = torch.load(fetch(cfg, "sae", args.work, token), map_location="cpu", weights_only=True)
        record = manifest(build(cfg, acts, state, args.work), cfg)
        sets_dir = args.work / "sets"
        (sets_dir / "construction.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
        result = x3_hub.publish(api, CommitOperationAdd, cfg["hf_repo"], cfg["hf_prefix"], sets_dir, PUBLISHED,
                                "X3 week 7 B2: the source dictionary and three synthetic sets")
        print(f"published: {result}", flush=True)
    else:
        print("already built: the published construction is this recipe's, and its sets match it", flush=True)
    (args.out / "construction.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: record[k] for k in ("atoms_firing", "dropped_columns", "xhat_squared_gap_to_source")}),
          flush=True)


if __name__ == "__main__":
    main()
