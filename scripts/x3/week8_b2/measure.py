"""X3 measured (week 8, B2): both measures on X3's five inputs, and the registered readings.

Written by team iuha (Track B). Settings are config.toml's [x3.measure]; the rule is src/iuha/x3_readings.py; the
registration is docs/prereg.md's "December 5, 2026: X3's expected readings", as revised on December 8. The script
refuses to run unless that revised section is in docs/prereg.md.

Inputs: the source x (P5's activations, pinned revision and SHA-256), and the four sets built in week 7 B2
(x-hat, doubled, tight frame, dropped), each checked against scripts/x3/week7_b2/construction.json. Each input gets
the count (count.py's AEConfig, seeds 1001 and 1002) and the TopK error (topk.py's TopKConfig, k 8, 16 and 32) in
the raw, rescale and standardize conditions; the rescale's reference is the source's mean row norm. x-hat also gets
the count at lambda = 0.05, for the scale-penalty identity. TF32 is off.

  --inputs NAME...  measure these inputs; each result goes to the Hub under [x3.measure].hf_prefix as it finishes,
                    so a rerun continues where it stopped
  --report          read every result from the Hub, apply the registered rule, and write values.csv,
                    x3_readings.json and readings.md to --out
On Kaggle it runs as the kernel's measure stage (scripts/x3/build_kernel.py).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREREG = ROOT / "docs" / "prereg.md"
CONSTRUCTION = HERE.parent / "week7_b2" / "construction.json"
REGISTRATION = "### December 5, 2026: X3's expected readings (week 8 B1"
REVISION = "**Revised December 8, 2026,**"       # the section with the norm-keeping frame and the identity on the mean
PRIMARY_K = 16


def require_registration(prereg: Path = PREREG) -> None:
    text = Path(prereg).read_text(encoding="utf-8")
    if REGISTRATION not in text:
        sys.exit("X3's expected readings are not registered in docs/prereg.md: nothing is measured before they are")
    if REVISION not in text:
        sys.exit("docs/prereg.md holds X3's section as it stood before its December 8 revision: nothing is measured "
                 "before the revised section is in")


# ---------------------------------------------------------------------------
# What is measured, and the registered readings (pure)
# ---------------------------------------------------------------------------
def _count_name(cond, seed, lam=None):
    return f"count_{cond}_seed{seed}.json" if lam is None else f"count_{cond}_lambda{lam:g}_seed{seed}.json"


def result_names(m: dict) -> dict:
    """{input: [result file names]}."""
    seeds, conds = m["autoencoder_seeds"], m["conditions"]
    out = {}
    for name in m["inputs"]:
        names = [_count_name(c, s) for c in conds for s in seeds] + [f"topk_{c}.json" for c in conds]
        if name == "xhat":
            names += [_count_name("raw", s, m["identity_lambda"]) for s in seeds]
        out[name] = names
    return out


def check_complete(results: dict, m: dict) -> None:
    missing = [f"{name}/{f}" for name, files in result_names(m).items() for f in files
               if f not in results.get(name, {})]
    if missing:
        sys.exit(f"results missing: {missing}")


def missing_results(m: dict, present) -> list[str]:
    """The result files not on the Hub, as input/file; `present(input, files)` gives the ones that are."""
    return [f"{name}/{f}" for name, files in result_names(m).items() for f in files if f not in present(name, files)]


def provenance(results: dict) -> dict:
    """The commits and measure versions the results record; more than one version of a measure is refused."""
    every = [(f, r) for files in results.values() for f, r in files.items()]
    versions = {kind: sorted({r.get("version") for f, r in every if f.startswith(kind)}, key=str)
                for kind in ("count", "topk")}
    mixed = [kind for kind, found in versions.items() if len(found) > 1]
    if mixed:
        sys.exit(f"results were measured with more than one version of {' and '.join(mixed)}: {versions}")
    return {"result_commits": sorted({r.get("commit") for _, r in every}, key=str),
            "count_versions": versions["count"], "topk_versions": versions["topk"]}


def check_construction(results: dict, construction_sha256: str) -> None:
    """Every result must have been measured against the committed construction.json, not an earlier build's."""
    stale = [f"{name}/{f}" for name, files in results.items() for f, result in files.items()
             if result.get("construction_sha256") != construction_sha256]
    if stale:
        sys.exit(f"results measured against another construction.json: {stale}. Results are never overwritten: a "
                 "changed construction is measured under a new [x3.measure].hf_prefix")


def _counts(results, name, cond, seeds, lam=None) -> dict:
    return {s: results[name][_count_name(cond, s, lam)]["count"] for s in seeds}


def _topk(results, name, cond, k, seeds) -> dict:
    fits = results[name][f"topk_{cond}.json"]["fits"]
    return {s: next(f["error"] for f in fits if f["k"] == k and f["seed"] == s) for s in seeds}


def values_table(results: dict, m: dict, ks) -> list[dict]:
    """One row per fit."""
    seeds, rows = m["autoencoder_seeds"], []
    for name in m["inputs"]:
        for c in m["conditions"]:
            for s, v in _counts(results, name, c, seeds).items():
                rows.append({"input": name, "measure": "count", "condition": c, "seed": s, "k": "",
                             "lambda": 0.1, "value": v})
            for k in ks:
                for s, v in _topk(results, name, c, k, seeds).items():
                    rows.append({"input": name, "measure": "topk", "condition": c, "seed": s, "k": k,
                                 "lambda": "", "value": v})
    for s, v in _counts(results, "xhat", "raw", seeds, m["identity_lambda"]).items():
        rows.append({"input": "xhat", "measure": "count", "condition": "raw", "seed": s, "k": "",
                     "lambda": m["identity_lambda"], "value": v})
    return rows


def readings(results: dict, m: dict, ks) -> dict:
    """The pipeline check, then each registered expectation (TopK at k = 16 primary) and the identity."""
    from iuha import x3_readings as R
    seeds = m["autoencoder_seeds"]
    source = _counts(results, "source", "raw", seeds)[m["check_seed"]]
    check = R.pipeline_check(source, m["check_count"])
    if not check["met"]:
        return {"pipeline_check": check, "readings": None, "identity": None}
    rows = []
    for name, measure, cond in R.EXPECTED:
        if measure == "count":
            rows.append({**R.classify(name, measure, cond, _counts(results, name, cond, seeds),
                                      _counts(results, "xhat", cond, seeds)), "k": None, "primary": True})
            continue
        for k in ks:
            rows.append({**R.classify(name, measure, cond, _topk(results, name, cond, k, seeds),
                                      _topk(results, "xhat", cond, k, seeds)), "k": k, "primary": k == PRIMARY_K})
    doubled = _counts(results, "double", "raw", seeds)
    half = _counts(results, "xhat", "raw", seeds, m["identity_lambda"])
    identity = {"doubled_raw_count": doubled, "xhat_raw_count_half_lambda": half, **R.identity(doubled, half)}
    return {"pipeline_check": check, "readings": rows, "identity": identity}


# ---------------------------------------------------------------------------
# Measuring (GPU, Hub)
# ---------------------------------------------------------------------------
def _commit() -> str:
    return os.environ.get("IUHA_REPO_COMMIT") or subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


def load_input(cfg: dict, name: str, construction: dict, work: Path, token: str):
    """The source activations or one constructed set, checked against its SHA-256."""
    import torch
    from huggingface_hub import hf_hub_download

    from iuha import x3_hub
    if name == "source":
        repo_path, revision, sha = cfg["activation_hf_path"], cfg["source_hf_revision"], cfg["activation_sha256"]
    else:
        repo_path, revision = f"{cfg['hf_prefix']}/{name}.pt", None
        sha = construction["sets"][name]["sha256"]
    path = Path(hf_hub_download(cfg["hf_repo"], repo_path, revision=revision, token=token, local_dir=work / "inputs"))
    if x3_hub.sha256(path) != sha:
        sys.exit(f"{repo_path} does not match its SHA-256")
    return torch.load(path, map_location="cpu", weights_only=True)["activations"]


def check_gpu(found: str | None, registered: str) -> None:
    """X3 is registered on one GPU type; a fit on another, or on the CPU, would be published and never overwritten."""
    if found != registered:
        sys.exit(f"X3 is registered on {registered}; this device is {found or 'the CPU'}. In the Kaggle editor choose "
                 "the GPU T4 x2 accelerator")


def fit(name: str, file: str, acts, m: dict, ref: float, device):
    """The one result `file` names, as a dict."""
    from iuha.measures import count, topk
    parts = file[:-5].split("_")
    measure, cond = parts[0], parts[1]
    reference = ref if cond == "rescale" else None
    if measure == "topk":
        return topk.model_topk(acts, m["autoencoder_seeds"], topk.K_VALUES, cond, reference, device=device)
    seed = int(parts[-1].removeprefix("seed"))
    cfg = count.AEConfig()
    if "lambda" in file:
        cfg = replace(cfg, l1_lambda=float(parts[2].removeprefix("lambda")))
    return count.measure_count(acts, seed, cond, reference, cfg=cfg, device=device)


def measure_inputs(cfg: dict, names, work: Path, token: str) -> None:
    import torch
    from huggingface_hub import CommitOperationAdd, HfApi

    from iuha import x3_hub
    m, api = cfg["measure"], HfApi(token=token)
    torch.backends.cuda.matmul.allow_tf32 = cfg["allow_tf32"]
    torch.backends.cudnn.allow_tf32 = cfg["allow_tf32"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    check_gpu(torch.cuda.get_device_name(0) if device.type == "cuda" else None, m["gpu"])
    construction = json.loads(CONSTRUCTION.read_text(encoding="utf-8"))
    ref = construction["source_mean_norm"]
    for name in names:
        prefix = f"{m['hf_prefix']}/{name}"
        todo = [f for f in result_names(m)[name] if f not in x3_hub.remote_items(api, cfg["hf_repo"], prefix,
                                                                                    result_names(m)[name])]
        if not todo:
            print(f"{name}: every result is on the Hub", flush=True)
            continue
        acts = load_input(cfg, name, construction, work, token)
        for file in todo:
            result = {**fit(name, file, acts, m, ref, device), "input": name, "reference_norm": ref,
                      "commit": _commit(), "torch": torch.__version__, "python": platform.python_version(),
                      "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                      "tf32": cfg["allow_tf32"], "construction_sha256": x3_hub.sha256(CONSTRUCTION)}
            local = work / "results" / name / file
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
            x3_hub.publish(api, CommitOperationAdd, cfg["hf_repo"], prefix, local.parent, [file], f"X3 {name} {file}")
            print(f"{name}/{file}: done", flush=True)


def report(cfg: dict, work: Path, out: Path, token: str) -> None:
    from huggingface_hub import HfApi, hf_hub_download

    from iuha import x3_hub
    from iuha.measures import topk
    m, api = cfg["measure"], HfApi(token=token)
    missing = missing_results(m, lambda name, files: x3_hub.remote_items(api, cfg["hf_repo"],
                                                                         f"{m['hf_prefix']}/{name}", files))
    if missing:
        sys.exit(f"results missing on the Hub: {missing}")
    results = {name: {f: json.loads(Path(hf_hub_download(cfg["hf_repo"], f"{m['hf_prefix']}/{name}/{f}",
                                                          token=token, local_dir=work / "report")).read_text())
                      for f in files}
               for name, files in result_names(m).items()}
    check_complete(results, m)
    check_construction(results, x3_hub.sha256(CONSTRUCTION))
    rows = values_table(results, m, topk.K_VALUES)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "values.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {**readings(results, m, topk.K_VALUES), "commit": _commit(), **provenance(results),
               "construction_sha256": x3_hub.sha256(CONSTRUCTION),
               "dictionaries_sha256": json.loads(CONSTRUCTION.read_text(encoding="utf-8"))["dictionaries_sha256"]}
    (out / "x3_readings.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    (out / "readings.md").write_text(readings_markdown(summary), encoding="utf-8")


def readings_markdown(summary: dict) -> str:
    check = summary["pipeline_check"]
    lines = ["# X3's readings against their registered expectations", "",
             (f"Pipeline check: source raw count {check['source_count']:.3f} against P5's {check['p5_count']:.3f} "
              f"({check['relative_difference']:+.2%}): {'met' if check['met'] else 'NOT MET, readings withheld'}."),
             ""]
    if summary["readings"] is None:
        return "\n".join(lines) + "\n"
    lines += ["| input | measure | condition | k | expected | change at each seed | reading |",
              "|---|---|---|---|---|---|---|"]
    for r in summary["readings"]:
        k = "" if r["k"] is None else (f"{r['k']}" if r["primary"] else f"{r['k']} (secondary)")
        changes = ", ".join(f"{v:+.5g}" for v in r["changes"].values())
        lines.append(f"| {r['input']} | {r['measure']} | {r['condition']} | {k} | {r['expected']} | {changes} | "
                     f"{r['reading']} |")
    ident = summary["identity"]
    seeds = ", ".join(f"seed {s}: {ident['doubled_raw_count'][s]:.3f} against {ident['xhat_raw_count_half_lambda'][s]:.3f} "
                      f"({ident['relative_difference_at_each_seed'][s]:+.2%})" for s in ident["doubled_raw_count"])
    lines += ["", (f"Scale-penalty identity (doubled raw count against x-hat at half the penalty, two-seed means): "
                   f"{ident['doubled_mean']:.3f} against {ident['half_penalty_mean']:.3f} "
                   f"({ident['relative_difference']:+.2%}): {ident['reading']}. At each seed: {seeds}.")]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--inputs", nargs="+", default=None)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    require_registration()
    from iuha.config import load
    cfg = load()["x3"]
    token = os.environ.get("HF_TOKEN") or sys.exit("set HF_TOKEN: the inputs are private")
    if args.report:
        report(cfg, args.work, args.out, token)
    else:
        measure_inputs(cfg, args.inputs or cfg["measure"]["inputs"], args.work, token)


if __name__ == "__main__":
    main()
