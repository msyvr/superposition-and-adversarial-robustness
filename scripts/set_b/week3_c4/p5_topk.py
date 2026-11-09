"""P5 (week 3, C4), prediction 3: the normalized TopK error at k = 16 does not change with the activations' scale c.

The same activations as P5's count: the epsilon = 0 model's layer4.1 activations on the 10,000 test images
(week3_c4/p5/.../activations_clean.pt on Hugging Face, uploaded by p5_count.py --stage c1), multiplied by c in
{0.5, 1, 2, 4}. At each c, topk.py v2 (PR #37) fits k = 16 on every row at each of P5's five seeds (config.toml
[seeds] p5_autoencoder), in the raw condition: the scale is the variable here, so neither the per-channel
standardization nor the global rescale (which would undo c) is applied. Each fit's error is the fraction of variance
unexplained over every row.

Stages (finished fits are on Hugging Face and are skipped on a rerun):
  --stage fit      the 20 fits (4 scales x 5 seeds). Refuses a topk.py older than v2.
  --stage report   reads them back and writes p5_topk.md, p5_topk.csv and p5_topk_outcome.json: the mean and sd
                   at each c; each c's relative difference from c = 1; and, as a description beside it, the Welch
                   t interval for c = 4 minus c = 0.5. Prediction 3's criterion (docs/prereg.md, dated section of
                   November 8, 2026): every c within 5 percent of c = 1, each the five-seed mean.

From the repository root, on a GPU (not for --stage report), HF_TOKEN set:
  uv run --with huggingface_hub --with scipy python scripts/set_b/week3_c4/p5_topk.py --stage fit
"""

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import sys
import time
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
HF_REPO = "algoverse-iua/week2-c1-checkpoints"
LAYER = "layer4.1"
SCALES = (0.5, 1.0, 2.0, 4.0)
K = 16
TRAIN_BATCH = 128
EPSILON = 0.0
TOPK_MIN_VERSION = 2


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
    return token


def read_seeds(key: str):
    data = (ROOT / "config.toml").read_bytes()
    node = tomllib.loads(data.decode("utf-8"))
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            sys.exit(f"config.toml has no {key}")
        node = node[part]
    seeds = tuple(node)
    if len(seeds) != 5 or len(set(seeds)) != 5:
        sys.exit(f"P5 needs five distinct seeds; config.toml {key} has {seeds}")
    # Hash with LF line endings, so a Windows checkout (CRLF) gives the same hash as the fit records and the repository.
    return seeds, hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def base_path(run: int) -> str:
    return f"week3_c4/p5/cifar10_resnet18/batch{TRAIN_BATCH}/eps_{EPSILON}/run_{run}/{LAYER}"


def fit_path(run: int, c: float, seed: int) -> str:
    return f"{base_path(run)}/c{c:g}_topk_k{K}/seed_{seed}/fit.json"


def load_topk():
    from iuha.measures import topk
    version = getattr(topk, "VERSION", "")
    last = version.split()[-1] if version else ""
    number = int(last[1:]) if last[:1] == "v" and last[1:].isdigit() else 0
    if number < TOPK_MIN_VERSION:
        sys.exit(f"topk.py is {version or 'unversioned'!r}; P5's TopK fits need v{TOPK_MIN_VERSION} or later "
                 "(PR #37). Wait for #37 to merge, then bring main into this branch.")
    return topk


class Hub:
    def __init__(self, token: str, work: Path):
        from huggingface_hub import HfApi
        self.token, self.work = token, work
        self.api = HfApi(token=token)
        self.files = set(self.api.list_repo_files(HF_REPO))

    def download(self, path: str) -> Path:
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(HF_REPO, path, repo_type="model", token=self.token))

    def read_json(self, path: str):
        return json.loads(self.download(path).read_text(encoding="utf-8"))

    def write_json(self, obj, path: str) -> None:
        local = self.work / path
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")
        self.api.upload_file(path_or_fileobj=str(local), path_in_repo=path, repo_id=HF_REPO, repo_type="model",
                             commit_message=f"P5 TopK {path}")
        self.files.add(path)


def fit(a, hub: Hub, seeds, config_sha: str) -> None:
    import torch
    topk = load_topk()
    if not torch.cuda.is_available():
        sys.exit("no GPU: the TopK fits need one")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    gpu = torch.cuda.get_device_name(0)
    print(f"topk.py: {topk.VERSION} | GPU: {gpu} | torch {torch.__version__} | TF32 off", flush=True)
    act_path = f"{base_path(a.run)}/activations_clean.pt"
    if act_path not in hub.files:
        sys.exit(f"{act_path} is not on Hugging Face: run p5_count.py --stage c1 first")
    saved = torch.load(hub.download(act_path), map_location="cpu", weights_only=False)
    acts = saved["activations"]
    print(f"activations {tuple(acts.shape)} from {act_path}", flush=True)
    t0 = time.perf_counter()
    for c in SCALES:
        x = acts if c == 1.0 else (acts.double() * c).float()
        for s in seeds:
            path = fit_path(a.run, c, s)
            if path in hub.files:
                print(f"c {c:g}, seed {s}: done, skipped", flush=True)
                continue
            print(f"\n=== c {c:g}, k {K}, seed {s} ===", flush=True)
            r = topk.measure_topk(x, s, K, "raw", None, device=torch.device("cuda"))
            hub.write_json({**r, "c": c, "k": K, "seed": s, "layer": LAYER, "activations": act_path,
                            "images": saved.get("images"), "model": saved.get("model"), "gpu": gpu,
                            "torch": torch.__version__, "allow_tf32": False,
                            "seeds_source": f"config.toml {a.seeds_key}", "config_sha256": config_sha}, path)
            print(f"error {r['error']:.6f} | {(time.perf_counter() - t0) / 60:.0f} min so far", flush=True)
        del x
    print("\ndone; run --stage report", flush=True)


def welch(hi, lo, level):
    from scipy import stats
    d = statistics.mean(hi) - statistics.mean(lo)
    va, vb = statistics.variance(hi) / len(hi), statistics.variance(lo) / len(lo)
    se = math.sqrt(va + vb)
    if se == 0:
        return {"difference": d, "low": d, "high": d, "df": None, "excludes_zero": d != 0}
    df = (va + vb) ** 2 / (va ** 2 / (len(hi) - 1) + vb ** 2 / (len(lo) - 1))
    t = float(stats.t.ppf(0.5 + level / 2, df))
    return {"difference": d, "low": d - t * se, "high": d + t * se, "df": df,
            "excludes_zero": bool(d - t * se > 0 or d + t * se < 0)}


def report(a, hub: Hub, seeds, config_sha: str) -> None:
    records = {c: [hub.read_json(fit_path(a.run, c, s)) for s in seeds if fit_path(a.run, c, s) in hub.files]
               for c in SCALES}
    missing = {c: len(seeds) - len(v) for c, v in records.items() if len(v) < len(seeds)}
    if missing:
        sys.exit(f"fits missing at c = {missing}; run --stage fit")
    if any([r["seed"] for r in v] != list(seeds) for v in records.values()):
        sys.exit("the fits' recorded seeds differ from config.toml's")
    errors = {c: [r["error"] for r in v] for c, v in records.items()}
    fit_shas = {r.get("config_sha256") for v in records.values() for r in v}
    if len(fit_shas) != 1:
        sys.exit(f"the fits record different config.toml hashes: {sorted(map(str, fit_shas))}")
    fit_sha = fit_shas.pop()
    if fit_sha != config_sha:
        print(f"note: config.toml now hashes to {config_sha[:12]}…; the fits ran with {str(fit_sha)[:12]}… "
              "(the seeds are read from the current file and match the fits' records)", flush=True)
    means = {c: statistics.mean(v) for c, v in errors.items()}
    rel = {c: means[c] / means[1.0] - 1 for c in SCALES}
    w = welch(errors[4.0], errors[0.5], a.confidence)
    within = {c: abs(rel[c]) <= a.relative_tolerance for c in SCALES if c != 1.0}
    verdict = {"welch": not w["excludes_zero"], "equivalence": all(within.values())}
    outcome = {"criterion": a.criterion, "welch_c4_minus_c05": w, "relative_to_c1": rel,
               "relative_tolerance": a.relative_tolerance, "within_tolerance": {str(c): v for c, v in within.items()},
               "unchanged_by_welch": verdict["welch"], "unchanged_by_equivalence": verdict["equivalence"],
               "prediction_3_holds": verdict[a.criterion] if a.criterion else None}

    rows = [{"c": c, "k": K, "mean": means[c], "sd": statistics.stdev(errors[c]), "n": len(errors[c]),
             "relative_to_c1": rel[c], "fits": " / ".join(f"{x:.6f}" for x in errors[c])} for c in SCALES]
    with (a.out / "p5_topk.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    (a.out / "p5_topk_outcome.json").write_text(json.dumps(
        {"outcome": outcome, "layer": LAYER, "k": K, "condition": "raw (scaled by c)", "run": a.run,
         "seeds": list(seeds), "config_sha256": fit_sha, "config_sha256_at_report": config_sha},
        indent=1) + "\n", encoding="utf-8")

    lines = [f"# P5, prediction 3: the normalized TopK error (k = {K}) against the activations' scale, {LAYER}", "",
             (f"epsilon = 0 model run {a.run}, clean inputs, every row; seeds {list(seeds)} (config.toml "
              f"{a.seeds_key}); activations multiplied by c, raw condition."), "",
             "| c | mean error | sd | n | relative to c = 1 | fits |", "| --- | --- | --- | --- | --- | --- |"]
    lines += [f"| {r['c']:g} | {r['mean']:.6f} | {r['sd']:.6f} | {r['n']} | {100 * r['relative_to_c1']:+.2f}% | "
              f"{r['fits']} |" for r in rows]
    lo, hi = w["low"], w["high"]
    lines += ["", (f"Welch t ({100 * a.confidence:g}%), error(c = 4) - error(c = 0.5) = {w['difference']:+.6f}, "
                   f"interval [{lo:+.6f}, {hi:+.6f}]: **{'excludes' if w['excludes_zero'] else 'includes'} zero**."),
              (f"Relative to c = 1, within {100 * a.relative_tolerance:g}% at every other c: "
               f"**{'yes' if verdict['equivalence'] else 'no'}**."),
              ("The Welch interval is a description; the criterion is the 5 percent comparison (docs/prereg.md, "
               "November 8, 2026)."), ""]
    if a.criterion:
        holds = outcome["prediction_3_holds"]
        lines.append(f"**Prediction 3 ({a.criterion} criterion): {'holds' if holds else 'does not hold'}.**")
    else:
        lines.append("Prediction 3's verdict: pass --criterion welch or equivalence, as docs/prereg.md registers it.")
    (a.out / "p5_topk.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("fit", "report"), required=True)
    ap.add_argument("--run", type=int, default=0, help="the epsilon = 0 model (P5's: run 0)")
    ap.add_argument("--seeds-key", default="seeds.p5_autoencoder")
    ap.add_argument("--criterion", choices=("equivalence", "welch"), default="equivalence",
                    help="report: how 'does not change' is judged; the registered one (docs/prereg.md, November 8, "
                         "2026) is equivalence (every c within --relative-tolerance of c = 1); welch only describes")
    ap.add_argument("--relative-tolerance", type=float, default=0.05)
    ap.add_argument("--confidence", type=float, default=0.95)
    ap.add_argument("--work", type=Path, default=Path.home() / "p5_work")
    ap.add_argument("--out", type=Path, default=HERE)
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT / "src"))
    seeds, config_sha = read_seeds(a.seeds_key)
    a.work.mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True, exist_ok=True)
    hub = Hub(hf_token(), a.work)
    (fit if a.stage == "fit" else report)(a, hub, seeds, config_sha)


if __name__ == "__main__":
    main()
    
