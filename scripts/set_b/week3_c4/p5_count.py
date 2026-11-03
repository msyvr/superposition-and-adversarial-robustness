"""P5 (week 3, C4): does the count depend on the activations' scale? The count fits; TopK waits on topk.py.

One epsilon = 0 model of set (b), the deepest stage (layer4.1), clean inputs, the 10,000 CIFAR-10 test images in
the C2/C3 order, P5's five autoencoder seeds from config.toml ([seeds] p5_autoencoder). Uses count.py
from this repository (src/iuha/measures/count.py) and Bereska et al.'s code at the pinned commit to load the model.

Stages, in order (finished fits are on Hugging Face and are skipped on a rerun):
  --stage c1       c = 1 at lambda = 0.1, five seeds. Uploads the activations and the five fitted autoencoders
                   (weights and biases) for X5's prediction (A4) and writes p5_c1_manifest.json (paths, sha256s).
  --stage scales   c = 0.5, 2, 4 at lambda = 0.1, and lambda = 0.2, 0.05, 0.025 at c = 1. Only after X5's dated
                   section of docs/prereg.md is committed: --x5-commit <that commit>.
  --stage report   reads every fit back and writes p5_counts.md, p5_counts.csv and p5_outcome.json: the
                   predictions registered in docs/prereg.md (line 72) and the Welch t interval for c = 4 minus
                   c = 0.5. With --x5-predicted 0.5=40,2=70,4=85 --x5-tolerance 3, also against X5's curve; with
                   --x5-reference instead, X5's numbers are shown side by side with no verdict.

From the repository root, on a machine with a GPU (not needed for --stage report), HF_TOKEN set:
  uv run --with torchvision --with nnsight --with huggingface_hub --with scipy \\
      python scripts/set_b/week3_c4/p5_count.py --stage c1
On Kaggle (GPU T4, Internet on, the HF_TOKEN secret attached): clone this repository, then
  pip install -q nnsight && python scripts/set_b/week3_c4/p5_count.py --stage c1
"""

import argparse
import csv
import dataclasses
import hashlib
import itertools
import json
import math
import os
import statistics
import subprocess
import sys
import time
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]                        # scripts/set_b/week3_c4 -> the repository root
LAYER = "layer4.1"                            # "the deepest stage" (prereg line 72)
SCALES = (0.5, 1.0, 2.0, 4.0)                 # c, at lambda = 0.1
LAMBDAS = (0.2, 0.1, 0.05, 0.025)             # lambda at c = 1, in the code's form (prereg line 162)
BASE_LAMBDA = 0.1
EQUIVALENCE = 0.05                            # count at c equals count at lambda / c within 5 percent (line 72)
IMAGE_SEED = 42                               # the C2/C3 order of the 10,000 test images
TRAIN_BATCH = 128
EPSILON = 0.0
HF_REPO = "algoverse-iua/week2-c1-checkpoints"
CIFAR_HF_PATH = "data/cifar-10-batches-py"
AUTHORS_REPO = "https://github.com/leonardbereska/superposition-measurement"
AUTHORS_COMMIT = "acd8e776a7a484488726378724f4b1b047837947"


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(2**24), b""):
            h.update(block)
    return h.hexdigest()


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


def read_seeds(seeds_key: str):
    """The seeds at a dotted path in config.toml: "seeds.p5_autoencoder" is [seeds] p5_autoencoder."""
    data = (ROOT / "config.toml").read_bytes()
    node, walked = tomllib.loads(data.decode("utf-8")), []
    for part in seeds_key.split("."):
        if not isinstance(node, dict) or part not in node:
            where = "the top level" if not walked else "[" + ".".join(walked) + "]"
            there = sorted(node) if isinstance(node, dict) else []
            sys.exit(f"config.toml has no {part!r} in {where}; keys there: {there}")
        node, walked = node[part], [*walked, part]
    seeds = tuple(node)
    if len(seeds) != 5 or len(set(seeds)) != 5:
        sys.exit(f"P5 needs five distinct seeds; config.toml {seeds_key} has {seeds}")
    return seeds, hashlib.sha256(data).hexdigest()


class Hub:
    """The Hugging Face repository: listing, JSON in and out, uploads."""

    def __init__(self, token: str, work: Path):
        from huggingface_hub import HfApi
        self.token, self.work = token, work
        self.api = HfApi(token=token)
        self.files = set(self.api.list_repo_files(HF_REPO))

    def upload(self, local: Path, path: str) -> None:
        self.api.upload_file(path_or_fileobj=str(local), path_in_repo=path, repo_id=HF_REPO, repo_type="model",
                             commit_message=f"P5 {path}")
        self.files.add(path)

    def write_json(self, obj, path: str) -> None:
        local = self.work / path
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")
        self.upload(local, path)

    def read_json(self, path: str):
        from huggingface_hub import hf_hub_download
        return json.loads(Path(hf_hub_download(HF_REPO, path, repo_type="model", token=self.token))
                          .read_text(encoding="utf-8"))


def base_path(run: int) -> str:
    return f"week3_c4/p5/cifar10_resnet18/batch{TRAIN_BATCH}/eps_{EPSILON}/run_{run}/{LAYER}"


def fit_dir(base: str, c: float, lam: float) -> str:
    return f"{base}/c{c:g}_lambda{lam:g}"


# ---------------------------------------------------------------------------------------------------------------
# Fitting (c1 and scales)
# ---------------------------------------------------------------------------------------------------------------
def activations(hub: Hub, run: int, work: Path):
    """The model's layer4.1 activations on the 10,000 test images, [image, channel, position], on the CPU."""
    import torch
    from huggingface_hub import hf_hub_download, snapshot_download

    from iuha.measures import count

    authors = work / "superposition-measurement"
    if not (authors / ".git").exists():
        subprocess.run(["git", "clone", "-q", AUTHORS_REPO, str(authors)], check=True)
    subprocess.run(["git", "-C", str(authors), "checkout", "-q", AUTHORS_COMMIT], check=True)
    sys.path.insert(0, str(authors / "experiments" / "adversarial"))
    from config import get_default_config
    from main import create_dataloaders_from_config
    from training import load_model

    data = work / "data"
    if not (data / "cifar-10-batches-py" / "test_batch").exists():
        snapshot_download(HF_REPO, repo_type="model", token=hub.token, allow_patterns=f"{CIFAR_HF_PATH}/*",
                          local_dir=work / "hf_data")
        data.mkdir(parents=True, exist_ok=True)
        (work / "hf_data" / CIFAR_HF_PATH).rename(data / "cifar-10-batches-py")
    cfg = get_default_config(testing_mode=False, dataset_type="cifar10", selected_classes=tuple(range(10)))
    cfg["data_dir"] = str(data)
    _, test_loader = create_dataloaders_from_config(cfg)
    ds = test_loader.dataset
    idx = torch.randperm(len(ds.data), generator=torch.Generator().manual_seed(IMAGE_SEED))[:10000]
    images = {"split": "test", "n": len(idx), "seed": IMAGE_SEED,
              "index_fingerprint": hashlib.sha256(idx.numpy().tobytes()).hexdigest()[:16]}

    model_path = f"week2_c1/cifar10_resnet18/batch{TRAIN_BATCH}/eps_{EPSILON}/run_{run}/model.pt"
    model, _ = load_model(hf_hub_download(HF_REPO, model_path, repo_type="model", token=hub.token),
                          device=torch.device("cuda"))
    model = count.load_for_measurement(model)
    acts = count.extract_activations(model, ds.data[idx], LAYER)
    del model
    torch.cuda.empty_cache()
    print(f"activations {tuple(acts.shape)}, mean norm {count.mean_activation_norm(acts):.4f}, "
          f"images {images['index_fingerprint']}", flush=True)
    return acts, images, model_path


def fit(a, hub: Hub, seeds, config_sha: str) -> None:
    if a.stage == "scales" and not a.x5_commit:
        sys.exit("the other scales run only after X5's dated section is committed: pass --x5-commit <commit>")
    import torch

    from iuha.measures import count

    if not torch.cuda.is_available():
        sys.exit("no GPU: fitting needs one (on Kaggle: Accelerator GPU T4)")
    print("count.py:", count.VERSION, "| GPU:", torch.cuda.get_device_name(0), flush=True)
    base = base_path(a.run)
    acts, images, model_path = activations(hub, a.run, a.work)

    act_path, act_sha = f"{base}/activations_clean.pt", None
    if a.stage == "c1":
        local = a.work / act_path
        local.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"activations": acts, "layout": "[image, channel, position]; autoencoder rows: count.to_rows",
                    "layer": LAYER, "model": f"{HF_REPO}/{model_path}", "images": images}, local)
        act_sha = sha256(local)
        if act_path not in hub.files:
            hub.upload(local, act_path)
        print(f"activations -> {act_path} (sha256 {act_sha[:16]})", flush=True)
        plan = [(1.0, BASE_LAMBDA)]
    else:
        plan = [(c, BASE_LAMBDA) for c in SCALES if c != 1.0] + [(1.0, lam) for lam in LAMBDAS if lam != BASE_LAMBDA]

    device = torch.device("cuda")
    t0, done = time.perf_counter(), []
    for c, lam in plan:
        x = acts if c == 1.0 else (acts.double() * c).float()
        ae_cfg = count.AEConfig(l1_lambda=lam)
        for s in seeds:
            d = f"{fit_dir(base, c, lam)}/seed_{s}"
            if f"{d}/fit.json" in hub.files:
                print(f"c {c:g}, lambda {lam:g}, seed {s}: done, skipped", flush=True)
                done.append(hub.read_json(f"{d}/fit.json"))
                continue
            print(f"\n=== c {c:g}, lambda {lam:g}, seed {s} ===", flush=True)
            # The same steps as count.measure_count (raw condition), spelled out so the fitted autoencoder
            # can be saved: measure_count returns only the count.
            xc, info = count.apply_condition(x, "raw")
            rows = count.draw_fit_rows(xc, ae_cfg.n_fit_rows, s)
            sae, record = count.fit_autoencoder(rows, int(acts.shape[1] * ae_cfg.expansion), s, ae_cfg, device)
            cnt, ent, alive = count.count_from_atom_totals(count.atom_totals(sae, xc, device))
            sae_local = a.work / d / "sae.pt"
            sae_local.parent.mkdir(parents=True, exist_ok=True)
            torch.save({k: v.cpu() for k, v in sae.state_dict().items()}, sae_local)
            result = {
                "count": cnt, "entropy": ent, "atoms_firing": alive, "c": c, "lambda": lam, "seed": s,
                "images": images, "channels": acts.shape[1], "positions": acts.shape[2], "transform": info,
                "fit": record, "ae_config": dataclasses.asdict(ae_cfg), "count_version": count.VERSION,
                "model": f"{HF_REPO}/{model_path}", "layer": LAYER,
                "sae_state_dict": f"{d}/sae.pt", "sae_sha256": sha256(sae_local),
                "seeds_source": f"config.toml {a.seeds_key}", "config_sha256": config_sha,
                "x5_commit": a.x5_commit, "authors_commit": AUTHORS_COMMIT, "torch": torch.__version__,
            }
            hub.upload(sae_local, f"{d}/sae.pt")
            hub.write_json(result, f"{d}/fit.json")
            done.append(result)
            print(f"count {cnt:.2f} | {(time.perf_counter() - t0) / 60:.0f} min so far", flush=True)

    if a.stage == "c1":
        manifest = {
            "purpose": "P5's unscaled fit (c = 1, lambda = 0.1), shared for X5's prediction (A4)",
            "repo": HF_REPO, "model": model_path, "layer": LAYER, "images": images,
            "activations": {"path": act_path, "sha256": act_sha, "shape": list(acts.shape)},
            "autoencoders": [{"seed": r["seed"], "path": r["sae_state_dict"], "sha256": r["sae_sha256"],
                              "count": r["count"]} for r in done],
            "autoencoder_keys": "encoder.weight [dictionary, channels], encoder.bias [dictionary]; "
                                "tied decoder = encoder.weight transposed",
            "ae_config": done[0]["ae_config"], "count_version": count.VERSION,
            "seeds": list(seeds), "seeds_source": f"config.toml {a.seeds_key}", "config_sha256": config_sha,
        }
        out = a.out / "p5_c1_manifest.json"
        out.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
        hub.upload(out, f"{base}/p5_c1_manifest.json")
        print(json.dumps(manifest, indent=1))
        print(f"\nwrote {out}. Next: the P5 PR, then wait for X5's dated section before --stage scales.")


# ---------------------------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------------------------
def report(a, hub: Hub, seeds, config_sha: str) -> None:
    base = base_path(a.run)

    def counts(c, lam):
        paths = (f"{fit_dir(base, c, lam)}/seed_{s}/fit.json" for s in seeds)
        return [hub.read_json(p)["count"] for p in paths if p in hub.files]

    outcome, rows = {}, []
    lines = [f"# P5: the count against the activations' scale, {LAYER}, epsilon = 0 model run {a.run}", "",
             (f"Clean inputs, 10,000 test images (seed {IMAGE_SEED}); autoencoder seeds {list(seeds)} "
              f"(config.toml {a.seeds_key})."), "",
             "## Count against c (lambda = 0.1)", "", "| c | mean | sd | n | fits |", "| --- | --- | --- | --- | --- |"]
    means = []
    for c in SCALES:
        v = counts(c, BASE_LAMBDA)
        if v:
            m, sd = statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else float("nan"))
            means.append(m)
            lines.append(f"| {c:g} | {m:.2f} | {sd:.2f} | {len(v)} | {' / '.join(f'{x:.2f}' for x in v)} |")
            rows.append({"kind": "scale", "c": c, "lambda": BASE_LAMBDA, "mean": m, "sd": sd, "n": len(v),
                         "fits": " / ".join(f"{x:.4f}" for x in v)})
    if len(means) == len(SCALES):
        outcome["count_rises_with_c"] = all(y > x for x, y in itertools.pairwise(means))
        lines += ["", f"Prediction 1, the count rises with c: **{'yes' if outcome['count_rises_with_c'] else 'no'}**."]

    lines += ["", "## Count at c against the count at lambda / c (unscaled)", "",
              "| c | count at c (lambda 0.1) | lambda / c | count at lambda / c (c = 1) | difference | within 5% |",
              "| --- | --- | --- | --- | --- | --- |"]
    equivalent = []
    for c in SCALES:
        lam = BASE_LAMBDA / c
        at_c, at_lam = counts(c, BASE_LAMBDA), counts(1.0, lam)
        if lam != BASE_LAMBDA and at_lam:
            rows.append({"kind": "lambda", "c": 1.0, "lambda": lam, "mean": statistics.mean(at_lam),
                         "sd": statistics.stdev(at_lam) if len(at_lam) > 1 else float("nan"), "n": len(at_lam),
                         "fits": " / ".join(f"{x:.4f}" for x in at_lam)})
        if at_c and at_lam:
            m_c, m_lam = statistics.mean(at_c), statistics.mean(at_lam)
            rel = (m_c - m_lam) / m_lam
            equivalent.append(abs(rel) <= EQUIVALENCE)
            lines.append(f"| {c:g} | {m_c:.2f} | {lam:g} | {m_lam:.2f} | {100 * rel:+.1f}% | "
                         f"{'yes' if equivalent[-1] else 'no'} |")
    if len(equivalent) == len(SCALES):
        outcome["count_at_c_equals_count_at_lambda_over_c"] = all(equivalent)
        lines += ["", (f"Prediction 2, within {100 * EQUIVALENCE:g} percent at every c: "
                       f"**{'yes' if all(equivalent) else 'no'}** (at c = 1 both sides are the same fits).")]
        if not all(equivalent):   # decision rule 3
            lines += ["", ("Decision rule 3: the count at c and at lambda / c differ by more than 5 percent; the "
                           "equivalence holds only approximately for trained autoencoders, and the paper says so.")]

    lo, hi = counts(0.5, BASE_LAMBDA), counts(4.0, BASE_LAMBDA)
    welch = None
    if len(lo) > 1 and len(hi) > 1:
        from scipy import stats
        d = statistics.mean(hi) - statistics.mean(lo)
        va, vb = statistics.variance(hi) / len(hi), statistics.variance(lo) / len(lo)
        se = math.sqrt(va + vb)
        df = (va + vb) ** 2 / (va ** 2 / (len(hi) - 1) + vb ** 2 / (len(lo) - 1))
        t = float(stats.t.ppf(0.5 + a.confidence / 2, df))
        welch = {"difference": d, "se": se, "df": df, "low": d - t * se, "high": d + t * se,
                 "excludes_zero": bool(d - t * se > 0 or d + t * se < 0), "confidence": a.confidence}
        outcome["change_interval_excludes_zero"] = welch["excludes_zero"]
        if welch["excludes_zero"] and d > 0:      # decision rule 1
            rule = ("Decision rule 1 (excludes zero, upward): the scale explanation for the count stands; proceed.")
            outcome["decision_rule"] = 1
        elif not welch["excludes_zero"]:          # decision rule 2
            rule = ("Decision rule 2 (includes zero): the scale explanation for the count is dropped this week; "
                    "the paper becomes the comparison of what each measure tracks. Post it; A rewrites the framing "
                    "paragraph. Every measurement still runs.")
            outcome["decision_rule"] = 2
        else:                                     # excludes zero, downward: no rule covers it
            rule = ("The interval excludes zero but downward: none of the decision rules covers this. "
                    "Report it to the team before proceeding.")
            outcome["decision_rule"] = None
        lines += ["", f"## P5's test: change from c = 0.5 to c = 4 (Welch t, {100 * a.confidence:g}%)", "",
                  (f"count(c = 4) - count(c = 0.5) = {d:.2f}, interval [{welch['low']:.2f}, {welch['high']:.2f}] "
                   f"(df {df:.1f}): **{'excludes' if welch['excludes_zero'] else 'includes'} zero**"
                   f"{', upward' if welch['excludes_zero'] and d > 0 else ''}."), "", f"**{rule}**"]

    if a.x5_predicted and a.x5_tolerance is not None:
        predicted = {float(k): float(v) for k, v in (p.split("=") for p in a.x5_predicted.split(","))}
        lines += ["", f"## Against X5's predicted curve (tolerance {a.x5_tolerance:g}, commit {a.x5_commit})", "",
                  "| c | measured | X5 predicted | difference | within tolerance |", "| --- | --- | --- | --- | --- |"]
        hits = []
        for c, pred in sorted(predicted.items()):
            v = counts(c, BASE_LAMBDA)
            if v:
                diff = statistics.mean(v) - pred
                hits.append(abs(diff) <= a.x5_tolerance)
                lines.append(f"| {c:g} | {statistics.mean(v):.2f} | {pred:.2f} | {diff:+.2f} | "
                             f"{'yes' if hits[-1] else 'no'} |")
        outcome["matches_x5"] = bool(hits) and all(hits)
    if a.x5_reference:
        reference = {float(k): float(v) for k, v in (p.split("=") for p in a.x5_reference.split(","))}
        lines += ["", f"## Prediction 4: the count against X5's curve (commit {a.x5_commit})", "",
                  ("Prediction 4 is unchanged from the preregistration: the count at each scale matches X5's "
                   "predicted curve. X5's dated section (#28) records that its c = 1 approximation failed its own "
                   "applicability gate, that the curve is not claimed as an applicable quantitative forecast, and "
                   "gives no tolerance. The numbers are shown side by side; no match or mismatch verdict is drawn."),
                  "",
                  "| c | measured | X5's number | difference |", "| --- | --- | --- | --- |"]
        for c, ref in sorted(reference.items()):
            v = counts(c, BASE_LAMBDA)
            if v:
                lines.append(f"| {c:g} | {statistics.mean(v):.2f} | {ref:.2f} | {statistics.mean(v) - ref:+.2f} |")
        outcome["matches_x5"] = None
        outcome["matches_x5_note"] = ("no verdict drawn: X5's dated section (#28) records a failed c = 1 "
                                      "applicability gate, does not claim the curve as an applicable forecast, and "
                                      "gives no tolerance; prediction 4 itself is unchanged")
    lines += ["", "Prediction 3, the normalized TopK error at k = 16 does not change with c: pending topk.py."]

    (a.out / "p5_counts.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(a.out / "p5_counts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["kind", "c", "lambda", "mean", "sd", "n", "fits"])
        w.writeheader()
        w.writerows(rows)
    (a.out / "p5_outcome.json").write_text(json.dumps({
        "outcome": outcome, "welch": welch, "equivalence": EQUIVALENCE, "run": a.run, "layer": LAYER,
        "seeds": list(seeds), "seeds_source": f"config.toml {a.seeds_key}", "config_sha256": config_sha,
        "x5_commit": a.x5_commit}, indent=1) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwrote p5_counts.md, p5_counts.csv and p5_outcome.json in {a.out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("c1", "scales", "report"), required=True)
    ap.add_argument("--run", type=int, default=0, help="the epsilon = 0 model: run index (training seed 42 + run)")
    ap.add_argument("--seeds-key", default="seeds.p5_autoencoder",
                    help="dotted path of the five seeds in config.toml ([seeds] p5_autoencoder)")
    ap.add_argument("--x5-commit", help="the commit of X5's dated section in docs/prereg.md (needed for scales)")
    ap.add_argument("--x5-predicted", help="report: X5's predicted counts, e.g. 0.5=40,2=70,4=85")
    ap.add_argument("--x5-tolerance", type=float, help="report: X5's registered tolerance, in count units")
    ap.add_argument("--x5-reference", help="report: X5's numbers shown side by side, with no verdict, "
                    "e.g. 0.5=42.87,1=51.47,2=57.08,4=60.31 (when X5 registers no tolerance)")
    ap.add_argument("--confidence", type=float, default=0.95,
                    help="Welch t interval level; prereg line 72 says only 'an interval', 0.95 assumed")
    ap.add_argument("--work", type=Path, default=Path.home() / "p5_work",
                    help="the authors' code, CIFAR-10, activations and autoencoders (outside git)")
    ap.add_argument("--out", type=Path, default=HERE, help="where the files to commit go (default: this folder)")
    a = ap.parse_args()

    sys.path.insert(0, str(ROOT / "src"))           # iuha.measures.count from this repository
    seeds, config_sha = read_seeds(a.seeds_key)
    print(f"seeds from config.toml {a.seeds_key}: {seeds}", flush=True)
    a.work.mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True, exist_ok=True)
    hub = Hub(hf_token(), a.work)
    if a.stage == "report":
        report(a, hub, seeds, config_sha)
    else:
        fit(a, hub, seeds, config_sha)


if __name__ == "__main__":
    main()