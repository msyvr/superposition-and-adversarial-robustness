"""Separate X6 training-budget diagnostic. No CLI execution without a reviewed plan."""

import hashlib
import itertools
import json
import math
import re
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIN = "361284b956770ef113c6abbb27d69571fa46802237c6ab0ea0b499b9a13c82dc"
ARMS = ("CL", "NCL")
MODES = ("raw", "rescale", "standardize")
KS = (8, 16, 32)
SEEDS = (1001, 1002)
KEYS = list(itertools.product(ARMS, MODES, KS, SEEDS))


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def evidence():
    b = (HERE / "evidence.json").read_bytes()
    check(sha(b) == PIN, "evidence")
    return json.loads(b)


def baseline(folder, ev):
    original = {}
    for a, c in itertools.product(ARMS, MODES):
        name = f"{a}_{c}_topk.json"
        b = (folder / name).read_bytes().replace(b"\r\n", b"\n")
        check(sha(b) == ev["records"][name], name)
        r = json.loads(b)
        check(
            r["condition"] == c
            and r["config"] == ev["config"]["topk"]
            and r["rows"] == 5000,
            "original",
        )
        for fit in r["fits"]:
            key = a, c, fit["k"], fit["seed"]
            check(key not in original, "duplicate original")
            original[key] = fit
    check(set(original) == set(KEYS), "baseline pairing")
    return original


def metrics(history, t):
    scores = history["epoch_scores"]
    loss = history["epoch_losses"]
    check(len(loss) == len(scores) == 150 and t in (50, 150), "budget")
    check(all(math.isfinite(x) and x > 0 for x in loss), "loss")
    for score in scores:
        check(
            math.isfinite(score["error"])
            and score["error"] >= 0
            and type(score["dead_latents"]) is int
            and 0 <= score["dead_latents"] <= 2048,
            "invalid trajectory",
        )
    s = scores[t - 1]
    check(
        math.isfinite(s["error"])
        and s["error"] >= 0
        and 0 <= s["dead_latents"] <= 2048,
        "score",
    )
    return {
        "error": s["error"],
        "dead": s["dead_latents"],
        "dead_fraction": s["dead_latents"] / 2048,
        "decline": 1 - loss[t - 1] / loss[t - 10],
    }


def summarize(old, new):
    check(set(old) == set(new) == set(KEYS), "missing arm")
    rows = []
    for a, c, k, j in KEYS:
        h = new[a, c, k, j]
        check(
            h["k"] == k
            and h["seed"] == j
            and h["rows"] == 5000
            and h["epochs_run"] == 150
            and h["n_latents"] == 2048,
            "fit",
        )
        original = old[a, c, k, j]
        ref = original["error"]
        x = metrics(h, 50)
        y = metrics(h, 150)
        rows.append(
            {
                "model": a,
                "condition": c,
                "k": k,
                "seed": j,
                "registered": ref,
                "registered_dead": original["dead_latents"],
                "at50": x,
                "at150": y,
                "drift": x["error"] - ref,
                "change": y["error"] - x["error"],
            }
        )
    gaps = {}
    for c, k in itertools.product(MODES, KS):
        group = gaps.setdefault(c, {}).setdefault(str(k), {})
        for key in ("registered", "at50", "at150"):
            b = {
                (r["model"], r["seed"]): r[key]
                if key == "registered"
                else r[key]["error"]
                for r in rows
                if r["condition"] == c and r["k"] == k
            }
            g = [b["NCL", j] - b["CL", j] for j in SEEDS]
            direction = (
                "higher"
                if min(g) > 0
                else "lower"
                if max(g) < 0
                else "unresolved"
                if 0 in g
                else "mixed"
            )
            group[key] = {
                "by_seed": g,
                "mean": statistics.mean(g),
                "direction": direction,
            }
        group["replay_sign_disagreement"] = [
            (a > 0) - (a < 0) != (b > 0) - (b < 0)
            for a, b in zip(
                group["registered"]["by_seed"], group["at50"]["by_seed"], strict=True
            )
        ]
        group["within_refit_reversal"] = [
            a * b < 0
            for a, b in zip(
                group["at50"]["by_seed"], group["at150"]["by_seed"], strict=True
            )
        ]
    return {"individual": rows, "gaps": gaps}


def hashes():
    return {
        f: sha((HERE / f).read_bytes())
        for f in ["X6_dated_section.md", "diagnostic.py", "evidence.json"]
    }


def authorize(approval):
    check(
        approval.get("approved_by_mentor") is True
        and bool(approval.get("decision_reference"))
        and approval.get("pins") == hashes(),
        "Pending documented mentor decision and matching pins",
    )


def registration(approval):
    # Run in a checkout with a freshly fetched empirical origin/main.
    commit = approval.get("registration_commit", "")
    check(bool(re.fullmatch("[0-9a-f]{40}", commit)), "missing registration")
    subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit, "origin/main"], check=True
    )
    section = (
        (HERE / "X6_dated_section.md").read_bytes().replace(b"\r\n", b"\n").strip()
    )
    for ref in (commit, "origin/main"):
        body = subprocess.check_output(["git", "show", ref + ":docs/prereg.md"])
        check(body.count(section) == 1, "dated text not present exactly once")
    return commit


def run(root, approval):
    authorize(approval)
    registration(approval)
    ev = evidence()
    src = root / "x6_candidate_src/src"
    data = root / "X6/features"
    old = baseline(root / "X6/fits", ev)
    check(
        json.loads((data / "provenance.json").read_bytes()) == ev["extraction"],
        "provenance",
    )
    for m in ["count", "topk"]:
        b = (src / f"iuha/measures/{m}.py").read_bytes()
        check(sha(b.replace(b"\r\n", b"\n")) == ev["source_hashes"][m], m)
    files = {a: data / f"{a}_features.pt" for a in ARMS}
    for a, p in files.items():
        check(
            sha(p.read_bytes()) == ev["extraction"]["models"][a]["features_sha256"], a
        )
    sys.path.insert(0, str(src))
    import torch
    import torchvision
    from iuha.measures import count, topk

    for module in (count, topk):
        check(
            Path(module.__file__).resolve()
            == (src / "iuha/measures" / Path(module.__file__).name).resolve(),
            "module origin",
        )
    check(
        torch.cuda.device_count() == 1
        and [
            torch.cuda.get_device_name(0),
            str(torch.__version__),
            str(torchvision.__version__),
        ]
        == ev["runtime"],
        "hardware",
    )
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    features = {}
    labels = None
    for a, p in files.items():
        t = torch.load(p, weights_only=True, map_location="cpu")
        check(
            sha(t["indices"].contiguous().numpy().astype("<i8").tobytes())
            == ev["extraction"]["sample_order_sha256"],
            "order",
        )
        check(labels is None or torch.equal(labels, t["labels"]), "labels")
        labels = t["labels"]
        x = features[a] = t["activations"]
        check(
            x.shape == (5000, 256, 1)
            and x.dtype == torch.float32
            and torch.isfinite(x).all(),
            "activations",
        )
    ref = count.mean_activation_norm(features["CL"])
    check(math.isclose(ref, ev["CL_reference_mean_norm"], rel_tol=1e-9), "reference")
    cfg = topk.TopKConfig(**(ev["config"]["topk"] | {"max_epochs": 150}))
    device = torch.device("cuda:0")
    out = HERE / "diagnostic_only"
    out.mkdir(exist_ok=False)
    histories = {}
    for a, c, k, j in KEYS:
        x, _ = count.apply_condition(features[a], c, ref if c == "rescale" else None)
        model, h = topk.fit_topk(count.to_rows(x), k, j, cfg, device, track_error=True)
        del model
        histories[a, c, k, j] = h
        (out / f"{a}_{c}_k{k}_{j}.json").write_text(json.dumps(h, allow_nan=False))
    result = summarize(old, histories)
    result["approval"] = approval
    (out / "report.json").write_text(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        evidence()
        print("Plan only. No measurements.", hashes())
    elif len(sys.argv) == 3:
        run(Path(sys.argv[1]).resolve(), json.loads(Path(sys.argv[2]).read_bytes()))
    else:
        raise SystemExit("Use the plan-only mode pending a decision.")
