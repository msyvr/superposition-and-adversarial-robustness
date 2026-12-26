"""Rebuild the EXTRA arms from frozen activations and, optionally, source weights.

This standalone entry point excludes network extraction and scheduler setup.
It uses the recorded source fit, frame solver, rotation and reader formulas.
Run from the repository root with its src on PYTHONPATH.
"""

import argparse
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path

import minfp
import torch

from iuha import x3
from iuha.measures import count


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def control(d, f):
    # Orthogonal negative control at matched relative Frobenius displacement
    idx = torch.randperm(len(d), generator=torch.Generator().manual_seed(20261217))
    left, right = idx[::2], idx[1::2]
    a = 1 - float(((f - d).norm() / d.norm()) ** 2) / 2
    h = math.sqrt(1 - a * a)
    q = torch.eye(len(d), dtype=torch.double) * a
    q[left, right] = h
    q[right, left] = -h
    rot = q @ d
    check((rot.T @ rot - d.T @ d).abs().max() < 1e-10, "rotation changed Gram")
    check(abs(float((rot - d).norm() - (f - d).norm())) < 1e-10, "rotation amplitude")
    return rot


@torch.no_grad()
def inspect(ae, x):
    ae.eval()
    mass = torch.zeros(2048, dtype=torch.float64)
    events = torch.zeros(2048, dtype=torch.int64)
    for batch in x.split(500):
        z = ae.encode(count.to_rows(batch).cuda().float()).reshape(-1, 16, 2048)
        mass += z.sum(1).abs().sum(0).double().cpu()
        events += (z > 0).sum((0, 1)).cpu()
    v, _h, n = count.count_from_atom_totals(mass)
    check(
        math.isfinite(v)
        and (mass >= 0).all()
        and n > 5
        and torch.equal(mass > 0, events > 0),
        "reader totals",
    )
    head = mass.topk(5).indices
    a = float(mass[head].sum())
    b = float(mass.sum()) - a
    e = int(events[head].sum())
    f = int(events.sum()) - e
    return {
        "count": v,
        "head": a / (a + b),
        "frequency": math.log(e / f),
        "amplitude": math.log((a / e) / (b / f)),
        "totals": mass.tolist(),
        "events": events.tolist(),
    }


def fit(data, seed, width, penalty=0.1):
    cfg = replace(count.AEConfig(), l1_lambda=penalty)
    rows = count.draw_fit_rows(data, 10000, seed)
    model, info = count.fit_autoencoder(rows, width, seed, cfg, torch.device("cuda"))
    check(info["seed"] == seed and info["fit_rows"] == 10000, "fit")
    return model


def read_cifar(inputs, scale, seed):
    cells = {}
    for arm, penalty in [("M", 0.1), ("P", 0.1 / scale), ("R", 0.1)]:
        ae = fit(inputs[arm], seed, 2048, penalty)
        observed = {
            k: inspect(ae, inputs[k])
            for k in (["P"] if arm == "P" else ["M", "R", "B"])
        }
        ref = count.count_from_atom_totals(
            count.atom_totals(ae, inputs[arm], torch.device("cuda"))
        )[0]
        check(abs(observed[arm]["count"] - ref) < 1e-7, "native replay")
        cells[arm] = observed
    return cells


def raw_checks(frame, rotation):
    """Rank substitution in the raw F and R readers, with the P5 smoothing."""
    import numpy as np

    def probs(values):
        t = np.asarray(values, dtype=float)
        check(
            t.shape == (2048,)
            and np.isfinite(t).all()
            and t.min() >= 0
            and np.count_nonzero(t) > 32,
            "totals",
        )
        return np.sort(t)[::-1] / t.sum()

    def logn(p):
        q = (p + 1e-10) / (1 + len(p) * 1e-10)
        return float(-np.dot(q, np.log(q)))

    t, r = probs(frame), probs(rotation)
    shared = min(np.count_nonzero(t), np.count_nonzero(r))

    def trimmed(v):
        return logn(np.pad(v[:shared] / v[:shared].sum(), (0, len(v) - shared)))

    report = {
        "top5_pp": float(100 * (t[:5].sum() - r[:5].sum())),
        "abs_trim_error": abs(logn(t) - logn(r) - (trimmed(t) - trimmed(r))),
    }
    for k in (5, 10, 16, 32):
        substitute = np.r_[t[:k].sum() * r[:k] / r[:k].sum(), t[k:]]
        report[f"remaining_{k}"] = logn(substitute) - logn(r)
    return report


def evaluate(act, state, imagenet):
    w, b = state["encoder.weight"], state["encoder.bias"]
    live = x3.firing_columns(act, w, b)
    d = x3.dictionary(state)[:, live]
    f, _ = minfp.frame(d, 1000, 1e-10, 1e-8)
    rot = control(d, f)
    cert = minfp.certify(d, f, 0)
    cos = [x3.mean_squared_cosine(y) for y in (d, f, rot)]
    check(cos[1] < cos[0] and abs(cos[2] - cos[0]) < 1e-10, "overlap")
    inputs = {
        k: x3.synthesize(act, w, b, live, m)
        for k, m in zip("BFR", (d, f, rot), strict=True)
    }
    norm = count.mean_activation_norm
    scale = norm(inputs["R"]) / norm(inputs["F"])
    inputs["M"] = inputs["F"] * scale
    check(abs(norm(inputs["M"]) / norm(inputs["R"]) - 1) < 1.0e-6, "norm mismatch")
    results = []
    device = torch.device("cuda")
    for seed in (1001, 1002):
        row = {"reader": seed}
        for arm in "BFRM" if imagenet else "BFR":
            data = inputs[arm]
            ae = fit(data, seed, len(w))
            totals = count.atom_totals(ae.to(device), data, device)
            row[arm] = count.count_from_atom_totals(totals)[0]
            row[arm + "_top5"] = float(totals.topk(5).values.sum() / totals.sum())
            row[arm + "_totals"] = totals.cpu().tolist()
        if not imagenet:
            row["raw_checks"] = raw_checks(row["F_totals"], row["R_totals"])
            cells = read_cifar(
                {
                    "B": inputs["B"] * (norm(inputs["R"]) / norm(inputs["B"])),
                    "M": inputs["M"],
                    "P": inputs["F"],
                    "R": inputs["R"],
                },
                scale,
                seed,
            )
            row["R0"] = row["R"]
            row["cells"] = cells
            row["head"] = {a + b: cells[a][b]["head"] for a in "MR" for b in "MR"}
            row["penalty"] = 0.1 / scale
            for arm in "MPR":
                row[arm] = cells[arm][arm]["count"]
            check(row["R"] == row["R0"], "rotation repeat")
        results.append(row)
    return {"certificate": cert, "cos2": cos, "scale": scale, "readers": results}


def main():
    import torchvision

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("activations", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--network",
        type=int,
        choices=range(1, 7),
        required=True,
        help="1–5 CIFAR, 6 ImageNet",
    )
    parser.add_argument("--source", type=int, choices=range(1003, 1006), required=True)
    parser.add_argument(
        "--state", type=Path, help="Original encoder state. Otherwise fit the source."
    )
    args = parser.parse_args()
    im = args.network == 6
    check(not im or args.source == 1003, "ImageNet seed")
    check(not args.output.exists(), "refuse overwrite")
    pins = json.loads((Path(__file__).parent / "geometry.json").read_bytes())
    meta = next(
        t for t in pins if (t["network"], t["source"]) == (args.network, args.source)
    )

    def digest(path):
        with path.open("rb") as file:
            return hashlib.file_digest(file, "sha256").hexdigest()

    check(digest(args.activations) == meta["input_sha"], "activation hash")
    check(
        torch.cuda.device_count() == 1
        and torch.cuda.get_device_name() == "NVIDIA A100 80GB PCIe"
        and str(torch.__version__) == "2.6.0+cu124"
        and str(torchvision.__version__) == "0.21.0+cu124",
        "runtime",
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(4)
    act = load(args.activations)
    channels = 2048 if im else 512
    check(act.shape == (10000, channels, 16) and torch.isfinite(act).all(), "inputs")
    if args.state:
        check(digest(args.state) == meta["source_sha"], "source hash")
        state = load(args.state)
    else:
        state = fit(act, args.source, 4 * channels).cpu().state_dict()
    report = evaluate(act, state, im)
    with args.output.open("x") as file:
        json.dump(report, file, allow_nan=False)


if __name__ == "__main__":
    main()
