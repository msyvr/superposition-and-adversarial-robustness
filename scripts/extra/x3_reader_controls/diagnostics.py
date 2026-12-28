"""Recover the prespecified EXTRA diagnostics or check the public scalar export."""

import argparse
import hashlib
import json
import math
import tarfile
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
PIN = "ecbaa7c1874a939437e29b0819257baecd93add3ec44d95de6428629d49339f4"
SOURCES = (1003, 1004, 1005)
READERS = (1001, 1002)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def close(a, b):
    require(math.isclose(a, b, abs_tol=1e-10, rel_tol=1e-10), f"{a} differs from {b}")


def digest(b):
    return hashlib.sha256(b).hexdigest()


def inputs():
    b = (HERE / "readings.json").read_bytes().replace(b"\r\n", b"\n")
    require(
        digest(b) == "5fa77714c84661bb0ef35a039f7935bac16985d608e119ba7df193814becb0eb",
        "readings",
    )
    return json.loads(b)


def verify_cell(cell):
    mass, events = cell["totals"], cell["events"]
    require(len(mass) == len(events) == 2048, "atoms")
    require(
        all(
            0 <= v
            and math.isfinite(v)
            and type(e) is int
            and 0 <= e <= 160000
            and (v > 0) == (e > 0)
            for v, e in zip(mass, events, strict=True)
        ),
        "invalid totals",
    )
    order = sorted(range(len(mass)), key=mass.__getitem__, reverse=True)
    require(mass[order[4]] > mass[order[5]] > 0, "ambiguous head")
    h = set(order[:5])
    a, b = (math.fsum(mass[i] for i in subset) for subset in (order[:5], order[5:]))
    e, f = (sum(events[i] for i in subset) for subset in (order[:5], order[5:]))
    p = [(v / (a + b) + 1e-10) / (1 + 2048e-10) for v in mass]
    close(cell["count"], math.exp(-math.fsum(v * math.log(v) for v in p)))
    close(cell["head"], a / (a + b))
    close(cell["frequency"], math.log(e / f))
    close(cell["amplitude"], math.log((a / e) / (b / f)))
    return {k: cell[k] for k in ("count", "head", "frequency", "amplitude")}, h


def extract(panel, controls, data):
    pins = data["provenance"]
    with tarfile.open(panel) as arc:
        b = arc.extractfile("verified.json").read()
    require(digest(b) == pins["panel_sha256"], "panel digest")
    raw = json.loads(b)
    src = []
    for receipt in sorted(raw["receipts"], key=lambda v: v["index"]):
        i = receipt["index"]
        for d in receipt["diagnostics"]:
            s = d["source"]
            rows = [
                x["pair"]
                for x in raw["pairs"]
                if x["pair"]["model_index"] == i and x["pair"]["source"] == s
            ]
            require(
                sorted(x["reader"] for x in rows) == list(READERS)
                and all(x["source_sha"] == d["source_sha"] for x in rows),
                "source",
            )
            src.append(
                {
                    "network": i,
                    "source": s,
                    "source_sha": d["source_sha"],
                    "B": d["xhat"],
                    "F": d["minimum"],
                    "R": d["rotation"],
                    "equivariance_ratio": d["equivariance_ratio"],
                    "refitted_log": mean(
                        math.log(x["tight"] / x["matched_rotation"]) for x in rows
                    ),
                }
            )
    require(
        digest(controls.read_bytes()) == pins["controls_archive_sha256"],
        "controls digest",
    )
    pairs = []
    with tarfile.open(controls) as arc:
        for r in data["cifar10"]:
            i, s, j = (r[k] for k in ("network", "source", "reader"))
            b = arc.extractfile(f"{i}/{s}_{j}.json").read()
            require(digest(b) == r["record_sha256"], "record digest")
            record = json.loads(b)
            require(
                (record["index"], record["source"], record["reader"]) == (i, s, j),
                "identity",
            )
            for key, arm in zip(
                ("baseline", "original", "rotation", "scale"),
                ("B", "F", "R", "scale"),
                strict=True,
            ):
                close(record[key], r[arm])
            cells = {}
            replaced = {}
            for a in "MR":
                heads = {}
                for k in "MRB":
                    cells[a + k], heads[k] = verify_cell(record["cells"][a]["read"][k])
                replaced[a] = len(heads["M"] - heads["R"])
            pairs.append(
                {
                    "network": i,
                    "source": s,
                    "reader": j,
                    "record_sha256": r["record_sha256"],
                    "cells": cells,
                    "replaced": replaced,
                }
            )
    return {"sources": src, "pairs": pairs}


def check(data, d):
    grid = [(i, s) for i in range(6) for s in SOURCES]
    require(
        sorted((r["network"], r["source"]) for r in d["sources"]) == grid, "source grid"
    )
    pairs = [(i, s, j) for i, s in grid if i for j in READERS]

    def key(r):
        return r["network"], r["source"], r["reader"]

    reference = {key(r): r for r in data["cifar10"]}
    require(sorted(map(key, d["pairs"])) == pairs == sorted(reference), "reader grid")
    for r in d["sources"]:
        i, s = r["network"], r["source"]
        require(abs(r["equivariance_ratio"] - 1) < 1e-4, "rotated encoder")
        for a in "BFR":
            cell = r[a]
            require(
                1 <= cell["frozen"] <= 2048
                and 1 <= cell["covariance_pr"] <= 512
                and 0 < cell["norm"] < math.inf,
                "source scalar",
            )
        for k in ("norm", "covariance_pr"):
            require(abs(r["B"][k] / r["R"][k] - 1) < 1e-6, "rotation")
        if i:
            block = [reference[i, s, j] for j in READERS]
            require(
                all(v["source_sha256"] == r["source_sha"] for v in block), "source pin"
            )
            close(r["refitted_log"], mean(math.log(v["F"] / v["R"]) for v in block))
            for v in block:
                close(r["R"]["norm"] / r["F"]["norm"], v["scale"])
    for r in d["pairs"]:
        v = reference[key(r)]
        require(r["record_sha256"] == v["record_sha256"], "pair pin")
        for a in "MR":
            require(r["replaced"][a] in range(6), "reranking")
            for k in "MRB":
                c = r["cells"][a + k]
                require(1 <= c["count"] <= 2048 and 0 < c["head"] < 1, "cell")
                close(
                    math.log(c["head"] / (1 - c["head"])),
                    c["frequency"] + c["amplitude"],
                )
                if k != "B":
                    close(c["head"], v["head"][a + k])
                if k == a:
                    close(c["count"], v[a])


def summarize(data, d):
    check(data, d)
    held = [r for r in d["sources"] if r["network"]]
    pairs = d["pairs"]
    base = data["cifar10"]

    def pct(r):
        return 100 * (r["F"] - r["B"]) / r["B"]

    def pr(r):
        return 100 * (r["F"]["covariance_pr"] / r["B"]["covariance_pr"] - 1)

    def frozen(r):
        return math.log(r["F"]["frozen"] / r["R"]["frozen"])

    def table(block, fn, i):
        return mean(fn(r) for r in block if i == 0 or r["network"] == i)

    lines = [
        "|Network|F vs B (pp)|R vs B (pp)|PR change (%)|Fixed log F/R|Refitted log F/R|Δ frequency|Δ amplitude|MB (%)|RB (%)|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    means = []
    for i in (1, 2, 3, 4, 5, 0):
        f = table(base, pct, i)
        if i:
            means.append(f)
        rot = table(base, lambda r: 100 * (r["R"] - r["B"]) / r["B"], i)
        dp = table(held, pr, i)
        frozen_log = table(held, frozen, i)
        refit = table(held, lambda r: r["refitted_log"], i)
        freq, amp = [
            table(
                pairs,
                lambda r, term=term: r["cells"]["MM"][term] - r["cells"]["RR"][term],
                i,
            )
            for term in ("frequency", "amplitude")
        ]
        mb, rb = [
            table(pairs, lambda r, a=a: 100 * r["cells"][a + "B"]["head"], i)
            for a in "MR"
        ]
        lines.append(
            f"|{i or 'Mean'}|{f:+.3f}|{rot:+.3f}|{dp:+.2f}|{frozen_log:+.4f}|{refit:+.4f}|{freq:+.4f}|{amp:+.4f}|{mb:.3f}|{rb:.3f}|"
        )
    mu = mean(means)
    half = 2.7764451051977987 * stdev(means) / math.sqrt(5)
    err = max(abs(r["equivariance_ratio"] - 1) for r in d["sources"])
    lines += [
        "",
        f"F vs B averaged {mu:+.2f} pp (95% t interval over five networks [{mu - half:+.2f}, {mu + half:+.2f}]). {sum(pct(r) > 0 for r in base)}/30 pairs were positive. The largest relative error after rotating the encoder was {err:.2e} across all 18 sources.",
        "",
        f"PR rose on {sum(pr(r) > 0 for r in held)}/15 sources. The fixed log contrast was positive on {sum(frozen(r) > 0 for r in held)}/15. At least one top-five member changed between M and R in {sum(r['replaced'][a] > 0 for r in pairs for a in 'MR')}/60 fixed-reader comparisons.",
    ]
    lines += [
        "",
        "|Stratum|Contrast|Network mean (pp)|Network range (pp)|Positive networks|Positive pairs|",
        "|---|---|---:|---:|---:|---:|",
    ]
    for label, ids in (("Standard", (1, 2)), ("Adversarial", (3, 4, 5))):
        for a, b in (("F", "B"), ("R", "B"), ("F", "R")):
            v = {
                i: [100 * (r[a] - r[b]) / r["B"] for r in base if r["network"] == i]
                for i in ids
            }
            values = [mean(v[i]) for i in ids]
            lines.append(
                f"|{label}|{a} − {b}|{mean(values):+.3f}|[{min(values):+.3f}, {max(values):+.3f}]|{sum(t > 0 for t in values)}/{len(ids)}|{sum(t > 0 for vv in v.values() for t in vv)}/{len(ids) * 6}|"
            )
    return "\n".join(lines)


def pair_table(data):
    lines = ["network,source,reader,F_minus_B_pp,R_minus_B_pp,F_minus_R_pp"]
    for r in data["cifar10"]:
        x, y = (100 * (r[k] - r["B"]) / r["B"] for k in "FR")
        lines.append(
            f"{r['network']},{r['source']},{r['reader']},{x:.8f},{y:.8f},{x - y:.8f}"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, nargs=2, metavar=("PANEL", "CONTROLS"))
    args = parser.parse_args()
    data = inputs()
    if args.archives:
        d = extract(*args.archives, data)
        check(data, d)
        print(json.dumps(d, indent=2, allow_nan=False))
    else:
        b = (HERE / "diagnostics.json").read_bytes().replace(b"\r\n", b"\n")
        require(digest(b) == PIN, "diagnostics digest")
        text = summarize(data, json.loads(b))
        require(
            text in (HERE / "README.md").read_text(encoding="utf8"), "diagnostic tables"
        )
        require(
            pair_table(data)
            == (HERE / "paired_changes.csv").read_text(encoding="utf8"),
            "individual changes",
        )
        print(text)
