"""Replay the exploratory X3 control contrasts from scalar records only."""

import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
PIN = "5fa77714c84661bb0ef35a039f7935bac16985d608e119ba7df193814becb0eb"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def load():
    raw = (HERE / "readings.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == PIN, "unexpected readings")
    return json.loads(raw)


def geometry(r):
    b, f, rot = r["cos2"]
    require(0 <= f < b <= 1 and math.isclose(b, rot, abs_tol=1e-12), "cosines")
    require(0 <= r["isolated"] <= min(r["dimensions"], r["active"]), "isolated columns")


def contrasts(r, transfer=False):
    width = 8192 if transfer else 2048
    require(all(1 <= r[k] <= width for k in ("BFRM" if transfer else "BFRMP")), "count")
    h = r["head"]
    require(set(h) == (set("FR") if transfer else {"MM", "MR", "RM", "RR"}), "readers")
    require(all(0 <= share <= 1 for share in h.values()), "share")
    raw = 100 * (r["F"] - r["R"]) / r["B"]
    matched = 100 * (r["M"] - r["R"]) / r["B"]
    if transfer:
        return raw, matched, 100 * (h["F"] - h["R"])
    require(r["R"] == r["R0"], "rotation replay")
    require(r["scale"] > 0 and math.isclose(r["penalty"] * r["scale"], 0.1), "penalty")
    return (
        raw,
        matched,
        100 * (r["P"] - r["R"]) / r["B"],
        100 * (h["MM"] - h["RR"]),
        100 * (h["MM"] - h["MR"]),
        100 * (h["RM"] - h["RR"]),
    )


def average(rows):
    return tuple(map(mean, zip(*rows, strict=True)))


def comparison(data):
    """Top-five mass in percentage points. Each network gets equal weight."""
    from statistics import stdev

    rows = data["cifar10"]
    cells = []
    raw = []
    matched = []
    for i in range(1, 6):
        group = [r for r in rows if r["network"] == i]
        mm, mr, rm, rr = (
            mean([100 * r["head"][k] for r in group]) for k in ("MM", "MR", "RM", "RR")
        )
        # Average input contrast across fitted readers and half its change between readers.
        cells.append(
            (mm, mr, rm, rr, ((mm - mr) + (rm - rr)) / 2, ((mm - mr) - (rm - rr)) / 2)
        )
        vals = [contrasts(r) for r in group]
        raw.append(mean(x[0] for x in vals))
        matched.append(mean(x[1] for x in vals))
    lines = [
        "|Network|MM|MR|RM|RR|Input effect|Half interaction|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for i, vals in enumerate([*cells, average(cells)]):
        name = str(i + 1) if i < 5 else "Mean"
        lines.append("|" + name + "|" + "".join(f"{n:.3f}|" for n in vals))
    lines.extend(
        [
            "",
            "|Comparison|Network mean (pp)|95% t interval (5 networks)|Positive pairs|Minimum pair (pp)|",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for k, (name, v) in enumerate([("Raw", raw), ("Norm matched", matched)]):
        half = 2.7764451051977987 * stdev(v) / math.sqrt(len(v))
        mu = mean(v)
        a = [contrasts(r)[k] for r in rows]
        lines.append(
            f"|{name}|{mu:+.2f}|[{mu - half:+.2f}, {mu + half:+.2f}]|{sum(t > 0 for t in a)}/30|{min(a):+.4f}|"
        )
    rotation = [100 * (r["R"] - r["B"]) / r["B"] for r in rows]
    reduction = mean(100 * (1 - r["cos2"][1] / r["cos2"][0]) for r in rows)
    lines.extend(
        [
            "",
            f"Rotation alone averaged {mean(rotation):+.2f} pp relative to B (pair SD {stdev(rotation):.2f} pp). Mean squared cosine fell by {reduction:.1f}% on average across the CIFAR dictionaries.",
        ]
    )
    return lines


def certificates(data):
    raw = (HERE / "geometry.json").read_bytes().replace(b"\r\n", b"\n")
    require(
        hashlib.sha256(raw).hexdigest()
        == "caf93622505d07015316d59c9384de78282bb8dc0d1f4c819b66733bc0a39e1d",
        "certificate file",
    )
    entries = json.loads(raw)
    by = {(r["network"], r["source"]): r for r in data["cifar10"]}
    by[6, 1003] = data["imagenet"]
    require(
        len(entries) == 16
        and {(r["network"], r["source"]) for r in entries} == set(by),
        "certificate grid",
    )
    for g in entries:
        i = g["network"]
        expected = by[i, g["source"]]
        c = g["certificate"]
        require(
            c["converged"]
            and c["rows"] == expected["dimensions"]
            and c["columns"] == expected["active"]
            and c["isolated"] == expected["isolated"]
            and g["cos2"] == expected["cos2"],
            "geometry identity",
        )
        require(
            0 <= c["max_relative_norm_change"] < 1e-12
            and 0 <= c["orth_error"] < 1e-9
            and 0 <= c["residual_error"] < 1e-8
            and abs(c["frame_potential"] / c["lower_bound"] - 1) < 1e-9,
            "frame certificate",
        )
        if i != 6:
            require(
                g["source_sha"] == expected["source_sha256"]
                and 0 <= g["displacement_gap"] < 1e-10
                and 0 <= g["gram_error"] < 1e-10,
                "rotation certificate",
            )


def report(data):
    rows = data["cifar10"]
    keys = list(itertools.product(range(1, 6), range(1003, 1006), (1001, 1002)))
    require(
        sorted((r["network"], r["source"], r["reader"]) for r in rows) == keys,
        "panel grid",
    )
    require(
        len({r["checkpoint_sha256"] for r in rows}) == 5
        and len({r["source_sha256"] for r in rows}) == 15
        and len({r["record_sha256"] for r in rows}) == 30,
        "duplicate identities",
    )
    table = [
        "|CIFAR-10 network|Raw|Matched|Penalty|Native top five|Fixed M|Fixed R|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    def line(label, values):
        return f"|{label}|" + "".join(f"{v:+.3f}|" for v in values)

    diagnostics = [
        "|Network|D|U5|U10|U16|U32|Raw top five|Trim|M/P (%)|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    passes = [0, 0, 0]
    network = []
    paired = []
    irregular = 0
    for i in range(1, 6):
        block = [r for r in rows if r["network"] == i]
        require(
            len({r["checkpoint_sha256"] for r in block}) == 1, "checkpoint mismatch"
        )
        for source in range(1003, 1006):
            a, b = [r for r in block if r["source"] == source]
            require(
                all(
                    a[k] == b[k]
                    for k in (
                        "source_sha256",
                        "dimensions",
                        "active",
                        "isolated",
                        "cos2",
                        "scale",
                        "training_seed",
                    )
                ),
                "source mismatch",
            )
            geometry(a)
            irregular += a["isolated"] > 0
        require(
            all(r["training_seed"] == [43, 44, 42, 43, 44][i - 1] for r in block),
            "training seed",
        )
        values = [contrasts(r) for r in block]
        d = mean(math.log(r["F"] / r["R"]) for r in block)
        keys = (
            "remaining_5",
            "remaining_10",
            "remaining_16",
            "remaining_32",
            "top5_pp",
            "abs_trim_error",
        )
        require(
            all(math.isfinite(r["raw_checks"][k]) for k in keys for r in block),
            "invalid raw diagnostic",
        )
        u5, u10, u16, u32, head, trim = [
            mean(r["raw_checks"][k] for r in block) for k in keys
        ]
        gap = 100 * (mean(r["M"] for r in block) / mean(r["P"] for r in block) - 1)
        for j, ok in enumerate(
            (d > 0 and u16 < d / 2, head < 0, d > 0 and trim < 0.01 * d)
        ):
            passes[j] += ok
        diagnostics.append(
            f"|{i}|{d:+.6f}|{u5:+.6f}|{u10:+.6f}|{u16:+.6f}|{u32:+.6f}|{head:+.4f}|{trim:.7f}|{gap:+.3f}|"
        )
        paired.extend(values)
        result = average(values)
        network.append(result)
        group = "standard" if i <= 2 else "adversarial"
        table.append(line(f"{i} ({group})", result))
    table.extend(
        [
            line("Standard", average(network[:2])),
            line("Adversarial", average(network[2:])),
            line("All five", average(network)),
            line("Networks 2–5", average(network[1:])),
        ]
    )
    positive = [sum(v[k] > 0 for v in paired) for k in range(3)]
    both = sum(max(v[4:]) < 0 for v in network)
    table.extend(
        [
            "",
            f"Positive CIFAR-10 pairs out of 30 were {positive[0]} raw, {positive[1]} matched and {positive[2]} with the penalty control. {irregular}/15 dictionaries required isolated columns. Both fixed readers showed a lower top-five share on {both}/5 networks.",
            "",
        ]
    )
    table.extend(diagnostics)
    table.extend(
        [
            "",
            f"Networks meeting the three raw checks in order were {passes[0]}/5, {passes[1]}/5 and {passes[2]}/5.",
            "",
        ]
    )
    t = data["imagenet"]
    geometry(t)
    require(abs(t["norms"]["M"] / t["norms"]["R"] - 1) < 1e-6, "norm matching")
    require(
        sorted((r["source"], r["reader"]) for r in t["readers"])
        == [(1003, 1001), (1003, 1002)],
        "transfer grid",
    )
    table.extend(["|ImageNet reader|Raw|Matched|Raw top five|", "|---|---:|---:|---:|"])
    values = []
    for r in sorted(t["readers"], key=lambda r: r["reader"]):
        values.append(contrasts(r, True))
        table.append(line(r["reader"], values[-1]))
    table.extend(
        [
            line("Mean", average(values)),
            "",
            f"ImageNet had {t['active']:,} active columns in {t['dimensions']:,} dimensions. Mean squared cosine changed from {t['cos2'][0]:.6f} to {t['cos2'][1]:.6f}.",
        ]
    )
    certificates(data)
    table.extend(["", *comparison(data)])
    return "\n".join(table)


if __name__ == "__main__":
    text = report(load())
    require(
        text in (HERE / "README.md").read_text(encoding="utf-8"), "README tables differ"
    )
    print(text)
