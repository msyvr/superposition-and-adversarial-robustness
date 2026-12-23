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
    return "\n".join(table)


if __name__ == "__main__":
    text = report(load())
    require(
        text in (HERE / "README.md").read_text(encoding="utf-8"), "README tables differ"
    )
    print(text)
