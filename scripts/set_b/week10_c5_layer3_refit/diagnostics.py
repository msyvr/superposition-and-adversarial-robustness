"""Print the descriptive layer3.1 checks after replaying the frozen endpoint analysis."""

import json
from statistics import mean

from replay import HERE, replay


def diagnostics():
    if replay() != json.loads((HERE / "summary.json").read_bytes()):
        raise ValueError("Summary changed")
    rows = [
        json.loads(p.read_bytes()) for p in sorted((HERE / "records").glob("*.json"))
    ]
    groups = {}
    for row in rows:
        key = row["identity"]["key"]
        eps = key.split("/")[1]
        fit = row["fit"]
        groups.setdefault((fit["condition"], eps), []).append(fit)
    for condition in ("standardize", "rescale"):
        low, high = (groups[condition, e] for e in ("eps_0.0", "eps_0.03"))
        ratios = [
            mean(f["epoch_errors"][i] for f in high)
            / mean(f["epoch_errors"][i] for f in low)
            for i in range(150)
        ]
        print(condition, "ratios at 50, 75, 100, 125, 150 and range at 101-150")
        print([round(ratios[e - 1], 4) for e in (50, 75, 100, 125, 150)])
        print(min(ratios[100:]), max(ratios[100:]))
        for eps, group in ((0.0, low), (0.03, high)):
            if len(group) != 6:
                raise ValueError("Endpoint coverage")
            declines = [
                100 * (1 - f["epoch_losses"][149] / f["epoch_losses"][140])
                for f in group
            ]
            window = [n for f in group for n in f["epoch_dead_latents"][100:]]
            print("Dead range 101-150", min(window), max(window))
            dead = [f["epoch_dead_latents"][149] for f in group]
            jumps = [
                max(
                    100 * (f["epoch_errors"][i] / f["epoch_errors"][i - 1] - 1)
                    for i in range(101, 150)
                )
                for f in group
            ]
            print(
                eps,
                "mean decline (%)",
                mean(declines),
                "individual",
                [round(d, 3) for d in declines],
                "dead at 150",
                (min(dead), max(dead)),
                "largest one-step increases (%)",
                [round(j, 2) for j in jumps],
            )
    for job in sorted({r["slurm"] for r in rows}):
        labels = {
            "/".join(r["identity"]["key"].split("/")[:3])
            for r in rows
            if r["slurm"] == job
        }
        print(job, sorted(labels))


if __name__ == "__main__":
    diagnostics()
