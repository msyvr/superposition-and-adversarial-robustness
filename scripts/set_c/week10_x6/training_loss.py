"""Reproduce the k=16 training-loss diagnostic from the saved X6 fits."""
import json
from pathlib import Path
from statistics import mean


def loss_table(folder):
    lines = [
        "| Condition | Epoch | CL | NCL | NCL − CL | NCL / CL |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for condition in ("standardize", "rescale", "raw"):
        curves = {}
        for model in ("CL", "NCL"):
            doc = json.loads((folder / "records" / f"{model}_{condition}_topk.json").read_text())
            pairs = [v for v in doc["fits"] if v["k"] == 16]
            if sorted(v["seed"] for v in pairs) != [1001, 1002]:
                raise ValueError("unexpected seeds")
            histories = [v["fit"]["epoch_losses"] for v in pairs]
            if any(len(h) != 50 for h in histories):
                raise ValueError("expected 50 epochs")
            curves[model] = list(map(mean, zip(*histories, strict=True)))
        for epoch in (30, 41, 50):
            cl, ncl = (curves[key][epoch - 1] for key in ("CL", "NCL"))
            lines.append(
                f"| {condition} | {epoch} | {cl:.5f} | {ncl:.5f} | "
                f"{ncl - cl:+.5f} | {ncl / cl:.4f} |"
            )
    return "\n".join(lines)


if __name__ == "__main__":
    print(loss_table(Path(__file__).parent))
