"""Week 4 B2: the report on the 150-epoch TopK refit (b2_topk_refit.py writes the fits; this reads them).

Written by team iuha (Track B). Per condition, at epoch 50 and at epoch 150, each model's error (the mean of its two
seeds) and the rise between run 0's ε = 0 and ε = 0.03 models: the ratio, which is the ε = 0.03 model's value
normalized by the ε = 0 one as the primary normalizes, and the difference. Beside them, the spread between the seeds,
and each fit's epoch-50 error here against C1's (A100) as a platform check.

  uv run --with matplotlib python scripts/set_b/week4_b2/b2_topk_refit_report.py   (rewrites the report from the fits)
"""

import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONDITIONS = ("standardize", "rescale")
LOW, HIGH = ("t4", 0.0, 0), ("adversarial", 0.03, 0)
SEEDS = (1001, 1002)
EPOCHS = (50, 150)
K = 16


def errors_at(state: dict, model: tuple, condition: str, epoch: int) -> list[float]:
    group, eps, run = model
    return [state["fits"][f"{group}/eps_{eps}/run_{run}/{condition}/seed_{s}"]["epoch_errors"][epoch - 1]
            for s in SEEDS]


def rise(state: dict, condition: str, epoch: int) -> dict:
    low, high = errors_at(state, LOW, condition, epoch), errors_at(state, HIGH, condition, epoch)
    e0, e3 = statistics.mean(low), statistics.mean(high)
    return {"epoch": epoch, "eps0": e0, "eps003": e3, "eps0_seeds": low, "eps003_seeds": high,
            "ratio": e3 / e0, "difference": e3 - e0,
            "seed_spread": {"eps0": abs(low[0] - low[1]), "eps003": abs(high[0] - high[1])}}


def platform_check(state: dict, late_decline: dict) -> list[dict]:
    """Each fit's epoch-50 error here against C1's, which ran the same fit for 50 epochs on an A100."""
    c1 = {(f["group"], f["epsilon"], f["run"], f["condition"], f["seed"]): f["error"]
          for f in late_decline["fits"] if f["k"] == K}
    rows = []
    for group, eps, run in (LOW, HIGH):
        for condition in CONDITIONS:
            for seed in SEEDS:
                here = state["fits"][f"{group}/eps_{eps}/run_{run}/{condition}/seed_{seed}"]["epoch_errors"][49]
                theirs = c1[(group, eps, run, condition, seed)]
                rows.append({"fit": f"{group}/eps_{eps}/{condition}/seed_{seed}", "here_at_50": here,
                             "c1_at_50": theirs, "relative_difference": (here - theirs) / theirs})
    return rows


def summarize(state: dict, late_decline: dict) -> dict:
    by_condition = {}
    for condition in CONDITIONS:
        at = {str(e): rise(state, condition, e) for e in EPOCHS}
        by_condition[condition] = {
            "at": at,
            "ratio_change": at["150"]["ratio"] / at["50"]["ratio"] - 1,
            "difference_change": at["150"]["difference"] / at["50"]["difference"] - 1,
            "eps0_error_change": at["150"]["eps0"] / at["50"]["eps0"] - 1,
            "eps003_error_change": at["150"]["eps003"] / at["50"]["eps003"] - 1}
    return {"by_condition": by_condition, "platform_check": platform_check(state, late_decline)}


def plot(path: Path, state: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = {LOW: "#1f6feb", HIGH: "#cf222e"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, condition in zip(axes[:2], CONDITIONS, strict=True):
        for model, colour in colours.items():
            for seed, style in zip(SEEDS, ("-", "--"), strict=True):
                e = state["fits"][f"{model[0]}/eps_{model[1]}/run_{model[2]}/{condition}/seed_{seed}"]["epoch_errors"]
                ax.plot(range(1, len(e) + 1), e, color=colour, ls=style, lw=1.2,
                        label=f"ε = {model[1]}, seed {seed}")
        ax.set_yscale("log")
        ax.set_title(f"{condition}, k = {K}: error after each epoch")
    axes[0].set_ylabel("TopK error (fraction unexplained)")
    axes[1].legend(frameon=False, fontsize=8)
    for condition, style in zip(CONDITIONS, ("-", "--"), strict=True):
        n = len(state["fits"][f"t4/eps_0.0/run_0/{condition}/seed_1001"]["epoch_errors"])
        ratios = [rise(state, condition, e)["ratio"] for e in range(1, n + 1)]
        axes[2].plot(range(1, n + 1), ratios, color="0.2", ls=style, label=condition)
    axes[2].set_title("ε = 0.03 error over ε = 0 error (run 0)")
    axes[2].legend(frameon=False)
    for ax in axes:
        ax.axvline(50, color="0.6", lw=0.8, ls=":")
        ax.set_xlabel("epoch")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def markdown(summary: dict, state: dict) -> str:
    model = next(iter(state["models"].values()))
    lines = ["# Week 4 B2: run 0's ε = 0 and ε = 0.03 models refit for 150 epochs (k = 16)", "",
             ("Each model's TopK error, the mean of seeds 1001 and 1002, after epoch 50 and epoch 150 of the same fits. "
             "Ratio: the ε = 0.03 error over the ε = 0 error, the form the primary's normalized slopes read."), "",
             "| Condition | Epoch | ε = 0 | ε = 0.03 | Ratio | Difference | Seed spread (ε = 0, ε = 0.03) |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for condition, body in summary["by_condition"].items():
        for epoch, r in body["at"].items():
            lines.append(f"| {condition} | {epoch} | {r['eps0']:.5f} | {r['eps003']:.5f} | {r['ratio']:.3f} | "
                         f"{r['difference']:+.5f} | {r['seed_spread']['eps0']:.5f}, {r['seed_spread']['eps003']:.5f} |")
    lines += ["", "From epoch 50 to 150:", ""]
    for condition, body in summary["by_condition"].items():
        lines.append(f"- **{condition}:** the ε = 0 error changes {body['eps0_error_change']:+.1%}, the ε = 0.03 "
                     f"error {body['eps003_error_change']:+.1%}; the ratio {body['ratio_change']:+.1%}, the "
                     f"difference {body['difference_change']:+.1%}.")
    worst = max(abs(r["relative_difference"]) for r in summary["platform_check"])
    lines += ["", (f"**Platform check.** Each fit's epoch-50 error here ({model['device']}, torch {model['torch']}) "
              f"against C1's 50-epoch fit (A100, TF32 off): largest relative difference {worst:.2%}."), ""]
    return "\n".join(lines)


def write_report(state: dict, late_decline: dict, out_dir: Path) -> None:
    summary = summarize(state, late_decline)
    (out_dir / "b2_topk_refit_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    (out_dir / "b2_topk_refit.md").write_text(markdown(summary, state), encoding="utf-8")
    plot(out_dir / "b2_topk_refit.png", state)
    print(markdown(summary, state))


if __name__ == "__main__":
    write_report(json.loads((HERE / "b2_topk_refit.json").read_text(encoding="utf-8")),
                 json.loads((HERE / "b2_topk_late_decline.json").read_text(encoding="utf-8")), HERE)
