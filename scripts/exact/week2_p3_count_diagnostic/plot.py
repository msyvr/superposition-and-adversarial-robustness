"""Recreate panel/dip figures from committed summaries; optional dictionary view.

No fitting occurs. Optional dictionary view needs private retained weights and
source checkpoints. All generated figures go to ignored results by default.
"""

import argparse
import json
from pathlib import Path

import diagnostic
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from iuha.config import ROOT

HERE = Path(__file__).resolve().parent


def panels(out):
    data = json.loads((HERE / "summary.json").read_text())
    rows = [f for f in data["fits"] if f["restart"] == 1]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for seed, color in [(1001, "#235789"), (1002, "#b85c38")]:
        r = [x for x in rows if x["seed"] == seed]
        s = [x["sparsity"] for x in r]
        for ax, key, factor in [
            (axes[0, 0], "count", 1), (axes[0, 1], "active_atoms", 1),
            (axes[1, 0], "largest_atom_activity_share", 100),
            (axes[1, 1], "heldout_fvu_percent", 1),
        ]:
            ax.plot(s, [factor * x[key] for x in r], "-o", color=color, label=f"SAE seed {seed}")
    r = [x for x in rows if x["seed"] == 1001]
    axes[0, 0].plot([x["sparsity"] for x in r], [x["stored_source_columns"] for x in r], "--s", color="black", label="Stored source columns")
    axes[0, 0].axhline(40, color="gray", ls=":", lw=1)
    titles = ["Effective count is not source-column count", "Low count need not mean few active atoms", "Low effective count accompanies concentrated activity", "Held-out reconstruction remains good"]
    labels = ["Count", "Active SAE atoms", "Largest atom share (%)", "Unexplained activation variance (%)"]
    for ax, title, label in zip(axes.flat, titles, labels):
        ax.set(title=title, ylabel=label, xlabel="Training sparsity S (source-feature absence probability)")
        ax.grid(alpha=.18)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Fixed P3 diagnostic panel: separate checkpoint trained at each S, restart 1\nTwo original SAE seeds; lines connect selected cases, not a dense sweep", fontsize=12)
    fig.savefig(out / "panel_diagnostic.png", dpi=180)
    plt.close(fig)

    saved = json.loads((HERE / "replay_summary.json").read_text())
    cases = [next(c for c in saved["cases"] if c["index"] == 7 and c["restart"] == r) for r in [1, 6]]
    ranks = json.loads((HERE / "plot_data.json").read_text())["cases"]
    names, colors = ["Restart 1: plateau", "Restart 6: dip"], ["#235789", "#b85c38"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.8), constrained_layout=True)
    x = np.arange(2)
    axes[0, 0].bar(x - .17, [c["original_model"]["stored_count"] for c in cases], .34, label="Stored source columns", color="#555555")
    axes[0, 0].bar(x + .17, [np.mean([f["count"] for f in c["fits"]]) for c in cases], .34, label="SAE effective count", color="#3d806a")
    axes[0, 0].set(xticks=x, xticklabels=names, ylabel="Count", title="Small source-count difference, large SAE-count difference", ylim=(0, 46))
    axes[0, 0].legend(fontsize=8)
    for i, case in enumerate(cases):
        axes[0, 1].plot(np.arange(1, 11), 100 * np.array(ranks[i]["mean_top10_activity_shares"]), "-o", color=colors[i], label=names[i])
        axes[1, 1].scatter([i - .05, i + .05], [100 * f["heldout_fvu"] for f in case["fits"]], color=colors[i], s=45)
    axes[0, 1].set(xlabel="Atom activity rank", ylabel="Activity share (%)", title="One atom dominates the dipped run")
    axes[0, 1].legend(fontsize=8)
    means = [100 * c["fits"][0]["exact_input_moments"]["mean_energy_fraction"] for c in cases]
    axes[1, 0].bar(names, means, color=colors)
    axes[1, 0].set(ylabel="Uncentered energy from the mean (%)", title="Exact input-law moments confirm a mean offset", ylim=(0, 55))
    for i, value in enumerate(means):
        axes[1, 0].text(i, value + 1, f"{value:.4f}%", ha="center")
    axes[1, 1].set(xticks=x, xticklabels=names, xlim=(-.5, 1.5), ylabel="Unexplained held-out variance (%)", title="Both runs reconstruct well", ylim=(0, .04))
    fig.suptitle("Same training sparsity S = 0.426385; different toy-training restarts\nOriginal raw SAE settings and seeds 1001/1002; no tuning", fontsize=12)
    fig.savefig(out / "dip_comparison.png", dpi=180)
    plt.close(fig)


def dictionary_plot(folder, checkpoints, out):
    cfg = diagnostic.settings()
    case = next(c for c in cfg["cases"] if c["index"] == 29)
    w = diagnostic.load_checkpoint(checkpoints / case["filename"], case).astype(float)
    h = diagnostic.codes(w.astype(np.float32), case["sparsity"], cfg["input_seed_offset"] + case["restart"], cfg).numpy().astype(float)
    stored = np.linalg.norm(w, axis=0) >= cfg["stored_norm"]
    true = w[:, stored] / np.linalg.norm(w[:, stored], axis=0)
    test = diagnostic.codes(w.astype(np.float32), case["sparsity"], cfg["holdout_seed_offset"] + case["restart"], cfg).numpy().astype(float)
    fits = []
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    for col, seed in enumerate(cfg["sae_seeds"]):
        z = np.load(folder / f"sae_seed{seed}.npz", allow_pickle=False)
        a, b = z["encoder_weight"].astype(float), z["encoder_bias"].astype(float)
        fits.append(dict(seed=seed, **diagnostic.summarize(w, a, b, h, test, case, cfg)))
        a = a[np.maximum(h @ a.T + b, 0).sum(axis=0) > 0]
        u = a / np.linalg.norm(a, axis=1, keepdims=True)
        gram = u @ u.T
        off = gram.copy()
        np.fill_diagonal(off, np.inf)
        nearest = off.argmin(axis=1)
        order = [v for i, j in enumerate(nearest) if i < j and nearest[j] == i for v in [i, int(j)]]
        im = axes[0, col].imshow(gram[np.ix_(order, order)], vmin=-1, vmax=1, cmap="RdBu_r")
        axes[0, col].set(title=f"Seed {seed}: {len(a)} active atoms, {len(order)//2} opposite pairs", xlabel="Active atom (pair order)", ylabel="Active atom (pair order)")
        axes[1, 0].hist(np.max(np.abs(true.T @ u.T), axis=1), bins=np.linspace(0, 1, 21), histtype="step", linewidth=2, label=str(seed))
    fig.colorbar(im, ax=axes[0, :], label="Cosine between SAE atom directions", shrink=.8)
    axes[1, 0].axvline(.9, color="gray", ls="--", label="0.9 reference")
    axes[1, 0].set(xlabel="Closest SAE atom: absolute cosine with source column", ylabel="Stored source columns (98 total)", title="Neither fit closely recovers the 98 source directions", xlim=(0, 1))
    axes[1, 0].legend()
    values = [100 * f["heldout_fvu"] for f in fits]
    axes[1, 1].bar([str(f["seed"]) for f in fits], values, color=["#235789", "#3d806a"])
    axes[1, 1].set(xlabel="SAE seed", ylabel="Unexplained held-out variance (%)", title="Reconstruction is good despite source mismatch", ylim=(0, .03))
    fig.suptitle("Local P3 diagnostic: one fixed 100-feature / 20-dimensional code\nOriginal settings; two original SAE seeds; no parameter search", fontsize=13)
    fig.savefig(out / "retained_dictionary_diagnostic.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/week2_p3_count_plots")
    parser.add_argument("--dictionary-dir", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    panels(args.out)
    if args.dictionary_dir:
        if not args.checkpoint_dir:
            parser.error("--dictionary-dir also requires --checkpoint-dir")
        dictionary_plot(args.dictionary_dir, args.checkpoint_dir, args.out)
    print(f"Figures saved under {args.out}")


if __name__ == "__main__":
    main()
