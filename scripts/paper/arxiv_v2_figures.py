"""Figures for the short paper's arXiv v2 (the alternate presentation), from committed results only.

Figure 4 (the count on set (b)) and Figure 5 (the TopK error across model sets) are redrawn: five-model means with
95% t intervals in place of fitted lines, the registered slopes beside them, and both ImageNet series on one scale.
Three appendix figures plot values the paper already reports: the toy's count against its stored count (P3), the
count under a rescale of one model's activations (P5, with C3's norm ratio), and the TopK refits to 150 epochs (B2).
No new result is computed. Figure 4's original is drawn by scripts/set_b/week6_c1/figures.py, which is unchanged.

    uv run python scripts/paper/arxiv_v2_figures.py

Writes PDFs (TrueType fonts) and PNGs to paper-figures/arxiv-v2/.
"""
import collections
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "paper-figures" / "arxiv-v2"
OUT.mkdir(parents=True, exist_ok=True)

C_P, C_G, GRAYC = "#2a78d6", "#eb6834", "#8a8a8a"
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "legend.fontsize": 7, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
    "axes.titlelocation": "left",
})
T4 = 2.7764451051977987  # t quantile, 0.975, 4 df (five models per epsilon)
EPS = [0.0, 0.01, 0.02, 0.03]


def load(rel):
    p = REPO / rel
    if not p.exists():
        raise FileNotFoundError(rel)
    return json.loads(p.read_text(encoding="utf-8"))


def rows(rel):
    with (REPO / rel).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)
    print("wrote", name)


def mean_ci(v):
    n = len(v)
    m = sum(v) / n
    sd = (sum((x - m) ** 2 for x in v) / (n - 1)) ** 0.5
    return m, T4 * sd / n ** 0.5


def by_eps(eps, vals):
    g = collections.defaultdict(list)
    for e, v in zip(eps, vals):
        g[float(e)].append(float(v))
    return g


def means_panel(ax, d, p_label):
    """Five-model means with 95% t intervals, joined by segments; single models faint."""
    for key, col, mk, lab, dx in (("p_normalized", C_P, "o", p_label, -0.0007),
                                  ("g_normalized", C_G, "s", "G (global rescale)", 0.0007)):
        g = by_eps(d["epsilons"], d[key])
        for e in EPS:
            ax.scatter([e + dx] * len(g[e]), g[e], s=7, color=col, alpha=0.3, linewidths=0, zorder=2)
        ms = [mean_ci(g[e]) for e in EPS]
        ax.errorbar([e + dx for e in EPS], [m for m, _ in ms], yerr=[c for _, c in ms], color=col, marker=mk, ms=3.5,
                    lw=1.4, capsize=2, ls="-" if key == "p_normalized" else "--", label=lab, zorder=3)
    ax.set_xticks(EPS)
    ax.set_xlabel("Training ε (ℓ∞)")


def forest(ax, items, fmt="+.1f"):
    ys = list(range(len(items)))[::-1]
    for y, (lab, d, col) in zip(ys, items):
        ax.plot([d["low"], d["high"]], [y, y], color=col, lw=2.0, solid_capstyle="butt")
        ax.plot(d["estimate"], y, "o", color=col, ms=4.5, mec="white", mew=0.7)
        near_zero = d["low"] < 0.15 * ax.get_xlim()[1]  # a centered label would cross the zero line: start it at the interval
        ax.text(max(d["low"], 0) + (3 if near_zero else 0) if near_zero else d["estimate"], y + 0.2,
                f"{d['estimate']:{fmt}} [{d['low']:{fmt}}, {d['high']:{fmt}}]", fontsize=6.5,
                ha="left" if near_zero else "center", va="bottom", color=INK)
    ax.axvline(0, color=MUTED, lw=0.8, ls=(0, (3, 2)))
    ax.set_yticks(ys, [it[0] for it in items])
    ax.set_ylim(-0.6, len(items) - 0.15)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


# Figure 4: the count on set (b)
def fig4():
    d = load("scripts/set_b/week5_c5/c4_primary_t4x5_ref.json")["measures"]["count"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 2.5), gridspec_kw={"width_ratios": [1.15, 1]})
    means_panel(a, d, "P (raw)")
    a.set_ylabel("Value / mean of ε = 0 models")
    a.set_title("Effective feature count, 20 models")
    a.legend(loc="upper left")
    b.set_xlim(-12, 205)
    forest(b, [("R_P (raw)", d["r_p"], C_P), ("R_G (global rescale)", d["r_g"], C_G),
               ("Δ = paired P − G", d["delta"], INK)])
    b.set_xlim(-12, 205)
    b.set_xlabel("Normalized slope across ε (95% t interval, 18 df)")
    b.set_title("Registered test: remains")
    fig.tight_layout()
    save(fig, "count_five_runs_alt")


# Figure 5: the TopK error across model sets
def fig5():
    tb = load("scripts/set_b/week5_c5/c4_primary_t4x5_ref.json")["measures"]["topk"]
    r50 = load("scripts/set_a/week3_c6/set_a_c6_resnet50.json")
    r18 = load("scripts/set_a/week5_resnet18/outcome.json")
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 2.6), gridspec_kw={"width_ratios": [1, 1.1]})
    means_panel(a, tb, "P (standardized)")
    a.set_ylabel("TopK error / ε = 0 error")
    a.set_title("CIFAR-10 ResNet-18s, ℓ∞, five runs per ε")
    a.legend(loc="lower right", title=f"slopes: P {tb['r_p']['estimate']:+.1f} [{tb['r_p']['low']:+.1f}, {tb['r_p']['high']:+.1f}];"
             f"\nG {tb['r_g']['estimate']:+.1f} [{tb['r_g']['low']:+.1f}, {tb['r_g']['high']:+.1f}] (18 df)", title_fontsize=6.5)
    eps = [0, 1, 3, 5]
    for d, lab, solid in ((r50, "ResNet-50", False), (r18, "ResNet-18 (preliminary)", True)):
        for key, col, mk in (("topk_standardize_k16", C_P, "o"), ("topk_rescale_k16", C_G, "s")):
            v = d["values"][key]
            b.plot(eps, [x / v[0] for x in v], color=col, lw=1.4 if solid else 1.0, ls="-" if key.endswith("standardize_k16") else "--",
                   marker=mk, ms=3.5, mfc=col if solid else "white", mew=1.0, alpha=1.0 if solid else 0.85)
        rp = d["outcomes"]["topk"]["r_p"]
        y_end = d["values"]["topk_standardize_k16"][-1] / d["values"]["topk_standardize_k16"][0]
        b.text(5.15, y_end, f"{lab}\nP slope {rp['estimate']:+.3f}\n[{rp['low']:+.3f}, {rp['high']:+.3f}], 2 df",
               fontsize=6.3, va="center", color=INK)
    b.axhline(1, color=MUTED, lw=0.7)
    b.set_xticks(eps)
    b.set_xlim(-0.3, 7.9)
    b.set_xlabel("Training ε (ℓ2)")
    b.set_title("ImageNet ResNets, one released model per ε")
    b.plot([], [], color=MUTED, lw=1.0, marker="o", mfc="white", label="open: ResNet-50")
    b.plot([], [], color=MUTED, lw=1.4, marker="o", label="filled: ResNet-18")
    b.legend(loc="lower left", fontsize=6.5)
    fig.tight_layout()
    save(fig, "topk_model_sets_alt")


# Appendix: P3, the count against the stored count in the toy
def fig_p3():
    d = load("scripts/toy/week2_b3/p3.json")
    bs = sorted(d["by_sparsity"], key=lambda r: r["sparsity"])
    s = [r["sparsity"] for r in bs]
    fig, ax = plt.subplots(figsize=(4.6, 2.4))
    ax.plot(s, [r["stored_count_mean"] for r in bs], color=GRAYC, lw=1.5, marker="o", ms=2.5, label="stored count")
    ax.plot(s, [r["count_raw_mean"] for r in bs], color=C_P, lw=1.5, marker="s", ms=2.5, label="effective count (raw)")
    ax.axhline(40, color=C_G, lw=0.9, ls=(0, (3, 2)))
    ax.text(0.0, 42, "twice the hidden width (40)", fontsize=6.5, color=C_G)
    ax.set(xlabel="Sparsity S (standard arm, mean of ten restarts)", ylabel="Features")
    ax.legend(loc="upper left")
    fig.tight_layout()
    save(fig, "toy_count_saturation")


# Appendix: the count under a rescale of one model's activations (values reported in the results section)
def fig_p5():
    pc = rows("scripts/set_b/week3_c4/p5_counts.csv")
    cal = load("scripts/set_b/week4_c3/c3_calibration.json")
    scale = sorted((float(r["c"]), float(r["mean"]), float(r["sd"])) for r in pc if r["kind"] == "scale")
    lam = sorted((0.1 / float(r["lambda"]), float(r["mean"])) for r in pc if r["kind"] == "lambda")
    fig, a = plt.subplots(figsize=(4.6, 2.4))
    a.errorbar([x[0] for x in scale], [x[1] for x in scale], yerr=[x[2] for x in scale], color=C_P, lw=1.4, marker="o",
               ms=3.5, capsize=2, label="activations × c, λ = 0.1")
    a.scatter([x for x, _ in lam], [y for _, y in lam], marker="D", s=18, color=C_G, zorder=3, label="unscaled, λ = 0.1 / c")
    a.axvline(cal["ratio"], color=MUTED, lw=0.8, ls=(0, (3, 2)))
    a.text(cal["ratio"] * 1.05, 100, f"norm ratio, ε = 0.03\nover ε = 0: {cal['ratio']:.2f}", fontsize=6.5, color=MUTED, va="top")
    a.set_xscale("log", base=2)
    a.set_xticks([0.5, 1, 2, 4], ["0.5", "1", "2", "4"])
    a.set(xlabel="Scale c", ylabel="Effective count (five SAE seeds)")
    a.legend(loc="lower right")
    fig.tight_layout()
    save(fig, "scale_response")


# Appendix: TopK refits to 150 epochs
def fig_refit():
    fig, ax = plt.subplots(figsize=(4.6, 2.4))
    for rel, run, mk in (("scripts/set_b/week4_b2/b2_topk_refit_summary.json", "run 0", "o"),
                         ("scripts/set_b/week5_b2/b2_x2_topk_refit_summary.json", "run 3", "^")):
        bc = load(rel)["by_condition"]
        for cond, col, ls, lab in (("standardize", C_P, "-", "P"), ("rescale", C_G, "--", "G")):
            tr = bc[cond]["ratio_track"]
            ep = sorted(int(k) for k in tr)
            ax.plot(ep, [tr[str(k)]["ratio"] for k in ep], color=col, ls=ls, lw=1.3, marker=mk, ms=3.5, label=f"{lab}, {run}")
    ax.axvline(50, color=MUTED, lw=0.8, ls=(0, (3, 2)))
    ax.text(52, 6.3, "registered\n50 epochs", fontsize=6.5, color=MUTED, va="top")
    ax.set(xlabel="Autoencoder training epochs", ylabel="TopK error ratio, ε = 0.03 / ε = 0")
    ax.legend(loc="lower right", ncol=2)
    fig.tight_layout()
    save(fig, "topk_refit")


if __name__ == "__main__":
    fig4()
    fig5()
    fig_p3()
    fig_p5()
    fig_refit()
