"""Week 6 C1: the paper's final figures, written to paper-figures/ as PDF (for LaTeX) and PNG (for READMEs).

Reads only committed results files; no GPU, no network. From the repository root:

    MPLBACKEND=Agg uv run --with matplotlib --with scipy python scripts/set_b/week6_c1/figures.py

Figures (each recomputes its slopes from the per-model values and checks them against the committed JSON):
  count_five_runs  set (b), layer4.1, the count, P and G against epsilon (short paper, Figure 1)          #69
  primary          set (b), layer4.1, the count and the TopK error, P and G against epsilon                #69
  p5               P5: the count and the TopK error against the activations' scale c                       #33
  calibration      week 4 C3: P5's curve at the measured norm ratio, predicted against observed change     #36
  set_a            set (a), layer4, ImageNet ResNet-50s (#54) and ResNet-18s (#78), P and G against epsilon (preliminary)
  comparisons      week 8 Z1: the three ImageNet series side by side, P and G against each series' own epsilon  #96
  sign_calls       week 8 Z1: the eight registered sign calls, each series' interval against zero              #96
Still to come: the other stages (week 4 C5).
"""
import argparse
import csv
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
VALUES = ROOT / "scripts/set_b/week5_c5/c4_values_t4x5_ref.csv"
PRIMARY_JSON = ROOT / "scripts/set_b/week5_c5/c4_primary_t4x5_ref.json"
P5_COUNTS = ROOT / "scripts/set_b/week3_c4/p5_counts.csv"
P5_TOPK = ROOT / "scripts/set_b/week3_c4/p5_topk.csv"
CALIBRATION = ROOT / "scripts/set_b/week4_c3/c3_calibration.json"
SET_A = {"ResNet-50": ROOT / "scripts/set_a/week3_c6/set_a_c6_resnet50.json",
         "ResNet-18": ROOT / "scripts/set_a/week5_resnet18/outcome.json"}
# Week 8 Z1: the series of the December 5 comparisons, keyed as week 7 Z3's sign_calls.json keys them.
SERIES = {"resnet50_l2": ("ResNet-50 ℓ2", SET_A["ResNet-50"], "Training ε (ℓ2)"),
          "resnet18_l2": ("ResNet-18 ℓ2", SET_A["ResNet-18"], "Training ε (ℓ2)"),
          "resnet18_linf": ("ResNet-18 ℓ∞", ROOT / "scripts/set_a/week7_linf/set_a_c6_resnet18_linf.json",
                            "Training ε (ℓ∞, ×1/255)")}
SIGN_CALLS = ROOT / "scripts/set_a/week7_linf/sign_calls.json"

# Two categorical slots (blue, orange), validated for colour-vision deficiency; marker shape repeats the identity.
C_P, C_G = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
LABELS = {"count": "Effective feature count", "topk": "TopK error, k = 16"}
P_NAME = {"count": "P (raw)", "topk": "P (standardized)"}

matplotlib.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "legend.fontsize": 7, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
})


def slope_ci(x, y):
    """Least-squares slope with a 95 percent t interval on n - 2 degrees of freedom."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    res = stats.linregress(x, y)
    half = stats.t.ppf(0.975, len(x) - 2) * res.stderr
    return res.slope, res.slope - half, res.slope + half, res.intercept


def r1(x):
    """One decimal, rounded once from full precision (182.8499 -> 182.8), never via the three-decimal report value."""
    return Decimal(repr(float(x))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)


def read_values():
    with VALUES.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    out = {}
    for m in ("count", "topk"):
        r = [x for x in rows if x["measure"] == m]
        out[m] = {k: np.array([float(x[c]) for x in r])
                  for k, c in (("eps", "epsilon"), ("p", "p_normalized"), ("g", "g_normalized"))}
    return out


def check_against_json(vals):
    """The recomputed slopes must match the committed primary result; stop if they do not."""
    if not PRIMARY_JSON.exists():
        print(f"note: {PRIMARY_JSON.name} not found; slopes not cross-checked")
        return
    numbers = []

    def walk(x):
        if isinstance(x, dict):
            for y in x.values():
                walk(y)
        elif isinstance(x, list):
            for y in x:
                walk(y)
        elif isinstance(x, (int, float)) and not isinstance(x, bool):
            numbers.append(float(x))

    with PRIMARY_JSON.open(encoding="utf-8") as stream:
        walk(json.load(stream))
    for m, v in vals.items():
        for name, y in (("R_P", v["p"]), ("R_G", v["g"]), ("delta", v["p"] - v["g"])):
            for q in slope_ci(v["eps"], y)[:3]:  # estimate and both interval ends
                assert any(abs(q - n) < 5e-4 for n in numbers), f"{m} {name}: {q:.6f} not found in {PRIMARY_JSON.name}"
    print(f"slopes match {PRIMARY_JSON.name}")


def slope_panel(ax, v, measure, legend=True):
    jitter = 0.0009
    for key, colour, marker, name, dx in (("p", C_P, "o", P_NAME[measure], -jitter), ("g", C_G, "s", "G (global rescale)", jitter)):
        s, lo, hi, b = slope_ci(v["eps"], v[key])
        ax.scatter(v["eps"] + dx, v[key], s=16, marker=marker, color=colour, edgecolor="white", linewidth=0.6, zorder=3,
                   label=f"{name}: slope {r1(s):+} [{r1(lo):+}, {r1(hi):+}]")
        xs = np.array([0, 0.03])
        ax.plot(xs, b + s * xs, color=colour, linewidth=1.6, zorder=2)
    ax.set_xticks([0, 0.01, 0.02, 0.03])
    ax.set_xlabel("Training ε (ℓ∞)")
    ax.set_ylabel("Value / mean of ε = 0 models")
    ax.set_title(LABELS[measure], loc="left", color=INK)
    if legend:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1, handletextpad=0.3)


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {name}.pdf/.png")


def fig_count_five_runs(vals, out):
    fig, ax = plt.subplots(figsize=(3.3, 2.5))
    slope_panel(ax, vals["count"], "count")
    save(fig, out, "count_five_runs")


def fig_primary(vals, out):
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6))
    for ax, m in zip(axes, ("count", "topk")):
        slope_panel(ax, vals[m], m)
    axes[1].set_ylabel("")
    fig.tight_layout(w_pad=2)
    save(fig, out, "primary")


def fig_p5(out):
    with P5_COUNTS.open(encoding="utf-8") as stream:
        counts = list(csv.DictReader(stream))
    with P5_TOPK.open(encoding="utf-8") as stream:
        topk = list(csv.DictReader(stream))
    fits = lambda r: [float(f) for f in r["fits"].split("/")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 2.5))

    scale = [r for r in counts if r["kind"] == "scale"]
    lam0 = float(scale[0]["lambda"])
    c = np.array([float(r["c"]) for r in scale])
    for ci, r in zip(c, scale):
        a.scatter([ci] * 5, fits(r), s=8, color=C_P, alpha=0.35, linewidth=0, zorder=2)
    a.plot(c, [float(r["mean"]) for r in scale], "-o", color=C_P, markersize=5, linewidth=1.6, zorder=3,
           label=f"activations × c, penalty λ = {lam0:g}")
    by_lam = {float(r["lambda"]): float(r["mean"]) for r in counts if r["kind"] == "lambda"}
    by_lam[lam0] = float(scale[[float(r["c"]) for r in scale].index(1.0)]["mean"])
    a.plot(c, [by_lam[round(lam0 / ci, 6)] for ci in c], "s", markersize=6, markerfacecolor="white",
           markeredgecolor=C_G, markeredgewidth=1.4, linestyle="none", zorder=4, label="unscaled, penalty λ / c")
    a.set_xscale("log", base=2)
    a.set_xticks(c, [f"{x:g}" for x in c])
    a.minorticks_off()
    a.set_xlabel("Activation scale c")
    a.set_ylabel("Effective feature count")
    a.set_title("Count: tracks the scale as a fixed ℓ1 penalty predicts", loc="left", color=INK)
    a.legend(loc="upper left")

    ct = np.array([float(r["c"]) for r in topk])
    base = float(topk[[float(r["c"]) for r in topk].index(1.0)]["mean"])
    b.axhspan(-5, 5, color=GRID, alpha=0.7, linewidth=0, zorder=0, label="preregistered ±5%")
    b.axhline(0, color=MUTED, linewidth=0.8, zorder=1)
    for ci, r in zip(ct, topk):
        b.scatter([ci] * 5, [100 * (f / base - 1) for f in fits(r)], s=8, color=C_P, alpha=0.35, linewidth=0, zorder=2)
    b.plot(ct, [100 * float(r["relative_to_c1"]) for r in topk], "-o", color=C_P, markersize=5, linewidth=1.6, zorder=3,
           label="mean of five autoencoder seeds")
    b.set_xscale("log", base=2)
    b.set_xticks(ct, [f"{x:g}" for x in ct])
    b.minorticks_off()
    b.set_ylim(-7, 7)
    b.set_xlabel("Activation scale c")
    b.set_ylabel("% change from c = 1")
    b.set_title("TopK error (k = 16): within 5% at every c", loc="left", color=INK)
    b.legend(loc="upper right")
    fig.tight_layout(w_pad=2)
    save(fig, out, "p5")


def fig_calibration(out):
    with CALIBRATION.open(encoding="utf-8") as stream:
        cal = json.load(stream)
    curve = {float(k): v for k, v in cal["p5_curve"].items()}
    pr, rule = cal["prediction"], cal["rule"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 2.4), gridspec_kw={"width_ratios": [1.15, 1]})

    c = np.array(sorted(curve))
    a.plot(c, [curve[x] for x in c], "-o", color=C_P, markersize=5, linewidth=1.6, label="P5's curve (one ε = 0 model)")
    r = pr["ratio"]
    a.axvline(r, color=MUTED, linewidth=0.8, linestyle="--")
    a.plot([r], [pr["predicted_count"]], "D", color=C_G, markersize=6, markeredgecolor="white", zorder=4,
           label=f"at the norm ratio {r:.2f}: {pr['predicted_count']:.1f}")
    a.set_xscale("log", base=2)
    a.set_xticks(c, [f"{x:g}" for x in c])
    a.minorticks_off()
    a.set_xlabel("Activation scale c")
    a.set_ylabel("Effective feature count")
    a.set_title("Scale's prediction, read on P5's curve", loc="left", color=INK)
    a.legend(loc="lower right")

    names = ["predicted from\nscale alone", "observed\n(ε = 0.03 − ε = 0)"]
    vals = [rule["predicted_change"], rule["observed_change"]]
    b.barh(names, vals, color=[C_G, C_P], height=0.5)
    for y, v in enumerate(vals):
        b.text(v + 4, y, f"+{v:.1f}", va="center", color=INK, fontsize=7.5)
    b.set_xlim(0, max(vals) * 1.18)
    b.invert_yaxis()
    b.grid(axis="y", visible=False)
    b.set_xlabel("Change in the clean-input count")
    b.set_title(f"Scale accounts for {100 * rule['fraction']:.1f}% of the change", loc="left", color=INK)
    fig.tight_layout(w_pad=2)
    save(fig, out, "calibration")


def fig_set_a(out):
    """Each architecture's four models, normalized by its epsilon = 0 model, with the slopes the committed JSON reports."""
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 5.6))
    jitter = 0.09
    for row, (arch, path) in zip(axes, SET_A.items()):
        with path.open(encoding="utf-8") as stream:
            res = json.load(stream)
        eps = np.array(res["epsilons"], float)
        for ax, m in zip(row, ("count", "topk")):
            o = res["outcomes"][m]
            for key, colour, marker, dx in (("p", C_P, "o", -jitter), ("g", C_G, "s", jitter)):
                v = np.array(res["values"][o[key]], float)
                y = v / v[0]
                s, lo, hi, b = slope_ci(eps, y)
                ref = o["r_" + key]
                assert abs(s - ref["estimate"]) < 1e-9 and abs(lo - ref["low"]) < 1e-9, f"{arch} {m} {key}: slope differs"
                name = (P_NAME[m] if key == "p" else "G (global rescale)")
                ax.plot(eps + dx, y, marker, color=colour, markersize=5, markeredgecolor="white", markeredgewidth=0.6,
                        zorder=3, label=f"{name}: slope {s:+.3f} [{lo:+.3f}, {hi:+.3f}]")
                ax.plot([0, 5], [b, b + 5 * s], color=colour, linewidth=1.6, zorder=2)
            ax.axhline(1, color=MUTED, linewidth=0.6, zorder=1)
            ax.set_xticks(eps)
            ax.set_xlabel("Training ε (ℓ2)")
            ax.set_title(f"{arch}: {LABELS[m]} ({o['outcome']})", loc="left", color=INK)
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), handletextpad=0.3)
        row[0].set_ylabel("Value / ε = 0 model")
    fig.tight_layout(h_pad=1.5, w_pad=2)
    save(fig, out, "set_a")


def series_panel(ax, res, measure, xlabel, legend=True):
    """One series and measure: P and G normalized by the series' epsilon = 0 model, with the committed slopes."""
    eps = np.array(res["epsilons"], float)
    jitter = 0.018 * float(eps.max())
    o = res["outcomes"][measure]
    for key, colour, marker, dx in (("p", C_P, "o", -jitter), ("g", C_G, "s", jitter)):
        v = np.array(res["values"][o[key]], float)
        y = v / v[0]
        s, lo, hi, b = slope_ci(eps, y)
        ref = o["r_" + key]
        assert abs(s - ref["estimate"]) < 1e-9 and abs(lo - ref["low"]) < 1e-9, f"{measure} {key}: slope differs"
        name = "P" if key == "p" else "G"
        ax.plot(eps + dx, y, marker, color=colour, markersize=5, markeredgecolor="white", markeredgewidth=0.6,
                zorder=3, label=f"{name}: {s:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        ax.plot([0, eps.max()], [b, b + eps.max() * s], color=colour, linewidth=1.6, zorder=2)
    ax.axhline(1, color=MUTED, linewidth=0.6, zorder=1)
    ax.set_xticks(eps, [f"{e:g}" for e in eps])
    ax.set_xlabel(xlabel)
    if legend:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), handletextpad=0.3, fontsize=6.5)
    return o["outcome"]


def fig_comparisons(out):
    """Week 8 Z1: the three series of the December 5 comparisons, each against its own epsilon, P and G normalized by
    its own epsilon = 0 model. Slopes are per unit of each series' epsilon, so magnitudes are not comparable across
    columns; the registered rule reads only each interval's sign."""
    missing = [label for label, path, _ in SERIES.values() if not path.exists()]
    if missing:
        print(f"skipped comparisons: no committed result for {', '.join(missing)}")
        return
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.6), sharey="row")
    for col, (label, path, xlabel) in enumerate(SERIES.values()):
        with path.open(encoding="utf-8") as stream:
            res = json.load(stream)
        for row, m in enumerate(("count", "topk")):
            outcome = series_panel(axes[row][col], res, m, xlabel)
            axes[row][col].set_title(f"{label}\n{LABELS[m]} ({outcome})", loc="left", color=INK, fontsize=7.5)
    for row in axes:
        row[0].set_ylabel("Value / ε = 0 model")
    fig.tight_layout(h_pad=1.8, w_pad=1.2)
    save(fig, out, "comparisons")


def fig_sign_calls(out):
    """Week 8 Z1: week 7 Z3's eight calls. For each pair and measure, each series' 95% interval for P and G against
    zero; a call is matching or opposite only if both intervals exclude zero. Each interval is in its own series' units
    of epsilon, so the axes show sign, not comparable magnitude."""
    if not SIGN_CALLS.exists():
        print("skipped sign_calls: no committed sign_calls.json")
        return
    with SIGN_CALLS.open(encoding="utf-8") as stream:
        result = json.load(stream)
    names = {k: v[0] for k, v in SERIES.items()}
    panels = [("capacity", "count"), ("capacity", "topk"), ("perturbation model", "count"),
              ("perturbation model", "topk")]
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.4))
    for ax, (comparison, measure) in zip(axes.flat, panels):
        rows = [c for c in result["calls"] if c["comparison"] == comparison and c["measure"] == measure]
        assert len(rows) == 2, f"{comparison} {measure}: {len(rows)} calls"
        series_keys = [x["series"] for x in rows[0]["series"]]
        ticks = []
        for i, key in enumerate(series_keys):
            for c in rows:
                iv = next(x for x in c["series"] if x["series"] == key)["interval"]
                colour, marker, dy = (C_P, "o", 0.12) if c["condition"] == "P" else (C_G, "s", -0.12)
                y = len(series_keys) - 1 - i + dy
                ax.plot([iv["low"], iv["high"]], [y, y], color=colour, linewidth=2, solid_capstyle="round", zorder=2)
                ax.plot([iv["estimate"]], [y], marker, color=colour, markersize=5, markeredgecolor="white",
                        markeredgewidth=0.6, zorder=3, label=c["condition"] if i == 0 else None)
            ticks.append(names[key])
        ax.axvline(0, color=INK, linewidth=0.8, zorder=1)
        ax.set_yticks(range(len(series_keys)), list(reversed(ticks)))
        ax.set_ylim(-0.6, len(series_keys) - 0.4)
        ax.grid(axis="y", visible=False)
        calls = ", ".join(f"{c['condition']}: {c['call']}" for c in rows)
        ax.set_title(f"{comparison.capitalize()}, {LABELS[measure]}\n{calls}", loc="left", color=INK, fontsize=7.5)
        ax.set_xlabel("Slope per unit of the series' ε (sign only)", fontsize=7)
    handles, _ = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, ["P (count raw; TopK standardized)", "G (global rescale)"], loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 1.03), fontsize=7)
    fig.tight_layout(h_pad=1.6, w_pad=2, rect=(0, 0, 1, 0.97))
    save(fig, out, "sign_calls")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "paper-figures")
    a = ap.parse_args()
    vals = read_values()
    check_against_json(vals)
    fig_count_five_runs(vals, a.out)
    fig_primary(vals, a.out)
    fig_p5(a.out)
    fig_calibration(a.out)
    fig_set_a(a.out)
    fig_comparisons(a.out)
    fig_sign_calls(a.out)
    print("not yet: the other stages (week 4 C5)")


if __name__ == "__main__":
    main()