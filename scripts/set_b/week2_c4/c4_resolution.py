"""Week 2 C4: resolution. sigma from the three epsilon = 0 models, the projected half-widths,
the published response from Bereska et al.'s Figure 8b, and the three-or-five decision.

Reads, without checking anything out:
  * C3's per-model counts at layer4.1 (global rescale and raw), from a git ref or a folder;
  * decision.py's least-squares slope function, from a git ref or a file.
Writes c4_resolution.md and c4_resolution.json next to this script (or to --out).

Run from the repository root. Before #12 (C3) and decision.py are on main, from their branches:
  uv run python scripts/set_b/week2_c4/c4_resolution.py \
      --c3-ref origin/ashlesha/week2-c3 \
      --decision-ref origin/mahesh/week2-b5:src/iuha/decision.py \
      --slope-func slope_interval
Once both are on main, from the checked-out files:
  uv run python scripts/set_b/week2_c4/c4_resolution.py \
      --c3-dir scripts/set_b/week2_c3 \
      --decision-file src/iuha/decision.py \
      --slope-func slope_interval
slope_interval returns an Interval; its `estimate` field is the slope.

Figure 8b's values (fig8b_1x_layer4_read_values.csv) were read once, by the method in FIG8B_METHOD below,
and are an input here; the report records that method.
"""

import argparse
import csv
import importlib.util
import json
import math
import statistics
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
C3_DIR = "scripts/set_b/week2_c3"
RUNS = (0, 1, 2)
EPS = [0.00, 0.01, 0.02, 0.03]
UPPER_80 = 2.12                      # upper 80% bound factor for sigma from three models (convention)
EPS_SXX = 0.0005                     # sum of squared deviations of {0, 0.01, 0.02, 0.03}
DESIGNS = [                          # (name, t(0.975, df), Sxx of the design, decides?)
    ("three runs per eps (12 models)", 2.228, 3 * EPS_SXX, True),
    ("five runs per eps (20 models)", 2.101, 5 * EPS_SXX, True),
    ("six-model endpoint fallback", 2.776, 6 * 0.015 ** 2, False),
]


def git_show(spec: str) -> str:
    return subprocess.run(["git", "show", spec], capture_output=True, text=True,
                          encoding="utf-8", check=True).stdout


def read_c3_count(cond: str, run: int, ref: str | None, folder: Path | None) -> float:
    """The per-model count ("count" field) from C3's {cond}_run_{run}.json."""
    name = f"{cond}_run_{run}.json"
    text = git_show(f"{ref}:{C3_DIR}/{name}") if ref else (folder / name).read_text(encoding="utf-8")
    return json.loads(text)["count"]


def load_slope(ref_spec: str | None, path: str | None, func_name: str | None):
    """decision.py's slope function, or None to use ordinary least squares here."""
    if not (ref_spec or path):
        return None, "ordinary least squares in this script (decision.py not given)"
    source = git_show(ref_spec) if ref_spec else Path(path).read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "decision_under_review.py"
        f.write_text(source, encoding="utf-8")
        spec = importlib.util.spec_from_file_location("decision_under_review", f)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    if func_name is None:
        names = [n for n in dir(mod) if callable(getattr(mod, n)) and not n.startswith("_")]
        raise SystemExit(f"Pass --slope-func; functions in decision.py: {', '.join(names)}")
    return getattr(mod, func_name), f"decision.py's {func_name} ({ref_spec or path})"


FIG8B_METHOD = (
    "Read from the vector graphics of Figure 8b, not from a raster image: the one-page figure PDF "
    "(title \"measup\", 958.8 x 340.9 pt, sha256 894d86aa3cf7c292cc03c41ab6e4fe870090021394622f391acde06bacbd27a9) "
    "was converted to SVG with pdftocairo 24.02 (Poppler), and each marker of the 1x panel's layer-4 clean and "
    "adversarial series was located by its path coordinates. Those coordinates were converted to values through "
    "the y axis's tick marks, on its logarithmic scale, and the x positions matched to epsilon = 0, 0.01, 0.02, "
    "0.03. Values to four decimals; the average is (clean + adversarial) / 2."
)


POINT_NAMES = ("slope", "estimate", "point", "value", "center", "mid", "est")


def slope_value(result) -> float:
    """The point estimate from a number, or from an Interval-like object or dict that names it."""
    if isinstance(result, (int, float)):
        return float(result)
    for name in POINT_NAMES:
        if isinstance(result, dict) and name in result:
            return float(result[name])
        if hasattr(result, name) and not callable(getattr(result, name)):
            return float(getattr(result, name))
    raise TypeError(f"can't tell which field of {result!r} is the slope; "
                    f"pass --slope-field with its name")


def ols_slope(x, y) -> float:
    mx, my = sum(x) / len(x), sum(y) / len(y)
    return sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True)) / sum((a - mx) ** 2 for a in x)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--c3-ref", help="git ref holding C3's results, e.g. origin/ashlesha/week2-c3")
    ap.add_argument("--c3-dir", type=Path, help="or: a folder with C3's {cond}_run_{N}.json files")
    ap.add_argument("--decision-ref", help="ref:path of decision.py, e.g. origin/mahesh/week2-b5:src/iuha/decision.py")
    ap.add_argument("--decision-file", help="or: a local path to decision.py")
    ap.add_argument("--slope-func", help="name of decision.py's least-squares slope function: slope_interval")
    ap.add_argument("--slope-field", help="the field of the returned interval that holds the slope")
    ap.add_argument("--fig8b", type=Path, default=HERE / "fig8b_1x_layer4_read_values.csv")
    ap.add_argument("--out", type=Path, default=HERE)
    a = ap.parse_args()
    if not (a.c3_ref or a.c3_dir):
        ap.error("give --c3-ref or --c3-dir")

    # Published response from the read values
    with open(a.fig8b, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    eps = [float(r["epsilon"]) for r in rows]
    clean = [float(r["clean"]) for r in rows]
    adv = [float(r["adversarial"]) for r in rows]
    mean = [(c + d) / 2 for c, d in zip(clean, adv, strict=True)]
    func, slope_source = load_slope(a.decision_ref, a.decision_file, a.slope_func)
    if func:
        result = func(eps, mean)
        print("decision.py returned:", result)
        slope = float(getattr(result, a.slope_field)) if a.slope_field else slope_value(result)
    else:
        slope = ols_slope(eps, mean)
    ols = ols_slope(eps, mean)
    if abs(slope - ols) > 1e-6 * max(abs(ols), 1.0):
        print(f"WARNING: decision.py's slope {slope} differs from ordinary least squares {ols}")
    threshold = slope / 4

    # sigma from C3's per-model counts
    counts = {c: [read_c3_count(c, r, a.c3_ref, a.c3_dir) for r in RUNS] for c in ("rescale", "raw")}
    sigma = {c: statistics.stdev(v) / statistics.mean(v) for c, v in counts.items()}   # n - 1 denominator
    s = sigma["rescale"]                                                                # decides
    half = [(name, t * UPPER_80 * s / math.sqrt(sxx), t * UPPER_80 / math.sqrt(sxx), decides)
            for name, t, sxx, decides in DESIGNS]
    hw3, hw5 = half[0][1], half[1][1]
    if hw3 <= threshold:
        decision = "three runs per epsilon (five through X2)"
    elif hw5 <= threshold:
        decision = "five runs per epsilon from the start"
    else:
        decision = "neither: the five-run projection also exceeds the threshold, so the mentor decides"

    lines = [
        "# C4: resolution",
        "",
        f"**Decision: {decision}.**",
        "",
        "## Published response (Bereska et al., Figure 8b, 1x panel, layer 4)",
        "",
        "| epsilon | clean | adversarial | average |",
        "| --- | --- | --- | --- |",
        *[f"| {e:.2f} | {c:.4f} | {d:.4f} | {m:.4f} |" for e, c, d, m in zip(eps, clean, adv, mean, strict=True)],
        "",
        f"How the values were read: {FIG8B_METHOD}",
        "",
        (f"Least-squares slope of the average: {slope:.2f} per unit epsilon ({slope_source}; "
         f"ordinary least squares gives {ols:.2f}). Threshold = slope / 4 = {threshold:.2f}."),
        "",
        "## sigma from the three epsilon = 0 models (layer4.1)",
        "",
        "| Condition | Run 0 | Run 1 | Run 2 | sigma (n - 1 sd / mean) | Role |",
        "| --- | --- | --- | --- | --- | --- |",
        *[f"| {'global rescale' if c == 'rescale' else 'raw'} | "
          + " | ".join(f"{v:.2f}" for v in counts[c])
          + f" | {sigma[c]:.4f} | {'decides' if c == 'rescale' else 'recorded'} |"
          for c in ("rescale", "raw")],
        "",
        f"Upper 80 percent bound: 2.12 x sigma = {UPPER_80 * s:.4f}.",
        "",
        "## Projected half-widths (global-rescale sigma, upper bound)",
        "",
        "| Design | Half-width | k x sigma | Against the threshold |",
        "| --- | --- | --- | --- |",
        *[f"| {name} | {hw:.2f} | {k:.1f} x sigma | "
          + (("within" if hw <= threshold else "exceeds") if decides else "recorded only") + " |"
          for name, hw, k, decides in half],
        "",
        f"Three runs suffice if sigma <= {threshold / half[0][2]:.4f}; five runs if sigma <= {threshold / half[1][2]:.4f}.",
    ]
    report = "\n".join(lines) + "\n"
    print(report)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "c4_resolution.md").write_text(report, encoding="utf-8")
    (a.out / "c4_resolution.json").write_text(json.dumps({
        "counts": counts, "sigma": sigma, "sigma_upper_80": UPPER_80 * s,
        "half_widths": {name: hw for name, hw, _, _ in half},
        "figure_8b": {"read_method": FIG8B_METHOD, "epsilon": eps, "clean": clean, "adversarial": adv, "average": mean},
        "slope": slope, "slope_source": slope_source, "slope_ols": ols, "threshold": threshold,
        "decision": decision,
    }, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {a.out / 'c4_resolution.md'} and {a.out / 'c4_resolution.json'}")


if __name__ == "__main__":
    main()
