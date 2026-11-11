"""Week 5 B2: set (a)'s TopK fits' late decline by ε, before set (a)'s TopK outcome is read (added November 8).

Written by team iuha (Track B). Week 4 B2 (#52) found set (b)'s TopK fits still falling at epoch 50, and falling by
different amounts at different ε: at k = 16 the spread of the decline across ε was 17.0 (standardize) and 5.9
(rescale) times the spread between autoencoder seeds. Week 5's plan asks for the same comparison on set (a)'s
deepest-stage fits, and, if set (a)'s decline differs by ε as much as set (b)'s did, a post before set (a)'s outcome
and a 150-epoch refit of its lowest and highest ε.

The quantity is #52's: each fit's relative decline of the recorded training loss from epoch 41 to epoch 50,

    (loss at epoch 41 - loss at epoch 50) / loss at epoch 41,

beside the spread between the seeds (per model, |decline at seed 1001 - decline at seed 1002|). Set (a) has one model
per ε (ℓ2 ε = 0, 1, 3, 5), so each ε's mean is over its two seeds.

Everything is read from committed files at pinned commits, with nothing downloaded or refitted:
  * set (a)'s k = 16 per-epoch losses and per-seed values (week 3 C6, PR #54's merge);
  * set (b)'s late-decline result (week 4 B2, PR #52's merge), for its ratios and gaps at k = 16.

From the repository root (no GPU, no token):
  uv run python scripts/set_a/week5_b2/b2_set_a_late_decline.py

Writes b2_set_a_late_decline.json, .md and .png beside this script. Exits 1 if any input fails its checks.
"""

import argparse
import csv
import hashlib
import io
import itertools
import json
import math
import statistics
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SET_A_REF = "6f114882c939cd8967d2959703a283539da6fb3c"  # PR #54's merge (week 3 C6)
SET_B_REF = "6c2038325818157c4b0347634859262186770275"  # PR #52's merge (week 4 B2)
SET_A_EPOCHS = "scripts/set_a/week3_c6/set_a_c6_resnet50_topk_k16_epochs.json"
SET_A_PER_SEED = "scripts/set_a/week3_c6/set_a_c6_resnet50_per_seed.csv"
SET_B_RESULT = "scripts/set_b/week4_b2/b2_topk_late_decline.json"
EPSILONS = (0, 1, 3, 5)
CONDITIONS = ("standardize", "rescale")
SEEDS = ("1001", "1002")
K = 16
EPOCHS = 50
FIRST, LAST = 41, 50


def committed(ref: str, path: str) -> bytes:
    """A file's bytes at a commit."""
    try:
        return subprocess.check_output(["git", "show", f"{ref}:{path}"], stderr=subprocess.PIPE, cwd=HERE)
    except subprocess.CalledProcessError as error:
        raise SystemExit(f"cannot read {path} at {ref[:10]}: {error.stderr.decode().strip()}") from error


def late_decline(losses: list[float]) -> float:
    return (losses[FIRST - 1] - losses[LAST - 1]) / losses[FIRST - 1]


def falls_every_epoch(losses: list[float]) -> bool:
    """Whether the loss falls at every step from epoch 41 to epoch 50."""
    window = losses[FIRST - 1:LAST]
    return all(later < earlier for earlier, later in itertools.pairwise(window))


def is_loss_list(losses) -> bool:
    """Fifty finite, positive numbers."""
    return (isinstance(losses, list) and len(losses) == EPOCHS
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0
                    for x in losses))


def per_seed_problems(per_seed: list[dict]) -> tuple[dict, list[str]]:
    """The per-seed file's k = 16 TopK rule epochs by (ε, condition, seed), and anything wrong with those rows."""
    rows = [r for r in per_seed if r.get("measure") == "topk" and r.get("k") == str(K)]
    keys = [(r["l2_epsilon"], r["condition"], r["seed"]) for r in rows]
    expected = {(str(e), c, s) for e in EPSILONS for c in CONDITIONS for s in SEEDS}
    duplicated = len(keys) != len(set(keys))
    problems = ([f"per-seed file: {len(keys)} k = {K} TopK rows, {len(set(keys))} distinct, {len(expected)} expected"]
                if duplicated or set(keys) != expected else [])
    problems += [f"per-seed file eps_{e}/{c}/{s}: epochs_run {r['epochs_run']!r}"
                 for (e, c, s), r in zip(keys, rows, strict=True) if r["epochs_run"] != str(EPOCHS)]
    return {key: r["rule_epoch"] for key, r in zip(keys, rows, strict=True)}, problems


def one_fit_problems(fit, listed_rule_epoch) -> list[str]:
    """What is wrong with one fit's record, against the per-seed file's rule epoch for it."""
    if not isinstance(fit, dict):
        return ["not a fit record"]
    rule = fit.get("rule_epoch")
    rule_ok = rule is None or (isinstance(rule, int) and not isinstance(rule, bool))
    listed_as = "" if rule is None else str(rule)
    checks = [
        (fit.get("epochs_run") != EPOCHS, f"epochs_run {fit.get('epochs_run')!r}"),
        (not is_loss_list(fit.get("epoch_losses")), f"epoch_losses are not {EPOCHS} finite positive numbers"),
        (not rule_ok, f"rule_epoch {rule!r}"),
        (rule_ok and listed_rule_epoch != listed_as, f"rule epoch {rule}, the per-seed file's {listed_rule_epoch}"),
    ]
    return [message for failed, message in checks if failed]


def fit_problems(models: dict, per_seed: list[dict]) -> list[str]:
    """Every malformed or missing fit, and every disagreement with the per-seed file."""
    rule_epochs, problems = per_seed_problems(per_seed)
    for eps in EPSILONS:
        for condition in CONDITIONS:
            fits = (models.get(f"eps_{eps}") or {}).get(condition) or {}
            if sorted(fits) != list(SEEDS):
                problems = [*problems, f"eps_{eps}/{condition}: seeds {sorted(fits)}"]
                continue
            problems = [*problems, *(f"eps_{eps}/{condition}/{s}: {p}" for s in SEEDS
                                     for p in one_fit_problems(fits[s], rule_epochs.get((str(eps), condition, s))))]
    return problems


def summarize(models: dict, condition: str) -> dict:
    """By ε: the late decline at each seed and their mean; the seed spread; how far apart the ε means are."""
    curves = {eps: [models[f"eps_{eps}"][condition][s]["epoch_losses"] for s in SEEDS] for eps in EPSILONS}
    declines = {eps: [late_decline(c) for c in cs] for eps, cs in curves.items()}
    by_eps = {str(eps): {"seeds": dict(zip(SEEDS, d, strict=True)), "mean": statistics.mean(d)}
              for eps, d in declines.items()}
    spreads = [abs(d[0] - d[1]) for d in declines.values()]
    means = [b["mean"] for b in by_eps.values()]
    between, seed_spread = max(means) - min(means), statistics.mean(spreads)
    return {"condition": condition, "k": K, "by_epsilon": by_eps, "seed_spread_mean": seed_spread,
            "seed_spread_max": max(spreads), "between_epsilon_range": between,
            "lowest_minus_highest_epsilon": by_eps[str(EPSILONS[0])]["mean"] - by_eps[str(EPSILONS[-1])]["mean"],
            "range_over_seed_spread": between / seed_spread if seed_spread > 0 else None,
            "fits_falling_every_epoch": sum(falls_every_epoch(c) for cs in curves.values() for c in cs),
            "fits": len(EPSILONS) * len(SEEDS)}


def set_b_summary(set_b: dict, condition: str) -> dict | None:
    """Set (b)'s k = 16 summary for one condition, from #52's result, if there is exactly one."""
    found = [s for s in set_b.get("summaries", []) if s.get("condition") == condition and s.get("k") == K]
    return found[0] if len(found) == 1 else None


def set_b_problems(set_b: dict) -> list[str]:
    """Whether #52's result is clean, used the same epoch window, and holds one k = 16 summary per condition."""
    checks = [
        (bool(set_b.get("problems")), "set (b)'s result records problems"),
        (set_b.get("epochs") != [FIRST, LAST], f"set (b)'s window is {set_b.get('epochs')}, not {[FIRST, LAST]}"),
        *((set_b_summary(set_b, c) is None, f"set (b)'s result has no single k = {K} {c} summary")
          for c in CONDITIONS),
    ]
    return [message for failed, message in checks if failed]


def compare(summary: dict, set_b: dict) -> dict:
    """Set (a)'s ratio and gap beside set (b)'s; a ratio that could not be computed counts as large."""
    ratio, set_b_ratio = summary["range_over_seed_spread"], set_b["range_over_seed_spread"]
    return {"condition": summary["condition"], "set_a_ratio": ratio, "set_b_ratio": set_b_ratio,
            "set_a_lowest_minus_highest": summary["lowest_minus_highest_epsilon"],
            "set_b_lowest_minus_highest": set_b["eps0_minus_eps003"],
            "as_large_as_set_b": ratio is None or ratio >= set_b_ratio}


def refit_needed(comparisons: list[dict]) -> bool:
    return any(c["as_large_as_set_b"] for c in comparisons)


def run(set_a_ref: str, set_b_ref: str) -> dict:
    blobs = {SET_A_EPOCHS: committed(set_a_ref, SET_A_EPOCHS), SET_A_PER_SEED: committed(set_a_ref, SET_A_PER_SEED),
             SET_B_RESULT: committed(set_b_ref, SET_B_RESULT)}
    epochs = json.loads(blobs[SET_A_EPOCHS])
    per_seed = list(csv.DictReader(io.StringIO(blobs[SET_A_PER_SEED].decode("utf-8"))))
    set_b = json.loads(blobs[SET_B_RESULT])
    problems = fit_problems(epochs.get("models") or {}, per_seed) + set_b_problems(set_b)
    summaries = [] if problems else [summarize(epochs["models"], c) for c in CONDITIONS]
    comparisons = [compare(s, set_b_summary(set_b, s["condition"])) for s in summaries]
    files = [{"path": p, "ref": set_b_ref if p == SET_B_RESULT else set_a_ref,
              "sha256": hashlib.sha256(b).hexdigest()} for p, b in blobs.items()]
    return {"task": "B2 (late decline, set (a))", "week": 5, "arch": epochs.get("arch"), "stage": epochs.get("stage"),
            "k": K, "epochs": [FIRST, LAST], "files": files, "problems": problems, "summaries": summaries,
            "comparisons": comparisons, "refit_needed": None if problems else refit_needed(comparisons)}


def verdict(result: dict) -> str:
    if result["refit_needed"] is None:
        return "Not computed: an input failed its checks."
    if result["refit_needed"]:
        return ("At or above set (b)'s ratio in at least one condition: post before set (a)'s TopK outcome, and refit "
                "ℓ2 ε = 0 and 5 for 150 epochs.")
    return ("Below set (b)'s ratio in both conditions: set (a)'s decline does not differ by ε as much as set (b)'s did, "
            "so no 150-epoch refit follows.")


def markdown(result: dict) -> str:
    intro = (f"Relative decline of each k = {K} fit's training loss from epoch {FIRST} to epoch {LAST}, at "
             f"{result['stage']} of the four ResNet-50s; each ε's mean over its two seeds ({', '.join(SEEDS)} in "
             "brackets). Seed spread: per model, |decline at seed 1001 − decline at seed 1002|, mean (max) over the "
             "four models.")
    eps_cells = " | ".join(f"ℓ2 ε = {e}" for e in EPSILONS)
    lines = [f"# Week 5 B2: set (a)'s TopK fits' late decline by ε (epochs {FIRST} to {LAST})", "", intro, "",
             f"| Condition | {eps_cells} | Seed spread | ε range / seed spread | Set (b)'s, k = {K} |",
             "| --- " * (len(EPSILONS) + 4) + "|"]
    for s, c in zip(result["summaries"], result["comparisons"], strict=True):
        cells = [f"{b['mean']:.4f} [{', '.join(format(b['seeds'][x], '.4f') for x in SEEDS)}]"
                 for b in s["by_epsilon"].values()]
        lines.append(f"| {s['condition']} | {' | '.join(cells)} | {s['seed_spread_mean']:.4f} "
                     f"({s['seed_spread_max']:.4f}) | {c['set_a_ratio']:.1f} | {c['set_b_ratio']:.1f} |")
    lines += ["", (f"Lowest minus highest ε (mean decline), and the fits whose loss falls at every epoch from "
                   f"{FIRST} to {LAST}:"), "",
              "| Condition | Set (a), ℓ2 ε = 0 − 5 | Set (b), ε = 0 − 0.03 | Set (a) fits falling every epoch |",
              "| --- | --- | --- | --- |"]
    lines += [f"| {s['condition']} | {c['set_a_lowest_minus_highest']:+.4f} | {c['set_b_lowest_minus_highest']:+.4f} "
              f"| {s['fits_falling_every_epoch']} of {s['fits']} |"
              for s, c in zip(result["summaries"], result["comparisons"], strict=True)]
    checks = ("Every input checked out: 50 epochs run and 50 finite losses per fit, both seeds, rule epochs and "
              "epochs run as in the per-seed file, and set (b)'s result clean over the same window."
              if not result["problems"] else f"Problems: {'; '.join(result['problems'])}.")
    sources = ", ".join(f"`{f['path']}` at `{f['ref'][:7]}`" for f in result["files"])
    return "\n".join(lines + ["", verdict(result), "", checks, "", f"Read: {sources}.", ""])


def plot(path: Path, models: dict) -> None:
    """Each k = 16 fit's loss relative to its epoch-50 value, from epoch 21, by ε."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {0: "#1f6feb", 1: "#2da44e", 3: "#d4762c", 5: "#cf222e"}
    epochs = list(range(21, EPOCHS + 1))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, condition in zip(axes, CONDITIONS, strict=True):
        for eps in EPSILONS:
            for seed in SEEDS:
                loss = models[f"eps_{eps}"][condition][seed]["epoch_losses"]
                ax.plot(epochs, [loss[e - 1] / loss[-1] for e in epochs], color=colors[eps], lw=1, alpha=0.8)
        ax.axvspan(FIRST, LAST, color="0.9", zorder=0)
        ax.set_title(f"set (a), {condition}, k = {K}")
        ax.set_xlabel("epoch")
    axes[0].set_ylabel("training loss / loss at epoch 50")
    for eps, color in colors.items():
        axes[1].plot([], [], color=color, label=f"ℓ2 ε = {eps}")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--set-a-ref", default=SET_A_REF)
    parser.add_argument("--set-b-ref", default=SET_B_REF)
    parser.add_argument("--out-dir", type=Path, default=HERE)
    args = parser.parse_args()
    result = run(args.set_a_ref, args.set_b_ref)
    (args.out_dir / "b2_set_a_late_decline.json").write_text(json.dumps(result, indent=1, allow_nan=False) + "\n",
                                                             encoding="utf-8")
    report = markdown(result)
    (args.out_dir / "b2_set_a_late_decline.md").write_text(report, encoding="utf-8")
    if not result["problems"]:
        plot(args.out_dir / "b2_set_a_late_decline.png", json.loads(committed(args.set_a_ref, SET_A_EPOCHS))["models"])
    print(report)
    return 1 if result["problems"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
