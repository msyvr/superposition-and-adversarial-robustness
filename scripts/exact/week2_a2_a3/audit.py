"""Audit existing artifacts; prepare an unfrozen draft without changing quotes."""

import hashlib
import json
import re
import subprocess

import numpy as np
from scipy.stats import spearmanr

from iuha.config import ROOT as REPO
from iuha.config import load

HERE = REPO / "results/week2_a2_a3"
SOURCES = HERE / "sources"
SOURCES.mkdir(parents=True, exist_ok=True)


def show(ref, path):
    return subprocess.check_output(["git", "show", f"{ref}:{path}"], cwd=REPO).decode(
        "utf-8"
    )


def snap(ref, path, name):
    text = show(ref, path)
    (SOURCES / name).write_text(text, encoding="utf-8", newline="\n")
    return text


def main():
    refs = load()["exact"]["week2_a2_a3"]["source_commits"]
    original = snap(refs["main"], "docs/prereg.md", "prereg_main.md")
    b_draft = snap(refs["B_prereg"], "docs/prereg.md", "prereg_track_b.md")
    p3 = json.loads(snap(refs["B"], "scripts/toy/week2_b3/p3.json", "p3.json"))
    p4 = json.loads(snap(refs["B"], "scripts/toy/week2_b2/p4.json", "p4.json"))
    json.loads(
        snap(refs["B"], "scripts/toy/week2_b4/tuning_s09.json", "tuning_s09.json")
    )
    checks = {
        "source_commits": refs,
        "scope": "Independent arithmetic on saved outputs, no training reruns",
    }
    checks["P3"] = {}
    for cond in ["raw", "rescale", "standardize"]:
        rho = float(
            spearmanr(
                [r["stored_count"] for r in p3["models"]],
                [r["count_" + cond] for r in p3["models"]],
            ).statistic
        )
        recorded = p3["correlations_recorded"]["by_condition"][cond]
        assert abs(rho - recorded) < 1e-12
        checks["P3"][cond] = rho
    checks["P3"]["outcome"] = (
        "fail" if checks["P3"]["raw"] < p3["p3"]["threshold"] else "pass"
    )
    gaps = []
    for row in p4["compared"]:
        gaps.append(float(row["team_mean_fpd"] / row["fpernice_fpd"] - 1))
    checks["P4"] = {
        "comparisons": len(gaps),
        "max_absolute_gap": max(map(abs, gaps)),
        "outcome": "pass"
        if max(map(abs, gaps)) <= p4["checks"]["p4_pass_gap"]
        else "fail",
        "limits": "Recomputed saved gaps; source reference weights and original training not rerun",
    }
    assert checks["P4"]["outcome"] == p4["p4"]
    records = {}
    for cond in ["raw", "rescale", "standardize"]:
        rows = []
        for run in range(3):
            r = json.loads(
                snap(
                    refs["C3"],
                    f"src/iuha/measure/{cond}_run_{run}.json",
                    f"{cond}_run_{run}.json",
                )
            )
            assert abs(float(np.mean(r["fit_counts"])) - r["count"]) < 1e-12
            rows.append(r["count"])
        records[cond] = {
            "counts": rows,
            "mean": float(np.mean(rows)),
            "normalized_sample_sd": float(np.std(rows, ddof=1) / np.mean(rows)),
        }
    checks["C3_baselines"] = records
    sigma = records["rescale"]["normalized_sample_sd"]
    checks["C4_partial"] = {
        "three_run_approx_halfwidth": 122 * sigma,
        "five_run_approx_halfwidth": 89 * sigma,
        "status": "Provisional arithmetic using registered rounded factors; not owner C4 or a final sizing decision",
        "missing": "Published Figure 8b digitization/slope, exact endpoint projection, owner decision",
    }

    # Replace only owner slots. All proposal quotations and other lines remain exact.
    slots = [
        line
        for line in original.splitlines()
        if "TO FILL" in line and line.startswith(("- **TO FILL", "|"))
    ]
    repl = {}
    for oldkey, newkey in [("P4:", "P4 (B, Mahesh):"), ("P3:", "P3 (B, Mahesh):")]:
        old = next(x for x in slots if oldkey in x)
        pat = r"(?ms)^- \*\*" + re.escape(newkey) + r".*?(?=^- \*\*|^## |\Z)"
        repl[old] = re.search(pat, b_draft).group().rstrip()
    for oldpart, newprefix in [
        ("the sparsity grid,", "The sparsity grid and the attack radius"),
        ("the superposition range:", "The superposition range"),
        ("the tuning and inclusion rule", "The weight-penalty arm"),
    ]:
        old = next(x for x in slots if oldpart in x)
        repl[old] = next(
            x for x in b_draft.splitlines() if x.startswith("- **" + newprefix)
        )
    for old in slots:
        if "P2, week-1 part" in old:
            repl[old] = (
                "- **P2 (C, Ashlesha):** ResNet-50 matches the stated stage widths (256, 512, 1024, 2048). Evidence: PR #7, branch `ashlesha/d1-architecture-from-stage-widths`, commit `6c7bb13`; this is width matching, not the week-3 reproduction."
            )
        elif "any prediction for the constructed" in old:
            repl[old] = (
                "- **Additional constructed-case predictions (A, Indranil):** none. The prescribed calculation is already complete (PR #9, `e7cf576`), and no observed result is relabelled as a prospective prediction. The corrected table above governs."
            )
        elif "σ under the global rescale" in old:
            repl[old] = (
                f"- **Baseline count dispersion (C data, independently recomputed by A):** "
                f"global-rescale sigma = {sigma:.12g}; raw sigma = "
                f"{records['raw']['normalized_sample_sd']:.12g}, using sample SD (ddof=1) divided by the mean across three model-level counts. "
                f"Evidence: `{refs['C3'][:7]}`, `src/iuha/measure/{{raw,rescale}}_run_{{0,1,2}}.json`; C4 owner review remains pending."
            )
        elif "the settings used: training" in old:
            repl[old] = (
                "- **Actual set-(b) baseline settings (C, Ashlesha):** batch 128; all ten classes; 200 epochs; training seeds 42,43,44. Count fits use test-image activations, lambda 0.1, expansion 4, batch 128, patience 50 and best-state deep copy, as recorded in C3 JSON. Authors had not replied as reported 26 October. C2/C3 use final-epoch `model.pt`, whereas the quoted recipe above specifies best-epoch selection: this discrepancy requires a mentor decision before freeze. Evidence: PRs #10–12 and their pinned README/notebook/JSON artifacts."
            )
        elif "the pentagon's perturbation" in old:
            repl[old] = (
                "- **Constructed bases (A, Indranil):** pentagon total energy 2; independent uniform angular perturbations in [-10,+10] degrees, seed 2026102601, presence 0.2. Corrected standard toy S=0.9, restart 1, checkpoint SHA256 `65293342321babcf6baff0c31bf4c7eaf4083f56b80667ac2fd9a17b3ec6599e`. Both conventions confirmed in Monica’s PR #9 review; complete tables/code at `e7cf576`."
            )
        elif old.startswith("| Autoencoder seeds"):
            repl[old] = (
                "| Autoencoder seeds s1 to s4 | 1001, 1002, 1003, 1004; recorded in C3 JSON (`e3c3e63`), approved by mentor | C |"
            )
        elif old.startswith("| Order of the 10,000"):
            repl[old] = (
                "| Order of the 10,000 CIFAR-10 test images used for every activation extraction on sets (b) and (c) (week 2, C2) | 42; C3 fingerprint a903dedb0eb5cfd3 (`e3c3e63`); mentor approved | C |"
            )
        elif old.startswith("| Pentagon perturbation"):
            repl[old] = (
                "| Pentagon perturbation, column removal, and other constructions | 2026102601; weakest base-stored norm removed, first index within 1e-12 on ties; toy sample seed 2026102602; rotation deterministic. PR #9, config.toml | A |"
            )
    proposed = original
    for old, new in repl.items():
        assert proposed.count(old) == 1
        proposed = proposed.replace(old, new, 1)
    # Undo all replacements and require exact recovery, including copied sections.
    restored = proposed
    for old, new in reversed(list(repl.items())):
        assert restored.count(new) == 1
        restored = restored.replace(new, old, 1)
    assert restored == original
    (HERE / "proposed_prereg.md").write_text(proposed, encoding="utf-8", newline="\n")
    checks["prereg"] = {
        "owner_slots_original": len(slots),
        "filled": len(repl),
        "remaining_owner_slots": len(slots) - len(repl),
        "non_owner_text_preserved_exactly": True,
        "ready_to_freeze": False,
        "remaining": [x for x in slots if x not in repl],
    }
    checks["source_sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in SOURCES.iterdir()
        if p.is_file()
    }
    (HERE / "audit.json").write_text(
        json.dumps(checks, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {k: checks[k] for k in ["P3", "P4", "C4_partial", "prereg"]},
            indent=2,
            ensure_ascii=True,
        )
    )


if __name__ == "__main__":
    main()
