"""Audit artifacts and copy the mentor's final proposal into an unfrozen draft."""

import csv
import hashlib
import io
import json
import re
import subprocess
import tomllib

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

    c4 = json.loads(
        snap(
            refs["C4"],
            "scripts/set_b/week2_c4/c4_resolution.json",
            "c4_resolution.json",
        )
    )

    c0 = tomllib.loads(snap(refs["C0"], "config.toml", "c0_config.toml"))

    assert c0["seeds"]["autoencoder"] == [1001, 1002, 1003, 1004]

    assert c0["seeds"]["image_order"] == 42
    assert c0["seeds"]["imagenet_subset"] == 2001
    assert c0["real_network"]["imagenet_subset"] == 10000

    epsilon = np.asarray(c4["figure_8b"]["epsilon"], float)

    clean = np.asarray(c4["figure_8b"]["clean"], float)

    adversarial = np.asarray(c4["figure_8b"]["adversarial"], float)

    average = (clean + adversarial) / 2

    slope = float(
        np.dot(epsilon - epsilon.mean(), average - average.mean())
        / np.sum((epsilon - epsilon.mean()) ** 2)
    )

    assert np.allclose(average, c4["figure_8b"]["average"], rtol=0, atol=1e-12)

    assert abs(slope - c4["slope"]) < 1e-10

    for condition in ["raw", "rescale"]:
        assert np.allclose(
            records[condition]["counts"], c4["counts"][condition], rtol=0, atol=1e-12
        )

        assert (
            abs(records[condition]["normalized_sample_sd"] - c4["sigma"][condition])
            < 1e-12
        )

        for run in range(3):
            updated = json.loads(
                snap(
                    refs["C3_review"],
                    f"scripts/set_b/week2_c3/{condition}_run_{run}.json",
                    f"updated_{condition}_run_{run}.json",
                )
            )

            assert updated["count"] == records[condition]["counts"][run]

    cfg = load()["exact"]["week2_a2_a3"]["c4_verification"]

    sxx = float(np.sum((epsilon - epsilon.mean()) ** 2))

    design_sxx = [n * sxx for n in cfg["models_per_epsilon"]]

    design_sxx.append(cfg["endpoint_models"] * ((epsilon[-1] - epsilon[0]) / 2) ** 2)

    halfwidths = [
        float(t * cfg["upper_sigma_factor"] * sigma / np.sqrt(x))
        for t, x in zip(cfg["t_critical"], design_sxx, strict=True)
    ]

    assert np.allclose(halfwidths, list(c4["half_widths"].values()), rtol=0, atol=1e-10)

    assert abs(slope / 4 - c4["threshold"]) < 1e-10

    assert halfwidths[0] < slope / 4

    checks["C4"] = {
        "published_slope": slope,
        "quarter_response_threshold": slope / 4,
        "global_rescale_sigma": sigma,
        "half_widths_three_five_endpoint": halfwidths,
        "decision": c4["decision"],
        "scope": "Independent arithmetic on owner-supplied figure readings and unchanged saved C3 counts; not an independent digitization or future precision guarantee.",
    }

    c5 = json.loads(
        snap(
            refs["C5"],
            "scripts/set_a/week3_c5/imagenet_val_subset.json",
            "imagenet_val_subset.json",
        )
    )
    csv_path = "scripts/set_a/week3_c5/imagenet_val_subset.csv"
    csv_bytes = subprocess.check_output(
        ["git", "show", f"{refs['C5']}:{csv_path}"], cwd=REPO
    )
    assert hashlib.sha256(csv_bytes).hexdigest() == c5["subset_csv_sha256"]
    subset = list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8"))))
    assert len(subset) == c0["real_network"]["imagenet_subset"] == c5["size"] == 10000
    ids = [r["image_id"] for r in subset]
    assert len(set(ids)) == len(ids) and ids == sorted(ids)
    synsets = sorted({r["synset"] for r in subset})
    assert len(synsets) == 1000
    for label, synset in enumerate(synsets):
        rows = [r for r in subset if r["synset"] == synset]
        assert len(rows) == 10 and {int(r["label"]) for r in rows} == {label}
    assert c5["seed"] == c0["seeds"]["imagenet_subset"] == 2001
    checks["C5"] = {
        "subset_commit": refs["C5"],
        "rows": len(subset),
        "unique_images": len(set(ids)),
        "classes": len(synsets),
        "images_per_class": 10,
        "seed": c5["seed"],
        "dataset_revision": c5["revision"],
        "csv_sha256": c5["subset_csv_sha256"],
        "scope": "Verified committed CSV hash, uniqueness, ordering, labels and class balance; no full ImageNet listing or image data downloaded; sampling from the full listing not independently rerun.",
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

        repl[old] = re.search(pat, b_draft).group().rstrip() + "\n"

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
                f"Evidence: `{refs['C3_review'][:7]}`, `scripts/set_b/week2_c3/{{raw,rescale}}_run_{{0,1,2}}.json`; C4 owner calculation is supplied and independently checked below."
            )

        elif "the values read from Bereska" in old:
            table = [
                "- **Published response (C, Ashlesha):** Figure 8b, 1x, layer 4; owner readings from PR #16, `"
                + refs["C4"][:7]
                + "`, `scripts/set_b/week2_c4/fig8b_1x_layer4_read_values.csv`. These are figure readings, not new experiments.",
                "",
                "  | epsilon | clean | adversarial | mean |",
                "  |---:|---:|---:|---:|",
            ]

            for e, c, a, v in zip(epsilon, clean, adversarial, average, strict=True):
                table.append(f"  | {e:.2f} | {c:.4f} | {a:.4f} | {v:.5f} |")

            table += [
                "",
                f"  Least-squares slope = {slope:.8g} per unit epsilon; quarter-response threshold = {slope / 4:.8g}. Independently recomputed from the supplied readings.",
            ]

            repl[old] = "\n".join(table)

        elif "the projected half-widths" in old:
            repl[old] = (
                f"- **Resolution projections (C, Ashlesha):** using the registered upper-sigma factor 2.12, half-widths are {halfwidths[0]:.10g} (three runs per epsilon), {halfwidths[1]:.10g} (five), and {halfwidths[2]:.10g} (six-model endpoint fallback). Evidence: PR #16, `{refs['C4'][:7]}`, `scripts/set_b/week2_c4/c4_resolution.json`; independent arithmetic in the A2/A3 audit. These are projections from three baseline models, not guaranteed realized precision."
            )

        elif "the decision: primary registered" in old:
            repl[old] = (
                f"- **Sizing decision (C, Ashlesha):** three runs per epsilon, five through X2. Three-run projected half-width {halfwidths[0]:.6g} is below the threshold {slope / 4:.6g}; owner decision supplied in PR #16 and confirmed 28 October."
            )

        elif old.startswith("| Set (c) runs"):
            set_c = load()["exact"]["week2_a2_a3"]["set_c"]
            assert set_c["seeds"] == [42, 43, 44]
            repl[old] = (
                "| Set (c) runs | 42, 43, 44 for each of robust_CIFAR and non_robust_CIFAR, using set-(b)'s 42 plus run-index rule; confirmed by Monica's Slack reply supplied 30 October; configuration `[exact.week2_a2_a3.set_c]` | B |"
            )
        elif "the merge commits of" in old:
            repl[old] = (
                f"- **Module status (owners B/C):** `count.py` merged in PR #12, commit `{refs['C3_review']}` (`src/iuha/measures/count.py`). `decision.py` and `topk.py`: not merged; the specification above governs. Status checked 30 October against pinned main. Monica's approved PR #13 fallback governs unmerged modules; add their actual merge references in dated sections after freeze if still unmerged at that time."
            )

        elif "set (a)'s preprocessing" in old:
            repl[old] = (
                f"- **Set-(a) preprocessing and subset (C, Ashlesha):** the preprocessing of Salman et al.’s released evaluation code; its settings/version are recorded with C5’s image-ID commit before set-(a) measurement. The subset is 10,000 ImageNet validation images drawn with seed 2001 (`config.toml` `[seeds].imagenet_subset` at `{refs['C0'][:7]}`); `[real_network].imagenet_subset = 10000` is the size, not the seed. The image-ID list is supplied in PR #18 at `{refs['C5'][:7]}`, `scripts/set_a/week3_c5/imagenet_val_subset.csv`, SHA256 `{c5['subset_csv_sha256']}`; 10,000 unique sorted IDs, ten in each of 1,000 classes, checked here. Dataset revision `{c5['revision']}`. The exact preprocessing settings/version remain governed by Monica’s Salman-code fallback, rather than being inferred from a subset-generation script."
            )
        elif "the settings used: training" in old:
            repl[old] = (
                "- **Actual set-(b) baseline settings (C, Ashlesha):** batch 128; all ten classes; 200 epochs; training seeds 42,43,44. Count fits use test-image activations, lambda 0.1, expansion 4, batch 128, patience 50 and best-state deep copy, as recorded in C3 JSON. Authors had not replied as last reported 26 October. C2/C3 use epoch-200 `model.pt`, matching the corrected recipe above; no checkpoint recomputation is required (Monica’s PR #13 review and main `13b7860`). Evidence: PRs #10–12 and their pinned README/notebook/JSON artifacts."
            )

        elif "the pentagon's perturbation" in old:
            repl[old] = (
                "- **Constructed bases (A, Indranil):** pentagon total energy 2; independent uniform angular perturbations in [-10,+10] degrees, seed 2026102601, presence 0.2. Corrected standard toy S=0.9, restart 1, checkpoint SHA256 `65293342321babcf6baff0c31bf4c7eaf4083f56b80667ac2fd9a17b3ec6599e`. Both conventions confirmed in Monica’s PR #9 review; complete tables/code at `e7cf576`."
            )

        elif old.startswith("| Autoencoder seeds"):
            repl[old] = (
                f"| Autoencoder seeds s1 to s4 | 1001, 1002, 1003, 1004; `config.toml` `[seeds].autoencoder` at C0 commit `{refs['C0'][:7]}` (PR #15 merge) | C |"
            )

        elif old.startswith("| Order of the 10,000"):
            repl[old] = (
                f"| Order of the 10,000 CIFAR-10 test images used for every activation extraction on sets (b) and (c) (week 2, C2) | 42; `config.toml` `[seeds].image_order` at C0 commit `{refs['C0'][:7]}` (PR #15 merge); C3 fingerprint a903dedb0eb5cfd3 | C |"
            )

        elif old.startswith("| ImageNet subset"):
            repl[old] = (
                f"| ImageNet subset | 2001; `config.toml` `[seeds].imagenet_subset` at C0 commit `{refs['C0'][:7]}` (PR #15 merge). Subset size is separately `[real_network].imagenet_subset = 10000`; the image-ID CSV is committed in PR #18 at `{refs['C5'][:7]}`. | C |"
            )
        elif old.startswith("| Pentagon perturbation"):
            repl[old] = (
                "| Pentagon perturbation, column removal, and other constructions | 2026102601; weakest base-stored norm removed, first index within 1e-12 on ties; toy sample seed 2026102602; rotation deterministic. PR #9, config.toml | A |"
            )

    deadline_old = next(
        line for line in original.splitlines() if line.startswith("Outline drafted")
    )
    deadline_new = (
        deadline_old.replace(
            "The team fills every **TO FILL** slot by Tuesday, October 27, and",
            "The team fills every **TO FILL** slot before the freeze, and",
        )
        .replace("Wednesday, October 28", "Friday, October 30")
        .replace(
            "moved from Sunday, October 25, when week 2 ran short",
            "moved from Wednesday, October 28 by Monica’s October 28 Slack update; meeting postponed to Sunday, November 1",
        )
    )
    assert deadline_new != deadline_old
    proposed = original.replace(deadline_old, deadline_new, 1)

    for old, new in repl.items():
        assert proposed.count(old) == 1

        proposed = proposed.replace(old, new, 1)

    # The proposal changes first: apply only the seven source-backed updates
    # explicitly identified by the mentor on October 30. Keep inverse patches.
    proposal_path = REPO / "scripts/exact/week2_a2_a3/final_proposal_updates.json"
    proposal = json.loads(proposal_path.read_text(encoding="utf-8"))
    scientific_patches = []
    for update in proposal["updates"]:
        if "start" in update:
            start = proposed.index(update["start"]) + len(update["start"])
            end = proposed.index(update["end"], start)
            old = proposed[start:end]
            new = update["text"]
        elif "prefix" in update:
            matches = [
                line for line in proposed.splitlines()
                if line.startswith(update["prefix"])
            ]
            assert len(matches) == 1, update["key"]
            old, new = matches[0], update["text"]
        else:
            old = update["insert_before"]
            new = update["text"] + "\n\n" + old
        assert proposed.count(old) == 1, update["key"]
        assert old != new, update["key"]
        proposed = proposed.replace(old, new, 1)
        scientific_patches.append((old, new))

    # Undo every authorized change and require exact recovery of pinned main.

    restored = proposed

    for old, new in reversed(scientific_patches):
        assert restored.count(new) == 1
        restored = restored.replace(new, old, 1)

    for old, new in reversed(list(repl.items())):
        assert restored.count(new) == 1

        restored = restored.replace(new, old, 1)

    restored = restored.replace(deadline_new, deadline_old, 1)
    assert restored == original

    (HERE / "proposed_prereg.md").write_text(proposed, encoding="utf-8", newline="\n")

    checks["prereg"] = {
        "owner_slots_original": len(slots),
        "filled": len(repl),
        "remaining_owner_slots": len(slots) - len(repl),
        "non_owner_text_preserved_except_authorized_updates": True,
        "authorized_proposal_update": {
            "document_id": proposal["document_id"],
            "tab_id": proposal["tab_id"],
            "revision_id": proposal["revision_id"],
            "source_file": str(proposal_path.relative_to(REPO)),
            "source_sha256": hashlib.sha256(proposal_path.read_bytes()).hexdigest(),
            "sections": [u["key"] for u in proposal["updates"]],
            "inverse_patch_restores_original": True,
        },
        "authorized_deadline_change": {
            "old": "2026-10-28 AOE",
            "new": "2026-10-30 AOE",
            "source": "Monica, October 28 Slack 7:50 PM; meeting moved to November 1",
        },
        "ready_to_freeze": False,
        "ready_for_final_review": len(slots) == len(repl),
        "freeze_status": "Unfrozen branch; final review and main commit still required",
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
            {k: checks[k] for k in ["P3", "P4", "C4", "C5", "prereg"]},
            indent=2,
            ensure_ascii=True,
        )
    )


if __name__ == "__main__":
    main()
