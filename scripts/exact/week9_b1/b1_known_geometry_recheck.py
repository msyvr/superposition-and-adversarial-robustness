"""Week 9 B1: the second check of the known-geometry numbers, each recomputed from the committed files.

Written by team iuha (Track B). The constructed cases are Indranil's: week 2 A1 (#9), a perturbed pentagon and a
trained toy code, each shrunk, rotated to lower overlap at fixed norms, and with a feature dropped; and week 3 A1
(#47), figure 1, which adds the two fitted measures. This rebuilds the codes and recomputes every readout with its own
code, then compares each number with the committed one. It imports nothing from scripts/exact/week2_a1 or week3_a1.

What is recomputed:
  * the pentagon: its four codes from the registered settings, the weight readouts, and the exact detection risk at
    the four noise levels (a sum over the 32 presence states);
  * the trained toy, when --checkpoint gives s29_r01.npz (its SHA-256 is checked first): the weight readouts of the
    base, shrunk and dropped codes; the rotated code's readouts from the values a tight frame with the same column
    norms must have; and the base, shrunk and dropped risks, on the registered draws and again with another seed;
  * figure 1: every fitted row from the 80 committed fit records, and every exact row from the readouts above;
  * the README's statements about the fits (firing atoms, and the TopK loss's change over epochs 41 to 50).

The committed tables, summary and fit records are read with `git show` at #47's merge.

From the repository root (no GPU, no token):
  uv run python scripts/exact/week9_b1/b1_known_geometry_recheck.py --checkpoint <folder>/s29_r01.npz

Writes b1_known_geometry_recheck.json and .md beside this script. Without --checkpoint the run is partial, so
nothing is written unless --out names a folder. Exits 1 if any check fails.
"""

import argparse
import csv
import hashlib
import io
import itertools
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

from iuha.config import load as load_config

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REF_47 = "39fa9d30893a8fd891db97861ad8da1cfe7a8ade"  # PR #47's merge (week 3 A1; week 2 A1's files are final there)
A1, A1_FIGURE = "scripts/exact/week2_a1", "scripts/exact/week3_a1"
FILES = {"pentagon_table": f"{A1}/pentagon_table.csv", "pentagon_features": f"{A1}/pentagon_features.csv",
         "toy_table": f"{A1}/toy_table.csv", "toy_features": f"{A1}/toy_features.csv", "summary": f"{A1}/summary.json",
         "figure1": f"{A1_FIGURE}/figure1.csv", "fit_records": f"{A1_FIGURE}/fit_records.json"}
CHANGES = ("base", "scale", "rotation", "drop")
STORED_NORM = 0.5
READOUTS = ("energy", "fpd", "squared_dot_interference", "fixed_energy_interference", "stored_count")
EXACT_MEASURES = ("fpd", "squared_dot_interference", "fixed_energy_interference")
FITTED_MEASURES = ("effective_count", "normalized_topk_error")
MEAN_M = "cosine_mean_over_base_stored_retained"
OTHER_MEAN_M = (("mean_m_nonzero", "cosine_mean_over_nonzero_columns", "nonzero"),
                ("mean_m_stored", "cosine_mean_over_currently_stored", "currently stored"))
ABS_TOL, REL_TOL = 1e-12, 1e-9
TIGHT_M_TOL = 1e-8     # the rotated toy code is a numerical optimum; its per-feature M is within 1.2e-9 of a tight frame's
MC_SEED, MC_SIGMAS = 2026121901, 5.0   # this check's second set of draws; agreement within 5 combined standard errors
# scripts/exact/week3_a1/README.md at #47: firing atoms in every base and shrunk count fit, and the TopK loss's
# relative change from epoch 41 to 50 (40 fits; percent, positive for a decline).
README_FACTS = {"pentagon firing atoms": 4, "toy firing atoms": 40, "TopK fits declining": 34,
                "toy decline percent, smallest": 0.54, "toy decline percent, largest": 0.59,
                "pentagon decline percent, smallest": -14.55, "pentagon decline percent, largest": 19.96}


def settings() -> dict:
    """The registered constructed-case settings ([exact.week2_a1] in config.toml)."""
    return dict(load_config()["exact"]["week2_a1"])


def git_show(path: str) -> bytes:
    try:
        return subprocess.run(["git", "show", f"{REF_47}:{path}"], cwd=ROOT, check=True, capture_output=True).stdout
    except subprocess.CalledProcessError as error:
        raise FileNotFoundError(f"{path} is not readable at {REF_47[:7]}: {error.stderr.decode().strip()}") from error


def readouts(w: np.ndarray, base_stored: np.ndarray | None = None) -> dict:
    """The weight readouts of a code (columns are features), from its Gram matrix. `base_stored` marks the columns
    the mean M is taken over; zero columns among them are left out."""
    hidden, features = w.shape
    gram = w.T @ w
    squared_norms = np.diag(gram)
    energy = float(squared_norms.sum())
    off_diagonal = float((gram * gram).sum() - (squared_norms * squared_norms).sum())
    raw = off_diagonal / (features * (features - 1))
    rows = np.sqrt((gram * gram).sum(axis=1))
    m = np.where(rows > 0, squared_norms / np.where(rows > 0, rows, 1.0), np.nan)
    norms = np.sqrt(squared_norms)
    retained = (base_stored if base_stored is not None else norms >= STORED_NORM) & (norms > 0)
    return {"energy": energy, "fpd": energy / hidden, "squared_dot_interference": raw,
            "fixed_energy_interference": raw / (energy / features) ** 2,
            "stored_count": int((norms >= STORED_NORM).sum()), "norms": norms, "m": m,
            "mean_m_base_stored": float(m[retained].mean()) if retained.any() else math.nan,
            **other_mean_m(m, norms)}


def other_mean_m(m: np.ndarray, norms: np.ndarray) -> dict:
    """The mean M over the nonzero columns, and over the columns stored now (None if none is)."""
    stored = norms >= STORED_NORM
    return {"mean_m_nonzero": float(m[norms > 0].mean()) if (norms > 0).any() else None,
            "mean_m_stored": float(m[stored].mean()) if stored.any() else None}


def tight_frame_readouts(w: np.ndarray) -> dict:
    """What the readouts must be once w's columns are rotated, norms kept, to the frame-potential lower bound E²/m:
    then W Wᵀ = (E/m) I, so the squared Gram sum is E²/m and M_i = ||w_i|| sqrt(m/E)."""
    hidden, features = w.shape
    squared_norms = (w * w).sum(axis=0)
    energy = float(squared_norms.sum())
    bound = energy * energy / hidden
    raw = (bound - float((squared_norms * squared_norms).sum())) / (features * (features - 1))
    norms = np.sqrt(squared_norms)
    m = norms * math.sqrt(hidden / energy)
    return {"energy": energy, "fpd": energy / hidden, "squared_dot_interference": raw,
            "fixed_energy_interference": raw / (energy / features) ** 2,
            "stored_count": int((norms >= STORED_NORM).sum()), "norms": norms, "m": m,
            "frame_potential_bound": bound, **other_mean_m(m, norms)}


def weakest_stored(w: np.ndarray, tolerance: float = 1e-12) -> int:
    """The first stored column whose norm is within `tolerance` of the smallest stored norm."""
    norms = np.linalg.norm(w, axis=0)
    stored = np.flatnonzero(norms >= STORED_NORM)
    return int(stored[np.flatnonzero(norms[stored] - norms[stored].min() <= tolerance)[0]])


def dropped(w: np.ndarray, column: int) -> np.ndarray:
    """A copy of w with one column set to zero (its target stays in the loss)."""
    out = w.copy()
    out[:, column] = 0.0
    return out


def pentagon_codes(cfg: dict) -> dict:
    """The perturbed pentagon and its three changes, from the registered seed and settings."""
    n = cfg["pentagon_features"]
    angles = 2 * np.pi * np.arange(n) / n
    limit = cfg["angle_perturbation_degrees"]
    offsets = np.deg2rad(np.random.default_rng(cfg["perturbation_seed"]).uniform(-limit, limit, n))
    radius = math.sqrt(cfg["pentagon_energy"] / n)
    base = radius * np.vstack([np.cos(angles + offsets), np.sin(angles + offsets)])
    regular = radius * np.vstack([np.cos(angles), np.sin(angles)])
    column = weakest_stored(base, cfg["drop_tie_tolerance"])
    return {"base": base, "scale": cfg["scale_factor"] * base, "rotation": regular, "drop": dropped(base, column),
            "drop_column": column, "offsets_degrees": np.rad2deg(offsets)}


def presence_states(features: int, presence: float):
    """Every presence pattern of independent binary features, with its probability."""
    for state in itertools.product((0, 1), repeat=features):
        active = sum(state)
        yield np.array(state, dtype=float), presence ** active * (1 - presence) ** (features - active)


def mean_code_norm(w: np.ndarray, presence: float) -> float:
    return math.fsum(prob * float(np.linalg.norm(w @ state)) for state, prob in presence_states(w.shape[1], presence))


def exact_risk(w: np.ndarray, sigma: float, presence: float, threshold: float = 0.5) -> float:
    """The expected number of detection errors: each feature is read along its own unit direction and called present
    above `threshold` times its norm, under Gaussian noise of standard deviation sigma. A zero column is always called
    absent."""
    norms = np.linalg.norm(w, axis=0)
    total = []
    for state, prob in presence_states(w.shape[1], presence):
        code = w @ state
        for i, norm in enumerate(norms):
            if norm == 0:
                total.append(prob * state[i])
                continue
            z = (float(code @ w[:, i]) / norm - threshold * norm) / sigma
            total.append(prob * 0.5 * math.erfc((z if state[i] else -z) / math.sqrt(2)))
    return math.fsum(total)


def monte_carlo_risks(codes: dict, cfg: dict, seed: int) -> dict:
    """{change: [(risk, standard error) per noise level]} for the trained toy: presence, amplitudes and noise are drawn
    in that order from one generator, as week 2 A1's protocol fixes them, and shared by every change."""
    count, sparsity = cfg["toy_sample_count"], cfg["toy_sparsity"]
    hidden, features = next(iter(codes.values())).shape
    rng = np.random.default_rng(seed)
    present = rng.random((count, features)) >= sparsity
    clean_inputs = present * rng.random((count, features))
    noise = rng.standard_normal((count, hidden))
    out = {}
    for change, w in codes.items():
        norms = np.linalg.norm(w, axis=0)
        kept = norms > 0
        directions = w[:, kept] / norms[kept]
        missed_dropped = present[:, ~kept].sum(axis=1)
        rows = []
        for multiplier in cfg["noise_multipliers"]:
            sigma = multiplier * cfg["toy_base_mean_code_norm"]
            called = (clean_inputs @ w.T + sigma * noise) @ directions > cfg["threshold_fraction"] * norms[kept]
            errors = (called != present[:, kept]).sum(axis=1) + missed_dropped
            rows.append((float(errors.mean()), float(errors.std(ddof=1) / math.sqrt(count))))
        out[change] = rows
    return out


def toy_mean_code_norm(w: np.ndarray, cfg: dict, seed: int) -> tuple:
    """(mean, standard error) of the trained toy's clean code norm ||W x|| over this check's own inputs."""
    rng = np.random.default_rng(seed)
    count, features = cfg["toy_sample_count"], w.shape[1]
    present = rng.random((count, features)) >= cfg["toy_sparsity"]
    norms = np.linalg.norm((present * rng.random((count, features))) @ w.T, axis=1)
    return float(norms.mean()), float(norms.std(ddof=1) / math.sqrt(count))


def figure_rows(fit_records: list) -> dict:
    """{(base, change, measure): figure 1's fitted row} from the fit records, pairing base and changed fits by seed."""
    values = {}
    for record in fit_records:
        base, change = record["case"].split("_", 1)
        values.setdefault((base, change, record["measure"]), {})[record["sae_seed"]] = record["value"]
    rows = {}
    for (base, change, measure), changed in values.items():
        if change == "base":
            continue
        reference = values[(base, "base", measure)]
        if sorted(changed) != sorted(reference):
            raise ValueError(f"{base} {change} {measure}: seeds {sorted(changed)} against base {sorted(reference)}")
        seeds = sorted(reference)
        base_value = math.fsum(reference[s] for s in seeds) / len(seeds)
        changed_value = math.fsum(changed[s] for s in seeds) / len(seeds)
        rows[(base, change, measure)] = {"base_value": base_value, "changed_value": changed_value,
                                         "change_minus_base": changed_value - base_value,
                                         "same_seed_differences": [changed[s] - reference[s] for s in seeds]}
    return rows


def largest_difference(a, b) -> float:
    """The largest absolute difference between two equally long sequences. A NaN on either side gives NaN, which no
    check accepts."""
    if len(a) == 0:
        return 0.0
    return float(np.max(np.abs(np.subtract(np.asarray(a, dtype=float), np.asarray(b, dtype=float)))))


def check(group: str, name: str, recomputed, recorded, allowed: float | None = None) -> dict:
    """One comparison of a recomputed value with the committed one. Lists compare by their largest difference."""
    if isinstance(recomputed, (list, tuple)):
        same_length = len(recomputed) == len(recorded)
        diff = largest_difference(recomputed, recorded) if same_length else math.nan
        scale = max((abs(b) for b in recorded), default=0.0)
        limit = allowed if allowed is not None else ABS_TOL + REL_TOL * scale
        return {"group": group, "name": name, "recomputed": list(recomputed), "recorded": list(recorded),
                "abs_diff": float(diff), "allowed": limit, "ok": bool(same_length and diff <= limit)}
    numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (recomputed, recorded))
    if numeric:
        diff = abs(recomputed - recorded)
        limit = allowed if allowed is not None else ABS_TOL + REL_TOL * abs(recorded)
        return {"group": group, "name": name, "recomputed": recomputed, "recorded": recorded, "abs_diff": float(diff),
                "allowed": limit, "ok": bool(diff <= limit)}
    return {"group": group, "name": name, "recomputed": recomputed, "recorded": recorded, "ok": bool(recomputed == recorded)}


def table(text: str) -> dict:
    return {row["change"]: row for row in csv.DictReader(io.StringIO(text))}


def readout_checks(group: str, label: str, mine: dict, recorded: dict) -> list:
    """Each change's readouts and mean M against one committed table."""
    checks = []
    for change in CHANGES:
        row = recorded[change]
        checks += [check(group, f"{label} {change} {name}", mine[change][name], type(mine[change][name])(row[name]))
                   for name in READOUTS]
        tolerance = mine[change].get("m_tolerance")
        checks.append(check(group, f"{label} {change} mean M", mine[change]["mean_m_base_stored"], float(row[MEAN_M]),
                            tolerance))
        checks += [check(group, f"{label} {change} mean M over {what} columns", mine[change][key],
                         float(row[column]) if row[column] != "" else None, tolerance)
                   for key, column, what in OTHER_MEAN_M]
    return checks


def feature_checks(group: str, label: str, mine: dict, features_csv: str) -> list:
    """Per-feature norms and M, as the largest difference over a change's features."""
    recorded = {}
    for row in csv.DictReader(io.StringIO(features_csv)):
        recorded.setdefault(row["change"], []).append(row)
    checks = []
    for change in CHANGES:
        rows = sorted(recorded[change], key=lambda r: int(r["concept"]))
        if [int(r["concept"]) for r in rows] != list(range(1, len(mine[change]["norms"]) + 1)):
            raise ValueError(f"{label} {change}: the per-feature file does not list every concept once")
        norm_diff = largest_difference([float(r["column_norm"]) for r in rows], mine[change]["norms"])
        defined = [i for i, r in enumerate(rows) if r["M_i"] != ""]
        undefined = len(rows) - len(defined)
        m_diff = largest_difference([float(rows[i]["M_i"]) for i in defined], mine[change]["m"][defined])
        m_limit = mine[change].get("m_tolerance") or ABS_TOL + REL_TOL
        checks += [check(group, f"{label} {change} column norms, largest difference", norm_diff, 0.0, ABS_TOL + REL_TOL),
                   check(group, f"{label} {change} per-feature M, largest difference", m_diff, 0.0, m_limit),
                   check(group, f"{label} {change} features with M undefined", int(np.isnan(mine[change]["m"]).sum()),
                         undefined)]
    return checks


def exact_figure_checks(group: str, base: str, mine: dict, figure: dict) -> list:
    """Figure 1's exact rows for one base, from the recomputed readouts."""
    checks = []
    for change in CHANGES[1:]:
        for measure in EXACT_MEASURES:
            row = figure[(base, change, measure)]
            values = (mine["base"][measure], mine[change][measure], mine[change][measure] - mine["base"][measure])
            checks += [check(group, f"{base} {change} {measure} {name}", value, float(row[name]))
                       for name, value in zip(("base_value", "changed_value", "change_minus_base"), values, strict=True)]
    return checks


def fitted_figure_checks(fit_records: list, figure: dict) -> list:
    """Figure 1's fitted rows, from the fit records."""
    checks = []
    for (base, change, measure), row in sorted(figure_rows(fit_records).items()):
        recorded = figure[(base, change, measure)]
        name = f"{base} {change} {measure}"
        checks += [check("figure 1 fits", f"{name} {key}", row[key], float(recorded[key]))
                   for key in ("base_value", "changed_value", "change_minus_base")]
        checks.append(check("figure 1 fits", f"{name} same-seed differences", row["same_seed_differences"],
                            json.loads(recorded["same_seed_differences"])))
    return checks


def fit_fact_checks(fit_records: list) -> list:
    """The README's statements about the 80 fits."""
    firing = {base: {r["fit"]["atoms_firing"] for r in fit_records if r["measure"] == "effective_count"
                     and r["case"] in (f"{base}_base", f"{base}_scale")} for base in ("pentagon", "toy")}
    topk = [r for r in fit_records if r["measure"] == "normalized_topk_error"]
    declines = {base: [100 * (losses[40] - losses[49]) / losses[40]
                       for r in topk if r["case"].startswith(base) for losses in [r["fit"]["fit"]["epoch_losses"]]]
                for base in ("pentagon", "toy")}
    mine = {"pentagon firing atoms": sorted(firing["pentagon"]), "toy firing atoms": sorted(firing["toy"]),
            "TopK fits declining": sum(d > 0 for values in declines.values() for d in values)}
    for base in ("pentagon", "toy"):
        mine[f"{base} decline percent, smallest"] = round(min(declines[base]), 2)
        mine[f"{base} decline percent, largest"] = round(max(declines[base]), 2)
    checks = [check("fit facts", "TopK fits that ran all 50 epochs",
                    sum(len(r["fit"]["fit"]["epoch_losses"]) == 50 for r in topk), 40)]
    for name, recorded in README_FACTS.items():
        expected = [recorded] if name.endswith("firing atoms") else recorded
        checks.append(check("fit facts", name, mine[name], expected, 0.005 if "percent" in name else None))
    return checks


def pentagon_section(inputs: dict, cfg: dict, figure: dict) -> tuple:
    codes = pentagon_codes(cfg)
    base_stored = np.linalg.norm(codes["base"], axis=0) >= STORED_NORM
    mine = {change: readouts(codes[change], base_stored) for change in CHANGES}
    recorded, summary = table(inputs["pentagon_table"]), inputs["summary"]["pentagon"]
    checks = readout_checks("pentagon readouts", "pentagon", mine, recorded)
    presence = cfg["pentagon_presence"]
    norm = mean_code_norm(codes["base"], presence)
    checks.append(check("pentagon risk", "pentagon base mean code norm", norm, summary["base_mean_code_norm"]))
    risks = {change: [exact_risk(codes[change], multiplier * norm, presence, cfg["threshold_fraction"])
                      for multiplier in cfg["noise_multipliers"]] for change in CHANGES}
    checks += [check("pentagon risk", f"pentagon {change} risk at noise {multiplier}", risk,
                     float(recorded[change][f"risk_at_noise_{multiplier}"]))
               for change in CHANGES for multiplier, risk in zip(cfg["noise_multipliers"], risks[change], strict=True)]
    checks += feature_checks("pentagon features", "pentagon", mine, inputs["pentagon_features"])
    checks += exact_figure_checks("figure 1 exact rows", "pentagon", mine, figure)
    section = {"angle_offsets_degrees": codes["offsets_degrees"].tolist(), "drop_column_one_based": codes["drop_column"] + 1,
               "base_mean_code_norm": norm, "risks": risks,
               "readouts": {change: {name: mine[change][name] for name in READOUTS} for change in CHANGES}}
    checks.append(check("pentagon code", "pentagon dropped column (one-based)", section["drop_column_one_based"],
                        summary["drop_column_one_based"]))
    checks.append(check("pentagon code", "pentagon angle offsets (degrees)", section["angle_offsets_degrees"],
                        summary["angle_offsets_degrees"]))
    return section, checks


def toy_section(inputs: dict, cfg: dict, figure: dict) -> tuple:
    base = inputs["toy_weights"]
    base_stored = np.linalg.norm(base, axis=0) >= STORED_NORM
    column = weakest_stored(base, cfg["drop_tie_tolerance"])
    codes = {"base": base, "scale": cfg["scale_factor"] * base, "drop": dropped(base, column)}
    mine = {change: readouts(code, base_stored) for change, code in codes.items()}
    tight = tight_frame_readouts(base)
    mine["rotation"] = {**tight, "mean_m_base_stored": float(tight["m"][base_stored].mean()), "m_tolerance": TIGHT_M_TOL}
    summary = inputs["summary"]["toy"]
    checks = readout_checks("toy readouts", "toy", mine, table(inputs["toy_table"]))
    checks += [check("toy readouts", "toy dropped column (one-based)", column + 1, summary["drop_column_one_based"]),
               check("toy readouts", "toy frame-potential lower bound E²/m", tight["frame_potential_bound"],
                     summary["rotation"]["universal_frame_potential_lower_bound"]),
               check("toy readouts", "toy rotated code's frame potential against the bound",
                     tight["frame_potential_bound"], summary["rotation"]["frame_potential"])]
    norm, norm_error = toy_mean_code_norm(base, cfg, MC_SEED)
    checks.append(check("toy noise level", "toy base mean code norm (independent estimate)", norm,
                        cfg["toy_base_mean_code_norm"], MC_SIGMAS * math.sqrt(2) * norm_error))
    checks += feature_checks("toy features", "toy", mine, inputs["toy_features"])
    checks += exact_figure_checks("toy figure 1 exact rows", "toy", mine, figure)
    recorded, noise = table(inputs["toy_table"]), cfg["noise_multipliers"]
    replay = monte_carlo_risks(codes, cfg, cfg["toy_data_noise_seed"])
    risks = monte_carlo_risks(codes, cfg, MC_SEED)
    for change in codes:
        committed = [float(recorded[change][f"risk_at_noise_{multiplier}"]) for multiplier in noise]
        for multiplier, theirs, (same, _), (mine_risk, error) in zip(noise, committed, replay[change], risks[change],
                                                                     strict=True):
            name = f"toy {change} risk at noise {multiplier}"
            checks.append(check("toy risk (the registered draws)", name, same, theirs))
            checks.append(check("toy risk (independent Monte Carlo)", name, mine_risk, theirs,
                                MC_SIGMAS * math.sqrt(2) * error))
    section = {"drop_column_one_based": column + 1, "frame_potential_bound": tight["frame_potential_bound"],
               "monte_carlo": {"seed": MC_SEED, "samples": cfg["toy_sample_count"],
                               "risks": {c: [r for r, _ in rows] for c, rows in risks.items()},
                               "standard_errors": {c: [e for _, e in rows] for c, rows in risks.items()}},
               "readouts": {change: {name: mine[change][name] for name in READOUTS} for change in CHANGES}}
    return section, checks


def scale_identity_checks(inputs: dict, cfg: dict) -> list:
    """R at half the weights and noise σ equals R at the base weights and noise 2σ, so the tables' shrunk rows are
    their base rows moved one noise level."""
    noise = cfg["noise_multipliers"]
    checks = []
    for label in ("pentagon", "toy"):
        rows = table(inputs[f"{label}_table"])
        checks += [check("risk scale identity", f"{label} shrunk risk at {low} against base risk at {high}",
                         float(rows["scale"][f"risk_at_noise_{low}"]), float(rows["base"][f"risk_at_noise_{high}"]))
                   for low, high in itertools.pairwise(noise)]
    return checks


def not_checked(with_checkpoint: bool) -> list:
    rotation = ("The rotated toy code's weights are not committed, so its readouts are checked against the values a "
                "tight frame with the base's column norms must have, and its risk row is not checked.")
    risks = ("The trained toy's risks are replayed on the registered draws, and run again with another seed. The second "
             f"run agrees within sampling error only ({MC_SIGMAS:g} combined standard errors); its twelve comparisons "
             "share one set of draws, so they are close to one comparison. Both runs set the noise from the registered "
             "base mean code norm, which is checked by an estimate, not recomputed from week 2 B1's inputs.")
    items = [rotation, risks,
             "The 80 autoencoder fits are not refitted: figure 1's fitted rows are recomputed from the fit records."]
    if not with_checkpoint:
        items.append("This run had no checkpoint, so the trained toy's readouts and risks are not checked.")
    return items


def recheck(inputs: dict) -> dict:
    """Every recomputed value beside its committed one. Pure: `inputs` is what load_inputs returns."""
    cfg = inputs["settings"]
    figure = {(r["base"], r["change"], r["measure"]): r for r in csv.DictReader(io.StringIO(inputs["figure1"]))}
    pentagon, checks = pentagon_section(inputs, cfg, figure)
    checks += scale_identity_checks(inputs, cfg)
    checks += fitted_figure_checks(inputs["fit_records"], figure) + fit_fact_checks(inputs["fit_records"])
    toy = None
    if inputs["toy_weights"] is not None:
        toy, toy_checks = toy_section(inputs, cfg, figure)
        checks += toy_checks
    passed = sum(c["ok"] for c in checks)
    return {"task": "week 9 B1, second check of the known-geometry numbers", "inputs": inputs["sources"],
            "toy_checkpoint": inputs["toy_checkpoint"], "tolerance": {"absolute": ABS_TOL, "relative": REL_TOL},
            "pentagon": pentagon, "toy": toy, "not_checked": not_checked(toy is not None), "checks": checks,
            "passed": passed, "total": len(checks), "ok": passed == len(checks)}


def load_inputs(checkpoint: Path | None = None) -> dict:
    """The committed files at #47's merge, the registered settings, and the toy's weights if a checkpoint is given."""
    cfg, sources, texts = settings(), {}, {}
    for name, path in FILES.items():
        data = git_show(path)
        sources[path] = {"commit": REF_47, "sha256": hashlib.sha256(data).hexdigest()}
        texts[name] = data.decode("utf-8")
    weights, record = None, None
    if checkpoint is not None:
        digest = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
        if digest != cfg["toy_checkpoint_sha256"]:
            raise ValueError(f"{checkpoint} has SHA-256 {digest}, not the registered {cfg['toy_checkpoint_sha256']}")
        with np.load(checkpoint, allow_pickle=False) as data:
            weights = np.array(data["w"], dtype=float)
        if weights.shape != (20, 100):
            raise ValueError(f"the toy's weights should be 20 by 100, got {weights.shape}")
        record = {"file": Path(checkpoint).name, "sha256": digest}
    return {**texts, "summary": json.loads(texts["summary"]), "fit_records": json.loads(texts["fit_records"]),
            "settings": cfg, "sources": sources, "toy_weights": weights, "toy_checkpoint": record}


def render_md(report: dict) -> str:
    """The report as Markdown: the checks by group, and what is not checked."""
    checkpoint = report["toy_checkpoint"]
    summary = (f"{report['passed']} of {report['total']} checks pass. Each value is recomputed with this script's own "
               "code and compared with the committed one.")
    toy = "Trained toy checkpoint: not given, so the toy's readouts are not checked."
    if checkpoint:
        toy = f"Trained toy checkpoint: {checkpoint['file']} (SHA-256 {checkpoint['sha256'][:12]}…, as registered)."
    lines = ["# Week 9 B1: second check of the known-geometry numbers", "", summary, "", toy, "",
             "| what is checked | checks | pass | largest difference |", "| --- | --- | --- | --- |"]
    for group in dict.fromkeys(c["group"] for c in report["checks"]):
        rows = [c for c in report["checks"] if c["group"] == group]
        largest = max((c["abs_diff"] for c in rows if "abs_diff" in c), default=0.0)
        lines.append(f"| {group} | {len(rows)} | {sum(c['ok'] for c in rows)} | {largest:.3g} |")
    lines += ["", "Not checked:", ""] + [f"- {item}" for item in report["not_checked"]]
    failed = [c for c in report["checks"] if not c["ok"]]
    if failed:
        lines += ["", "Failed:", ""] + [f"- {c['name']}: recomputed {c['recomputed']}, committed {c['recorded']}"
                                        for c in failed]
    return "\n".join(lines) + "\n"


def write_report(report: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "b1_known_geometry_recheck.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n",
                                                        encoding="utf-8")
    (out / "b1_known_geometry_recheck.md").write_text(render_md(report), encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, help="s29_r01.npz, the trained toy code (its SHA-256 is checked)")
    parser.add_argument("--out", type=Path, help="the folder the report is written to. Default: beside this script "
                        "with --checkpoint; without it the run is partial and nothing is written unless --out is given")
    args = parser.parse_args(argv)
    report = recheck(load_inputs(args.checkpoint))
    out = args.out or (HERE if args.checkpoint else None)
    if out is None:
        print("no report written: without --checkpoint the trained toy is not checked, and the committed report is "
              "the complete one. Give --out <folder> to write this partial report.")
    else:
        write_report(report, out)
    print(f"{report['passed']} of {report['total']} checks pass")
    for failed in (c for c in report["checks"] if not c["ok"]):
        print(f"FAILED {failed['name']}: recomputed {failed['recomputed']}, committed {failed['recorded']}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
