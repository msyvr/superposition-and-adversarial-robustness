"""Every readout of a toy model, on every arm (week 3, task B8).

Written by team iuha. Week 2's readouts (readouts.readouts), plus:
- the attack: clean and attacked reconstruction error on the measuring inputs (experiment.measure, Section 3.1.3's
  one-step L2 attack at 0.1 of the batch's mean input norm), and their ratio;
- vulnerability: that ratio divided by the same arm's ratio at S = 0 at the same restart (with_vulnerability);
- the count: count.py's 200-atom autoencoder on the model's 10,000 hidden codes in its three conditions at both
  seeds (p3.count_fits, as P3 read the standard arm), the global rescale to the standard arm's mean code norm at the
  model's sparsity.
Each function that draws inputs seeds itself from the model's restart, so the readouts do not depend on their order.
A model's record is saved under states/ as it finishes and reused only if it was made from the same file and settings.
"""

import dataclasses
import json
import os
import statistics
from pathlib import Path

from iuha.measures.count import CONDITIONS, VERSION

from .experiment import measure
from .grid import CPU, file_sha256, json_safe
from .p3 import CONTRACT, count_fits, hidden_codes
from .readouts import readouts
from .sweep import load_model, weights_path

ATTACK_FIELDS = ("clean_error", "attacked_error", "attacked_over_clean")


def model_readouts(model, job, settings, device, p3=None, reference_norm=None, ae=CONTRACT):
    """Week 2's readouts and the attack's, and with p3 the count in each condition (its mean over the seeds) and
    every fit."""
    row = readouts(model, job.sparsity, job.restart, settings, device)
    attack = measure(model, job.sparsity, job.restart, settings, device)
    row.update({name: attack[name] for name in ATTACK_FIELDS})
    if p3 is not None:
        codes = hidden_codes(model, job.sparsity, job.restart, settings, p3.count_codes)
        fits = count_fits(codes, reference_norm, p3, ae, device)
        row["count_fits"] = fits
        for condition in CONDITIONS:
            row[f"count_{condition}"] = statistics.fmean(f["count"] for f in fits if f["condition"] == condition)
    return row


def with_vulnerability(rows):
    """New rows with vulnerability: attacked_over_clean over the same arm's at S = 0 (sparsity index 0) at the same
    restart, the model with every feature present (Section 3.1.3; the task brief's reading)."""
    baseline = {(r["arm"], r["restart"]): r["attacked_over_clean"] for r in rows if r["sparsity_index"] == 0}
    out = []
    for r in rows:
        key = (r["arm"], r["restart"])
        if key not in baseline:
            raise ValueError(f"no S = 0 model for {r['arm']} restart {r['restart']} to normalize vulnerability by")
        out.append({**r, "vulnerability": r["attacked_over_clean"] / baseline[key]})
    return out


def state_path(states, job):
    return Path(states) / job.arm / f"s{job.sparsity_index:02d}_r{job.restart:02d}.json"


def _normal(value):
    """As JSON reads it back, NaN as null, so a saved record compares equal to the one written."""
    return json.loads(json.dumps(json_safe(value)))


def measure_and_save(job, settings, checkpoints, states, coefficient=None, p3=None, reference_norm=None,
                     ae=CONTRACT, device=None):
    """A model's record: its provenance and every readout. Read from its file if one exists, after checking it was
    made from the same weights file and settings; else measured and saved (written whole, then renamed)."""
    weights = weights_path(checkpoints, job)
    provenance = _normal({
        "job": dataclasses.asdict(job),
        "coefficient": coefficient,
        "weights_sha256": file_sha256(weights),
        "settings": dataclasses.asdict(settings),
        "p3_settings": dataclasses.asdict(p3) if p3 is not None else None,
        "ae_config": dataclasses.asdict(ae) if p3 is not None else None,
        "count_version": VERSION if p3 is not None else None,
        "reference_norm": reference_norm,
    })
    path = state_path(states, job)
    if path.exists():
        saved = json.loads(path.read_text())
        for key, value in provenance.items():
            if saved.get(key) != value:
                raise ValueError(f"{path} was made with another {key}: {saved.get(key)!r}, not {value!r}")
        return saved
    model, _ = load_model(weights, settings, job, coefficient)
    record = _normal({**provenance, **model_readouts(model, job, settings, device or CPU, p3, reference_norm, ae)})
    path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = path.with_name(f"{path.name}.tmp{os.getpid()}")
    partial_path.write_text(json.dumps(record, indent=1) + "\n")
    partial_path.replace(path)
    return record


def measure_job(job, settings, checkpoints, states, coefficients, p3, reference_norms, ae=CONTRACT):
    """measure_and_save at the job's coefficient and its sparsity's reference norm (a top-level function, so it
    pickles); p3 None reads no count."""
    coefficient = coefficients[job.sparsity_index] if job.arm == "penalty" else None
    reference_norm = reference_norms[job.sparsity_index] if p3 is not None else None
    return measure_and_save(job, settings, checkpoints, states, coefficient, p3, reference_norm, ae)
