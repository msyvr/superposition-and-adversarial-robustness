"""Fixed midpoint-detector readouts; no model fitting or learned decoder bias.

Cosines are geometric feature-space readouts, not certified network radii.
"""

import numpy as np


def checked_weights(w):
    w = np.asarray(w, dtype=np.float64)
    if w.ndim != 2 or not all(w.shape) or not np.isfinite(w).all():
        raise ValueError("Weights must be a finite nonempty [hidden, features] matrix")
    return w


def geometry(w, stored_norm):
    w = checked_weights(w)
    gram = w.T @ w
    norm = np.linalg.norm(gram, axis=1)
    cosine = np.divide(
        np.diag(gram), norm, out=np.full(w.shape[1], np.nan), where=norm > 0
    )
    stored = np.linalg.norm(w, axis=0) >= stored_norm
    return {
        "energy": float(np.sum(w * w)),
        "stored_count": int(stored.sum()),
        "stored_indices": np.flatnonzero(stored).tolist(),
        "cosine_per_feature": [float(x) if np.isfinite(x) else None for x in cosine],
        "mean_cosine_over_stored": float(np.mean(cosine[stored]))
        if stored.any()
        else None,
    }


def energy_match(w, target):
    w = checked_weights(w)
    energy = float(np.sum(w * w))
    if not np.isfinite(target) or target <= 0 or energy <= 0:
        raise ValueError("Source and target energies must be positive")
    factor = np.sqrt(target / energy)
    return w * factor, float(factor)


def mismatch_counts(h, present, w, noise, sigma, threshold_fraction):
    """Per-image errors. Zero columns predict absence; ties predict presence.

    Every nonzero column is read, including columns below the stored-count
    cutoff. That cutoff selects the cosine summary, not detection eligibility.
    """
    if sigma < 0 or not np.isfinite(sigma):
        raise ValueError("Noise standard deviation must be nonnegative")
    norms = np.linalg.norm(w, axis=0)
    live = norms > 0
    prediction = np.zeros(present.shape, dtype=bool)
    if live.any():
        unit = w[:, live] / norms[live]
        prediction[:, live] = (h + sigma * noise) @ unit >= threshold_fraction * norms[
            live
        ]
    errors = prediction != present
    return errors.sum(axis=1), errors.sum(axis=0, dtype=np.int64)


def simulate(w, sparsity, sigmas, *, samples, batch_size, seed, threshold_fraction):
    """Independent Bernoulli masks, Uniform[0,1] amplitudes and Gaussian code noise.

    Three separate RNG streams make sampling invariant to batch size. All
    noise levels share inputs and noise draws. Common seeds across arms give
    common random numbers, not additional independent model replicates.
    """
    w = checked_weights(w)
    if not 0 <= sparsity <= 1 or samples < 2 or batch_size < 1:
        raise ValueError("Invalid sparsity or sample/batch count")
    sigmas = np.asarray(sigmas, float)
    if (
        sigmas.ndim != 1
        or not len(sigmas)
        or (sigmas < 0).any()
        or not np.isfinite(sigmas).all()
    ):
        raise ValueError("Expected finite nonnegative noise levels")
    rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
    m, n = w.shape
    totals, squares = np.zeros(len(sigmas)), np.zeros(len(sigmas))
    counts = np.zeros((len(sigmas), n), dtype=np.int64)
    for start in range(0, samples, batch_size):
        size = min(batch_size, samples - start)
        present = rngs[0].random((size, n)) >= sparsity
        h = (present * rngs[1].random((size, n))) @ w.T
        noise = rngs[2].standard_normal((size, m))
        for j, sigma in enumerate(sigmas):
            error, per_feature = mismatch_counts(
                h, present, w, noise, sigma, threshold_fraction
            )
            totals[j] += error.sum()
            squares[j] += np.dot(error.astype(float), error)
            counts[j] += per_feature
    means = totals / samples
    variance = np.maximum((squares - samples * means**2) / (samples - 1), 0)
    return [
        {
            "sigma_per_coordinate": float(sigma),
            "expected_errors_per_example": float(means[j]),
            "fraction_incorrect_features": float(means[j] / n),
            "monte_carlo_standard_error": float(np.sqrt(variance[j] / samples)),
            "errors_per_feature": (counts[j] / samples).tolist(),
        }
        for j, sigma in enumerate(sigmas)
    ]
