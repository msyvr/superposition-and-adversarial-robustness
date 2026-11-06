"""The [toy] section of config.toml, checked once and then frozen."""

import dataclasses
import math
from dataclasses import dataclass

ATTACK_NORMS = ("own", "mean")


@dataclass(frozen=True)
class ToySettings:
    n_features: int
    n_hidden: int
    init_std: float
    density_max: float
    density_min: float
    grid_points: int
    attack_radius: float
    attack_norm_measure: str
    attack_norm_train: str
    attack_noise: float
    adversarial_mix: float
    steps: int
    learning_rate: float
    batch_size: int
    measure_batches: int
    measure_seed_offset: int
    stored_norm: float
    restarts: int
    dry_run_sparsity: float

    @classmethod
    def from_config(cls, section: dict) -> "ToySettings":
        names = {f.name for f in dataclasses.fields(cls)}
        missing, extra = names - section.keys(), section.keys() - names
        if missing or extra:
            raise ValueError(f"[toy] keys missing: {sorted(missing)}, unexpected: {sorted(extra)}")
        return cls(**section)

    def __post_init__(self) -> None:
        """Runs on every construction, dataclasses.replace included, so no copy escapes the checks."""
        positive_ints = ("n_features", "n_hidden", "grid_points", "steps", "batch_size", "measure_batches", "restarts")
        for name in positive_ints:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"[toy] {name} must be a positive integer, got {value!r}")
        if self.measure_seed_offset <= self.restarts:
            raise ValueError("[toy] measure_seed_offset must exceed restarts, so measuring seeds differ from training")
        if not 0 < self.density_min <= self.density_max <= 1:
            raise ValueError("[toy] densities must satisfy 0 < density_min <= density_max <= 1")
        if not 0 <= self.dry_run_sparsity < 1:
            raise ValueError("[toy] dry_run_sparsity must be in [0, 1)")
        if not 0 <= self.adversarial_mix <= 1:
            raise ValueError("[toy] adversarial_mix must be in [0, 1]")
        for name in ("attack_radius", "learning_rate", "init_std", "stored_norm"):
            if not getattr(self, name) > 0:
                raise ValueError(f"[toy] {name} must be positive")
        if self.attack_noise < 0:
            raise ValueError("[toy] attack_noise must be non-negative")
        for name in ("attack_norm_measure", "attack_norm_train"):
            if getattr(self, name) not in ATTACK_NORMS:
                raise ValueError(f"[toy] {name} must be one of {ATTACK_NORMS}")

    def sparsity_grid(self) -> tuple[float, ...]:
        """S = 1 − density, with density log-spaced from density_max down to density_min (Section 3.2)."""
        if self.grid_points == 1:
            return (1 - self.density_max,)
        step = math.log(self.density_min / self.density_max) / (self.grid_points - 1)
        return tuple(1 - self.density_max * math.exp(k * step) for k in range(self.grid_points))
