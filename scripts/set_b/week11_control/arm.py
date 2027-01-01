"""Draft set (b) controls. No launcher, model training, Hub access or registration."""

import itertools
import math
from copy import copy
from dataclasses import asdict, dataclass
from decimal import Decimal

import torch

GAUSS = (0.06, 0.12, 0.25, 0.50, 1.0)
WD = (0.0, 0.0001, 0.001, 0.002)
INTERIOR = {(a, b): round(math.sqrt(a * b), 2) for a, b in itertools.pairwise(GAUSS)}
GRID = {
    "gaussian": GAUSS + tuple(INTERIOR.values()),
    "bounded": (0.03,),
    "weight_decay": WD,
    "double_clean": (2.0,),
}
DEFAULT_DECAY = 0.0005


@dataclass(frozen=True)
class Run:
    kind: str
    level: float
    seed: int

    def __post_init__(self):
        if (
            self.kind not in GRID
            or type(self.level) not in (int, float)
            or self.level not in GRID[self.kind]
        ):
            raise ValueError("unknown arm or level")
        if type(self.seed) is not int or self.seed not in (42, 43, 44):
            raise ValueError("training seed")

    def identity(self):
        level = GRID[self.kind][GRID[self.kind].index(self.level)]
        return dict(
            asdict(self),
            level=level,
            epochs=200,
            batch=128,
            tf32=False,
            weight_decay=level if self.kind == "weight_decay" else DEFAULT_DECAY,
            pgd_steps=0 if self.kind == "bounded" else None,
            measurement_epsilon=0.0,
            version=2,
            loss_weights={
                "gaussian": [0.5, 1.5],
                "bounded": [0.5, 1.5],
                "double_clean": [2.0, 0.0],
                "weight_decay": [1.0, 0.0],
            }[self.kind],
        )

    def prefix(self):
        return f"set_b_noise/cifar10_resnet18/batch128/{self.kind}_{self.identity()['level']:g}/run_{self.seed - 42}"

    def result(self, reference, recalibrated=False):
        if reference not in ("ncsa", "t4") or type(recalibrated) is not bool:
            raise ValueError("unknown reference or BatchNorm mode")
        bn = "recomputed" if recalibrated else "stored"
        return f"{self.prefix()}/measurement/{reference}/{bn}/layer4.1"

    def resume(self, ck):
        if ck.get("arm") != self.identity() or ck.get("seed") != self.seed:
            raise ValueError("missing or inconsistent arm identity")
        if ck.get("run_idx") != self.seed - 42 or ck.get("batch_size") != 128:
            raise ValueError("mismatched kit fields")


def strength(run, epoch):
    if type(epoch) is not int or not 0 <= epoch < 200:
        raise ValueError("zero-based epoch")
    if run.kind in ("weight_decay", "double_clean"):
        raise ValueError("one-pass clean step only")
    return run.level * (0.33 if epoch < 40 else 0.66 if epoch < 100 else 1.0)


def perturbed(run, x, epoch):
    """CPU used only in synthetic checks. On GPU draw from the device stream."""
    scale = strength(run, epoch)
    if run.kind == "gaussian":
        return x + scale * torch.randn_like(x)
    return (x + torch.empty_like(x).uniform_(-scale, scale)).clamp(0, 1)


def objective(model, criterion, x, targets, run, epoch):
    """Call from training mode. Caller owns backward and optimizer step."""
    clean = criterion(model(x).squeeze(), targets)
    if run.kind == "weight_decay":
        return clean, 0.0, 0
    if run.kind == "double_clean":
        return 2 * clean, 0.0, 0
    noisy = perturbed(run, x, epoch)
    changed = criterion(model(noisy).squeeze(), targets)
    return 0.5 * clean + 1.5 * changed, (noisy - x).detach().square().sum(), x.numel()


def epoch_rms(squared_sum, n):
    if n <= 0 or not math.isfinite(squared_sum) or squared_sum <= 0:
        raise ValueError("missing or invalid perturbation")
    return math.sqrt(squared_sum / n)


def zero_step_attack(attack):
    """Keep the monitor attack unchanged, following the original AttackConfig."""
    if (
        attack.attack_type.lower() != "pgd"
        or not attack.pgd_random_start
        or attack.pgd_steps <= 0
    ):
        raise ValueError("expected the original random-start PGD monitor")
    training_attack = copy(attack)
    training_attack.pgd_steps = 0
    return training_attack


def clean_plan(run, reference, recalibrated=False):
    return {
        "path": run.result(reference, recalibrated),
        "arm": run.identity(),
        "epsilon": 0.0,
        "adversarial_inputs": None,
        "stage": "layer4.1",
        "count_inputs": ("clean",) * 4,
        "count_seeds": (1001, 1002, 1003, 1004),
        "count_conditions": ("raw", "rescale"),
        "topk_seeds": (1001, 1002),
        "topk_conditions": ("standardize", "rescale"),
        "k": 16,
    }


@dataclass(frozen=True)
class Pilot:
    clean_pct: float
    norm_ratio: float

    def valid(self):
        return (
            50 <= self.clean_pct <= 100
            and math.isfinite(self.norm_ratio)
            and self.norm_ratio > 0
        )


def decide(gauss, decay):
    """Proposed pilot conventions for discussion only. No count or TopK inputs."""
    if set(gauss) != set(GAUSS) or set(decay) != set(WD):
        raise ValueError("require both complete pilot grids")
    # Scan in ascending order so a failed pilot cannot set or move the endpoint.
    for row in (*gauss.values(), *decay.values()):
        if type(row) is not Pilot or any(
            type(x) not in (float, int) or not math.isfinite(x)
            for x in (row.clean_pct, row.norm_ratio)
        ):
            raise ValueError("invalid pilot: dated amendment needed")
    if any(
        not (0 <= row.clean_pct <= 100 and row.norm_ratio > 0) for row in decay.values()
    ):
        raise ValueError("invalid pilot: dated amendment needed")
    excluded_decay = [w for w in WD if not decay[w].valid()]
    upper = []
    excluded = []
    for s in GAUSS:
        row = gauss[s]
        if not row.valid():
            if (upper or s == 1.0) and 0 <= row.clean_pct < 50 and row.norm_ratio > 0:
                excluded.append(s)
                continue
            raise ValueError("invalid pilot: dated amendment needed")
        if row.clean_pct <= 78.7:
            upper.append(s)
    if not upper:
        levels = (0.12, 0.25, 0.5)
        note = "fallback: no comparable clean-accuracy claim"
    else:
        hi = min(upper)
        lower = [k for k in GAUSS if k < hi and gauss[k].clean_pct >= 84.0]
        lo = max(lower, default=GAUSS[0])
        if lo >= hi:
            raise ValueError("no lower endpoint: dated amendment needed")
        between = [k for k in GAUSS if lo < k < hi]
        middle = (
            min(between, key=lambda x: (abs(x - math.sqrt(lo * hi)), x))
            if between
            else INTERIOR[lo, hi]
        )
        levels = (lo, middle, hi)
        note = (
            "verify coverage on final models"
            if lower
            else "low endpoint unavailable: report limitation"
        )
    sweep = ()
    # No imputed norm for an interpolated middle level, and no second decision.
    matching = [s for s in levels if s in gauss and gauss[s].norm_ratio >= 1.18]
    if not matching:
        if excluded_decay:
            raise ValueError("invalid pilot: dated amendment needed")
        sides = [
            pair
            for pair in (WD[:2], WD[2:])
            if max(decay[x].norm_ratio for x in pair) >= 1.18
        ]
        if len(sides) > 1:

            def score(pair):
                return min(
                    (
                        abs(Decimal(str(decay[x].norm_ratio)) - Decimal("1.25")),
                        -decay[x].clean_pct,
                    )
                    for x in pair
                )

            sides.sort(key=score)
            if score(sides[0]) == score(sides[1]):
                raise ValueError("unresolved tie: dated amendment needed")
        if sides:
            sweep = sides[0]
    return {
        "levels": levels,
        "coverage": note,
        "weight_decay": sweep,
        "excluded_above_high": excluded if upper else [],
        "excluded_on_fallback": [] if upper else excluded,
        "excluded_decay": excluded_decay,
        "selected_pilots_at_norm_threshold": matching,
    }


def planned_runs(choice):
    """Return proposed identities, never submit them. Reuse the selected pilots."""
    first = {Run("gaussian", g, 42) for g in GAUSS} | {
        Run("weight_decay", w, 42) for w in WD
    }
    final = {Run("bounded", 0.03, s) for s in (42, 43, 44)}
    for kind, levels in (
        ("gaussian", choice["levels"]),
        ("weight_decay", choice["weight_decay"]),
    ):
        final.update(Run(kind, v, s) for v in levels for s in (42, 43, 44))
    if len(set(choice["levels"])) != 3 or tuple(choice["weight_decay"]) not in (
        (),
        WD[:2],
        WD[2:],
    ):
        raise ValueError("proposed cap")
    lo, mid, hi = choice["levels"]
    if (
        not (lo in GAUSS and hi in GAUSS and lo < mid < hi)
        or (mid not in GAUSS and INTERIOR.get((lo, hi)) != mid)
        or len(first | final) > 23
    ):
        raise ValueError("unregistered level or cap")
    return first | final, final


def welch(a, b):
    """Unnormalized difference of independent group means. Model, not reader, is the unit."""
    from iuha.decision import welch_interval

    if len(a) != 3 or len(b) != 3 or not all(map(math.isfinite, (*a, *b))):
        raise ValueError("three model means per group")
    interval = welch_interval(a, b)
    if not math.isfinite(interval.df):
        raise ValueError("degenerate variance")
    return interval
