"""Uncertainty for a five-seed comparison, without a statistics library.

Three numbers decide whether a difference may be called an improvement:

* the **mean paired difference** (treatment minus control, same seed),
* a **bootstrap confidence interval** for that mean,
* a **sign test** p-value over the per-seed signs.

With five seeds the sign test cannot go below p = 0.0625 (2 * 0.5^5), which is
itself the honest headline: this design can show a consistent direction and an
interval that excludes zero, but it cannot reach the conventional 0.05
threshold by itself.  :mod:`src.governance` therefore refuses to call anything
"supported" on the sign test alone.

Everything is seeded through :class:`src.rng.Rng`, so the intervals reproduce.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

from . import config
from .rng import Rng


def mean(values: Sequence[float]) -> float:
    values = list(values)
    if not values:
        raise ValueError("mean of an empty sequence")
    return float(sum(values) / len(values))


def stdev(values: Sequence[float]) -> float:
    """Sample standard deviation (n - 1); 0.0 for a single value."""
    values = list(values)
    if len(values) < 2:
        return 0.0
    average = mean(values)
    variance = sum((value - average) ** 2 for value in values) / (len(values) - 1)
    return float(math.sqrt(variance))


def summarise(values: Sequence[float]) -> Dict[str, float]:
    values = list(values)
    if not values:
        raise ValueError("cannot summarise an empty sequence")
    return {
        "n": float(len(values)),
        "mean": mean(values),
        "std": stdev(values),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def bootstrap_ci(
    values: Sequence[float],
    confidence: float = config.CLAIM_CONFIDENCE,
    resamples: int = config.BOOTSTRAP_RESAMPLES,
    seed: int = config.PRETRAIN_SEED,
) -> Tuple[float, float]:
    """Percentile bootstrap interval for the mean of ``values``.

    Resampling *values* (not a Gaussian) keeps the interval honest for the small,
    non-normal samples this experiment produces: five paired differences.
    """
    values = [float(value) for value in values]
    if not values:
        raise ValueError("bootstrap needs at least one value")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be inside (0, 1)")
    if resamples < 1:
        raise ValueError("resamples must be >= 1")

    rng = Rng(seed)
    n = len(values)
    means: List[float] = []
    for _ in range(resamples):
        total = 0.0
        for _ in range(n):
            total += values[rng.randint(0, n - 1)]
        means.append(total / n)
    means.sort()
    alpha = (1.0 - confidence) / 2.0
    low_index = max(0, min(n - 1, int(math.floor(alpha * resamples))))
    high_index = max(0, min(resamples - 1, int(math.ceil((1.0 - alpha) * resamples)) - 1))
    return float(means[low_index]), float(means[high_index])


def sign_test_p(wins: int, losses: int) -> float:
    """Exact two-sided binomial sign test; ties are excluded from ``n``."""
    if wins < 0 or losses < 0:
        raise ValueError("counts must be non-negative")
    n = wins + losses
    if n == 0:
        return 1.0
    tail = max(wins, losses)
    probability = sum(math.comb(n, k) for k in range(tail, n + 1)) / (2**n)
    return float(min(1.0, 2.0 * probability))


def paired_comparison(
    treatment: Sequence[float],
    control: Sequence[float],
    treatment_name: str = "treatment",
    control_name: str = "control",
    confidence: float = config.CLAIM_CONFIDENCE,
    resamples: int = config.BOOTSTRAP_RESAMPLES,
    seed: int = config.PRETRAIN_SEED,
) -> Dict[str, object]:
    """Paired difference statistics for two arms measured on the same seeds.

    The pairing is the point: both arms see the same labelled subset and the same
    split for a given seed, so the per-seed difference removes split noise and
    leaves the strategy effect.
    """
    treatment = [float(value) for value in treatment]
    control = [float(value) for value in control]
    if len(treatment) != len(control):
        raise ValueError(
            f"paired comparison needs equal lengths, got {len(treatment)} and {len(control)}"
        )
    if not treatment:
        raise ValueError("paired comparison needs at least one pair")

    differences = [t - c for t, c in zip(treatment, control)]
    wins = sum(1 for d in differences if d > 0)
    losses = sum(1 for d in differences if d < 0)
    ties = len(differences) - wins - losses
    low, high = bootstrap_ci(differences, confidence=confidence, resamples=resamples, seed=seed)

    return {
        "treatment": treatment_name,
        "control": control_name,
        "n_pairs": len(differences),
        "treatment_mean": mean(treatment),
        "control_mean": mean(control),
        "mean_difference": mean(differences),
        "std_difference": stdev(differences),
        "ci_low": low,
        "ci_high": high,
        "confidence": confidence,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "sign_test_p": sign_test_p(wins, losses),
        "differences": differences,
        "consistent_direction": bool(wins == len(differences) or losses == len(differences)),
    }


def learning_curve_slope(points: Sequence[Tuple[float, float]]) -> float:
    """Least-squares slope of metric vs log10(labels): how fast labels pay off."""
    if len(points) < 2:
        raise ValueError("need at least two points for a slope")
    xs = [math.log10(max(x, 1.0)) for x, _ in points]
    ys = [y for _, y in points]
    x_mean = mean(xs)
    y_mean = mean(ys)
    numerator = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    denominator = sum((x - x_mean) ** 2 for x in xs)
    if denominator == 0:
        raise ValueError("all label counts are identical")
    return float(numerator / denominator)
