"""Seeded randomness with an explicit, documented generator.

Why not ``numpy.random``?  In this environment NumPy's compiled random
extension is blocked by an application-control policy, so importing it fails.
The project therefore owns its randomness in one place.

The generator is Python's standard-library Mersenne Twister
(``random.Random``), whose ``random()`` sequence is stable across versions and
platforms.  Every stochastic step in the pipeline - data generation, the split,
weight initialisation and batch shuffling - takes an explicit seed and creates
its own :class:`Rng`, so no two steps can silently share or perturb state.

Reproducibility therefore rests on two rules enforced here and in the tests:

* never call module-level ``random`` functions,
* never rely on dictionary or set ordering for a random draw.
"""

from __future__ import annotations

import math
import random
from typing import List, Optional, Sequence, TypeVar

T = TypeVar("T")


class Rng:
    """Thin wrapper adding the distributions the experiment needs."""

    def __init__(self, seed: int) -> None:
        self.seed = int(seed)
        self._random = random.Random(self.seed)

    # -- primitives ---------------------------------------------------------
    def random(self) -> float:
        """Uniform float in ``[0, 1)``."""
        return self._random.random()

    def uniform(self, low: float = 0.0, high: float = 1.0) -> float:
        if high < low:
            raise ValueError("high must be >= low")
        return low + (high - low) * self._random.random()

    def normal(self, mean: float = 0.0, sigma: float = 1.0) -> float:
        """Gaussian draw via the inverse-CDF-free ``normalvariate`` method."""
        if sigma < 0:
            raise ValueError("sigma must be non-negative")
        return self._random.normalvariate(mean, sigma)

    def randint(self, low: int, high: int) -> int:
        """Integer in ``[low, high]``, inclusive on both ends."""
        return self._random.randint(low, high)

    def poisson(self, lam: float) -> int:
        """Knuth's method; exact and simple for the small rates used here."""
        if lam < 0:
            raise ValueError("lam must be non-negative")
        if lam == 0:
            return 0
        threshold = math.exp(-lam)
        count = 0
        product = self._random.random()
        while product > threshold:
            count += 1
            product *= self._random.random()
        return count

    def gamma(self, alpha: float, beta: float = 1.0) -> float:
        if alpha <= 0 or beta <= 0:
            raise ValueError("alpha and beta must be positive")
        return self._random.gammavariate(alpha, beta)

    def choice(self, population: Sequence[T], weights: Optional[Sequence[float]] = None) -> T:
        if len(population) == 0:
            raise ValueError("cannot choose from an empty population")
        if weights is None:
            return population[self._random.randrange(len(population))]
        return self._random.choices(list(population), weights=list(weights), k=1)[0]

    def shuffle(self, values: List[T]) -> None:
        """In-place Fisher-Yates shuffle."""
        self._random.shuffle(values)

    def permutation(self, n: int) -> List[int]:
        values = list(range(int(n)))
        self._random.shuffle(values)
        return values

    def binomial(self, trials: int, probability: float) -> int:
        if not 0.0 <= probability <= 1.0:
            raise ValueError("probability must be in [0, 1]")
        return sum(1 for _ in range(trials) if self._random.random() < probability)
