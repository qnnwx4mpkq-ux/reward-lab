"""Confidence-interval helper added after the initial release."""
from __future__ import annotations

import math
from typing import List, Tuple

from .core import SimResult, run_simulation


def mean_std(values: List[float]) -> Tuple[float, float]:
    """Return (mean, population standard deviation) for a non-empty sample."""
    if not values:
        raise ValueError("values must not be empty")
    mean = sum(values) / len(values)
    var = sum((x - mean) ** 2 for x in values) / len(values)
    return mean, math.sqrt(var)


def confidence_interval(values: List[float], z: float = 1.96) -> Tuple[float, float]:
    """Normal-approximation CI for the mean of `values`."""
    mean, std = mean_std(values)
    margin = z * std / math.sqrt(len(values))
    return mean - margin, mean + margin


def repeated_regret(means: List[float], steps: int, runs: int = 20,
                    strategy: str = "ucb") -> List[float]:
    """Run several independent seeds and collect cumulative-regret samples."""
    if runs < 1:
        raise ValueError("runs must be >= 1")
    return [run_simulation(means, steps, strategy, seed=s).cumulative_regret
            for s in range(runs)]
