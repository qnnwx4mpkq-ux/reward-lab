"""Core bandit simulation: strategies, running stats, and regret computation."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List

__all__ = ["BanditEnv", "Strategy", "run_simulation", "render_text", "render_json"]


@dataclass
class BanditEnv:
    """A stochastic k-armed bandit with fixed Gaussian reward distributions."""
    means: List[float]
    seed: int = 0

    def __post_init__(self):
        if not self.means:
            raise ValueError("at least one arm is required")
        self.rng = random.Random(self.seed)
        self.best = max(self.means)

    def pull(self, arm: int) -> float:
        if arm < 0 or arm >= len(self.means):
            raise IndexError(f"arm {arm} out of range")
        return self.rng.gauss(self.means[arm], 1.0)


class Strategy:
    """Epsilon-greedy / UCB1 policy with incremental sample-average estimates."""

    def __init__(self, n_arms: int, epsilon: float = 0.1, c: float = 2.0, seed: int = 0):
        if n_arms < 1:
            raise ValueError("n_arms must be >= 1")
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must be in [0, 1]")
        self.n_arms = n_arms
        self.epsilon = epsilon
        self.c = c
        self.rng = random.Random(seed)
        self.counts: List[int] = [0] * n_arms
        self.values: List[float] = [0.0] * n_arms
        self.total = 0
        self.tried: set = set()

    def select(self) -> int:
        self.total += 1
        # Pull each arm once so UCB terms are well defined.
        untried = [i for i in range(self.n_arms) if i not in self.tried]
        if untried:
            arm = self.rng.choice(untried)
            self.tried.add(arm)
            return arm
        if self.rng.random() < self.epsilon:
            return self.rng.randrange(self.n_arms)
        if self.c > 0:
            scores = [
                self.values[i] + self.c * math.sqrt(math.log(self.total) / self.counts[i])
                for i in range(self.n_arms)
            ]
        else:
            scores = list(self.values)
        best = max(scores)
        return self.rng.choice([i for i, s in enumerate(scores) if s == best])

    def update(self, arm: int, reward: float) -> None:
        self.counts[arm] += 1
        n = self.counts[arm]
        self.values[arm] += (reward - self.values[arm]) / n


@dataclass
class SimResult:
    strategy: str
    steps: int
    total_reward: float
    cumulative_regret: float
    arm_counts: List[int]
    final_estimates: List[float]

    def as_dict(self):
        return {
            "strategy": self.strategy,
            "steps": self.steps,
            "total_reward": round(self.total_reward, 4),
            "cumulative_regret": round(self.cumulative_regret, 4),
            "arm_counts": self.arm_counts,
            "final_estimates": [round(v, 4) for v in self.final_estimates],
        }


def run_simulation(means: List[float], steps: int, strategy: str = "ucb",
                   epsilon: float = 0.1, c: float = 2.0, seed: int = 0) -> SimResult:
    if steps < 1:
        raise ValueError("steps must be >= 1")
    mode = strategy.lower()
    if mode not in ("ucb", "eps", "greedy"):
        raise ValueError("strategy must be one of: ucb, eps, greedy")
    env = BanditEnv(means, seed=seed)
    eps = epsilon if mode == "eps" else 0.0
    cval = c if mode == "ucb" else 0.0
    policy = Strategy(len(means), epsilon=eps, c=cval, seed=seed + 1)
    reward_sum = 0.0
    regret = 0.0
    for _ in range(steps):
        arm = policy.select()
        r = env.pull(arm)
        policy.update(arm, r)
        reward_sum += r
        regret += env.best - means[arm]
    return SimResult(mode, steps, reward_sum, regret, list(policy.counts), list(policy.values))


def render_text(results: List[SimResult]) -> str:
    lines = ["RewardLab Bandit Simulation", "=" * 40]
    for r in results:
        lines.append(f"Strategy        : {r.strategy}")
        lines.append(f"Steps           : {r.steps}")
        lines.append(f"Total reward    : {r.total_reward:.3f}")
        lines.append(f"Cumulative regret: {r.cumulative_regret:.3f}")
        lines.append(f"Arm pulls       : {r.arm_counts}")
        lines.append("-" * 40)
    return "\n".join(lines)


def render_json(results: List[SimResult]) -> str:
    import json
    return json.dumps([r.as_dict() for r in results], indent=2, ensure_ascii=False)
