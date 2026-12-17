# RewardLab

> **Multi-Armed Bandit Simulation Lab** — compare epsilon-greedy, UCB1 and greedy policies by cumulative regret, with zero dependencies.

## The problem it solves

Reinforcement-learning demos often hard-code a single policy and offer no reproducible comparison. RewardLab gives you a deterministic bandit environment (Gaussian arms), incremental sample-average policies, and a regret metric, so you can sanity-check an exploration strategy before wiring it into a real system.

## Install

```bash
pip install -e .
```

Python 3.9+, no runtime dependencies.

## Usage

```bash
# UCB1 on three arms
rewardlab run --means 0,0.5,1 --steps 2000 --strategy ucb

# Compare all three policies, JSON for plotting
rewardlab run --means 0,0.5,1 --steps 2000 --compare --format json

# CI gate: fail if regret is too high
rewardlab run --means 0,1 --steps 500 --fail-on-regret 60
```

## Features

- Deterministic seeds for reproducible experiments.
- UCB1 exploration bonus with `c` tuning; epsilon-greedy and pure greedy baselines.
- Cumulative regret, per-arm pull counts, and final value estimates.

MIT licensed.

## v0.2 — regret confidence intervals

The `ci` subcommand runs several independent seeds and reports a normal-approximation
95% confidence interval for cumulative regret, avoiding conclusions drawn from a
single lucky seed:

```bash
rewardlab ci --means 0,0.5,1 --steps 1000 --runs 30
```
