"""Command-line interface for RewardLab."""
from __future__ import annotations

import argparse
import sys
from typing import Optional

from .core import BanditEnv, Strategy, run_simulation, render_text, render_json

__version__ = "0.2.0"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rewardlab",
        description="Simulate multi-armed bandit strategies and compare regret.",
    )
    parser.add_argument("--version", action="version", version=f"rewardlab {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run a strategy simulation")
    run.add_argument("--means", required=True, help="comma-separated arm means, e.g. 0,0.5,1")
    run.add_argument("--steps", type=int, default=1000)
    run.add_argument("--strategy", choices=["ucb", "eps", "greedy"], default="ucb")
    run.add_argument("--epsilon", type=float, default=0.1)
    run.add_argument("--c", type=float, default=2.0)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("-f", "--format", choices=["text", "json"], default="text")
    run.add_argument("--compare", action="store_true", help="also run greedy + eps baselines")
    run.add_argument("--fail-on-regret", type=float, default=None,
                     help="exit 1 if cumulative regret exceeds THRESHOLD (for CI)")
    ci = sub.add_parser("ci", help="regret confidence interval across multiple runs")
    ci.add_argument("--means", required=True)
    ci.add_argument("--steps", type=int, default=500)
    ci.add_argument("--runs", type=int, default=20)
    ci.add_argument("--strategy", choices=["ucb", "eps", "greedy"], default="ucb")
    return parser


def main(argv: Optional[list] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "ci":
        from .stats import confidence_interval, repeated_regret
        means = [float(x) for x in args.means.split(",") if x.strip()]
        try:
            samples = repeated_regret(means, args.steps, args.runs, args.strategy)
            lo, hi = confidence_interval(samples)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"regret mean={sum(samples)/len(samples):.3f} "
              f"95% CI=[{lo:.3f}, {hi:.3f}] over {len(samples)} runs")
        return 0
    means = [float(x) for x in args.means.split(",") if x.strip()]
    try:
        results = [run_simulation(means, args.steps, args.strategy,
                                  args.epsilon, args.c, args.seed)]
        if args.compare:
            for s in ("greedy", "eps"):
                if s != args.strategy:
                    results.append(run_simulation(means, args.steps, s,
                                                  args.epsilon, args.c, args.seed))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(render_json(results) if args.format == "json" else render_text(results))
    if args.fail_on_regret is not None and any(
        r.cumulative_regret > args.fail_on_regret for r in results
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
