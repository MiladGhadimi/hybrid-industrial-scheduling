from __future__ import annotations

import argparse
import csv
import json
from importlib import metadata
from math import isfinite
from pathlib import Path

from .benchmark import paired_comparison, plot_results, run_benchmark
from .exact import solve_exact
from .generator import generate_instance
from .heuristic import solve_heuristic
from .model import SchedulingInstance
from .qaoa import solve_qaoa
from .scenarios import analyse_price_scenarios


def _int_list(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.replace(",", " ").split())


def _limit(text: str) -> float:
    value = float(text)
    if not isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("expected a finite non-negative limit")
    return value


def _load_policy(name: str | None):
    """Resolve the requested installed policy without importing any others."""
    installed = metadata.entry_points(group="hybrid_scheduler.policies")
    if not installed:
        raise ValueError("No policy installed. Install a provider of hybrid_scheduler.policies.")
    names = ", ".join(sorted({entry.name for entry in installed}))
    if name is None and len(installed) > 1:
        raise ValueError(f"Multiple policies installed. Choose one with --policy from {names}.")
    matches = [entry for entry in installed if name is None or entry.name == name]
    if not matches:
        raise ValueError(f"Unknown policy {name!r}. Available policies include {names}.")
    if len(matches) > 1:
        raise ValueError(f"Multiple providers registered as {name!r}. Install only one.")
    return matches[0].load()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Hybrid production-sequencing benchmark")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="Generate a reproducible JSON instance")
    gen.add_argument("--size", type=int, default=6)
    gen.add_argument("--seed", type=int, default=11)
    gen.add_argument("--output", default="examples/generated_instance.json")

    solve = sub.add_parser("solve", help="Solve one JSON instance")
    solve.add_argument("instance")
    solve.add_argument("--method", choices=["exact", "heuristic", "qaoa", "cpsat"],
                       default="heuristic")
    solve.add_argument("--depth", type=int, default=1,
                       help="QAOA layers p; 0 reports the warm start with no circuit")
    solve.add_argument("--seed", type=int, default=0, help="QAOA optimizer seed")
    solve.add_argument("--alpha", type=float, default=1.0,
                       help="CVaR tail fraction; 1.0 is the plain expectation")
    solve.add_argument("--shots", type=int, default=128,
                       help="Measurement budget for the best-of-shots readout")
    solve.add_argument("--no-warm-start", action="store_true",
                       help="Start from the uniform superposition instead of the heuristic")
    solve.add_argument("--maxiter", type=int, default=45)

    auto = sub.add_parser("auto", help="Choose a solver using an installed scheduling policy")
    auto.add_argument("instance", help="Scheduling instance in JSON format")
    auto.add_argument("--time-ms", required=True, type=_limit, help="Wall-time limit in milliseconds")
    auto.add_argument("--budget", required=True, type=_limit, help="Compute budget in the policy's units")
    auto.add_argument("--policy", help="Installed policy name, required if several are available")
    auto.add_argument("--seed", type=int, default=0, help="Solver seed")
    auto.add_argument("--dry-run", action="store_true", help="Request a recommendation without solving")

    scenarios = sub.add_parser("scenarios", help="Plan for uncertain electricity prices with exact DP")
    scenarios.add_argument("instance", help="Scheduling instance with nominal slot prices")
    scenarios.add_argument("prices", help="JSON array of named price scenarios and probabilities")

    bench = sub.add_parser("benchmark", help="Run the reproducible benchmark suite")
    bench.add_argument("--output-dir", default="results")
    bench.add_argument("--sizes", type=_int_list, default=(4, 5, 6, 8, 10, 12, 14, 16))
    bench.add_argument("--seeds", type=_int_list, default=(11, 23, 37))
    bench.add_argument("--qaoa-max-size", type=int, default=6)
    bench.add_argument("--qaoa-maxiter", type=int, default=28)
    bench.add_argument("--shots", type=int, default=128)
    bench.add_argument("--no-cpsat", action="store_true",
                       help="Skip the OR-Tools CP-SAT baseline")
    bench.add_argument("--no-plot", action="store_true")

    compare = sub.add_parser("compare", help="Per-instance head-to-head between two methods")
    compare.add_argument("csv")
    compare.add_argument("baseline")
    compare.add_argument("challenger")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "generate":
        instance = generate_instance(args.size, args.seed)
        instance.save(args.output)
        print(args.output)
    elif args.command == "solve":
        instance = SchedulingInstance.load(args.instance)
        if args.method == "exact":
            result = solve_exact(instance)
        elif args.method == "cpsat":
            from .cpsat import solve_cpsat
            result = solve_cpsat(instance)
        elif args.method == "qaoa":
            result = solve_qaoa(
                instance, depth=args.depth, seed=args.seed, maxiter=args.maxiter,
                warm_start=not args.no_warm_start, alpha=args.alpha, shots=args.shots,
            )
        else:
            result = solve_heuristic(instance)
        print(json.dumps(result.to_dict(instance), indent=2))
    elif args.command == "auto":
        try:
            instance = SchedulingInstance.load(args.instance)
            policy = _load_policy(args.policy)
            report = policy(
                instance, time_limit_seconds=args.time_ms / 1000, budget=args.budget,
                seed=args.seed, dry_run=args.dry_run,
            )
            if not isinstance(report, dict):
                raise ValueError("The scheduling policy must return a JSON object.")
            print(json.dumps(report, indent=2, allow_nan=False))
        except (ImportError, OSError, TypeError, ValueError) as exc:
            parser.error(str(exc))
    elif args.command == "scenarios":
        try:
            instance = SchedulingInstance.load(args.instance)
            prices = json.loads(Path(args.prices).read_text(encoding="utf-8"))
            report = analyse_price_scenarios(instance, prices)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        print(json.dumps(report, indent=2, allow_nan=False))
    elif args.command == "compare":
        try:
            with open(args.csv, newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            report = paired_comparison(rows, args.baseline, args.challenger)
        except (OSError, ValueError, csv.Error) as exc:
            parser.error(str(exc))
        print(json.dumps(report, indent=2))
    else:
        run_benchmark(
            sizes=args.sizes, seeds=args.seeds, qaoa_max_size=args.qaoa_max_size,
            qaoa_maxiter=args.qaoa_maxiter, shots=args.shots,
            with_cpsat=not args.no_cpsat, output_dir=args.output_dir,
        )
        if not args.no_plot:
            plot_results(f"{args.output_dir}/benchmark.csv",
                         f"{args.output_dir}/figures/performance.png")
        print(f"Results written to {args.output_dir}")


if __name__ == "__main__":
    main()
