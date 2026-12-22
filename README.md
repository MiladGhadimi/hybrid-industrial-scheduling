# Hybrid industrial scheduling

Choose a production order for one machine while balancing late deliveries, electricity prices and changeovers between product families. Each job occupies one time slot. This repository includes a planner for uncertain prices and a benchmark comparing classical solvers with simulated permutation QAOA.

[Price scenarios](#planning-before-electricity-prices-are-known) · [Automatic selection](#automatic-selection) · [Benchmark](#benchmark-results) · [Methodology](docs/methodology.md) · [Raw data](results/benchmark.csv) · [Tests](tests)

## Planning before electricity prices are known

A planner must commit to a six-job sequence before learning whether electricity prices will spike early or late. The example uses three synthetic price curves. Moving J04 from slot 1 to slot 3 lowers the expected cost from **7.1249 to 7.0063**. The trade-off is visible in the two scenarios where the original plan costs less.

![The new sequence saves 1.665% in expectation. Only the early price spike benefits.](results/figures/price_scenarios.svg)

Run the example with Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[cpsat]"
hybrid-schedule scenarios examples/sample_instance.json examples/price_scenarios.json
```

The nominal plan uses the [original price curve](examples/sample_instance.json). The second plan uses the probability-weighted price for each slot. This minimizes expected cost exactly because the energy term is linear in prices for a fixed order. The planner uses dynamic programming and keeps the same sequence in every scenario. It does not adapt the order after prices are revealed.

The [report](results/price_scenarios.json) compares both plans with a separate optimum for each price curve. Knowing the curve in advance would save a further **0.0140 cost units** on average. The [test](tests/test_scenarios.py) checks this calculation against all 720 orders. These figures describe the [synthetic inputs](examples/price_scenarios.json) and their assumed probabilities.

To experiment, supply a JSON array with a unique name, a positive probability and one finite price per slot for each scenario. Probabilities must sum to one. To reproduce the figure from the bundled example, run the following.

```bash
hybrid-schedule scenarios examples/sample_instance.json examples/price_scenarios.json > results/price_scenarios.json
python examples/plot_scenarios.py
```

## Automatic selection

A solver selection policy can use the [benchmark CSV](results/benchmark.csv) to choose one configuration before starting a job. The scheduler provides the execution interface. The optional `auto` command requires an installed policy provider that defines its own compute prices and ranking rule.

```bash
hybrid-schedule auto examples/sample_instance.json --time-ms 50 --budget 0.1 --dry-run
hybrid-schedule auto examples/sample_instance.json --time-ms 50 --budget 0.1
```

With multiple providers, specify `--policy NAME`. A missing or ambiguous provider stops the command before any solver runs. The other commands work without a provider.

For direct use without a policy, the portfolio exposes the same method names and settings as the benchmark.

```python
from hybrid_scheduler.model import SchedulingInstance
from hybrid_scheduler.portfolio import available_methods, solve_method

instance = SchedulingInstance.load("examples/sample_instance.json")
print(available_methods(instance.size))
result = solve_method(instance, "greedy_local_search")
print(result.to_dict(instance))
```

To add a provider, register a callable under the `hybrid_scheduler.policies` entry-point group in your own Python package. It receives `(instance, *, time_limit_seconds, budget, seed, dry_run)` and returns a JSON-compatible dictionary. The provider owns calibration, budget checks, independent verification and reporting. CP-SAT accepts a search time limit. Other solvers can finish late, so check elapsed time before returning an answer.

## Benchmark results

Exact dynamic programming and OR-Tools CP-SAT agree on all **24 instances** with 4 to 16 jobs. The smaller comparison below covers all **nine shared instances** with 4, 5 or 6 jobs and seeds 11, 23 and 37. Every sampler receives 128 draws. Each QAOA run enumerates the feasible permutations to simulate its statevector.

| Method | Mean gap | Expected gap with 128 draws | Optima | Single-draw success | Median time |
|---|---:|---:|---:|---:|---:|
| Exact DP | 0.00% | — | 9/9 | — | 0.0002 s |
| CP-SAT | 0.00% | — | 9/9 | — | 0.0097 s |
| Greedy + local search | 4.11% | — | 7/9 | — | 0.0002 s |
| Uniform random | 1.73% | 4.75% | 7/9 | 1.71% | 0.0014 s |
| Warm start, p = 0 | 4.11% | 4.11% | 7/9 | 54.44% | 0.0022 s |
| Warm, p = 1, mean | 4.11% | 4.10% | 7/9 | 55.28% | 0.1633 s |
| Warm, p = 1, CVaR 10% | 0.00% | 0.24% | 9/9 | 36.92% | 0.0969 s |
| Warm, p = 3, CVaR 5% | 0.00% | 0.0045% | 9/9 | 14.56% | 1.8083 s |
| Cold, p = 1, mean | 2.73% | 4.22% | 7/9 | 4.03% | 0.1676 s |
| Cold, p = 3, CVaR 5% | 2.14% | 2.34% | 7/9 | 6.29% | 3.5969 s |

The observed gap uses the returned schedule. For a sampler, that is the cheapest of the 128 draws. The expected gap averages the best achievable draw over repeated independent batches of 128, computed from the distribution. A smaller gap is better.

![Optimality gaps for the shared instances and the full classical range, with median runtime by size](results/figures/performance.png)

### What changes the answer?

- **Initial state.** With no QAOA layers, the warm start already matches the heuristic's returned cost on all nine instances. Optimizing the mean cost at depth one gives nine ties again. The distributions can still change.
- **Training objective.** CVaR averages the cheapest fraction of the distribution. At depth one with a 10% tail, warm QAOA beats the heuristic on two instances and ties on seven. Both warm CVaR configurations reach all nine optima in the recorded batches. Uniform random sampling also reaches seven of the nine.
- **Readout.** For the warm depth-three CVaR run the mean single-draw success probability is 14.56%. The chance of at least one optimum in 128 draws averages **99.955%**. This is the mean of $1-(1-p_i)^{128}$ over instances, where $p_i$ is the optimum probability on instance $i$. Applying this formula to the average $p_i$ would overstate success.

Compare the observed costs yourself.

```bash
hybrid-schedule compare results/benchmark.csv greedy_local_search warm_start_permutation_qaoa_p1
hybrid-schedule compare results/benchmark.csv greedy_local_search warm_start_permutation_qaoa_p1_cvar0.1
```

### Classical methods across all 24 instances

| Method | Mean gap | Optima | Median time |
|---|---:|---:|---:|
| Exact DP | 0.00% | 24/24 | 0.0067 s |
| CP-SAT | 0.00% | 24/24 | 0.0220 s |
| Greedy + local search | 3.61% | 15/24 | 0.0014 s |
| Uniform random | 47.78% | 7/24 | 0.0012 s |

[Summary statistics](results/summary.json) include both comparison groups. In the CSV, `optimal` means the result matches the reference cost. The separate `proved_optimal` field identifies solver certificates. Empty sampling metrics indicate that a distribution was unavailable or inapplicable.

Runtime depends on the environment. The quantum simulator computes all permutation costs before optimizing, so its runtime includes work that already determines the optimum. The experiments support comparisons of solution quality on small instances. They provide no evidence of quantum speedup.

## Run a solver or regenerate the benchmark

```bash
hybrid-schedule solve examples/sample_instance.json --method exact
hybrid-schedule solve examples/sample_instance.json --method cpsat
hybrid-schedule solve examples/sample_instance.json --method heuristic
hybrid-schedule solve examples/sample_instance.json --method qaoa --depth 0
hybrid-schedule solve examples/sample_instance.json --method qaoa --depth 1 --alpha 0.10 --shots 128
hybrid-schedule solve examples/sample_instance.json --method qaoa --depth 3 --alpha 0.05 --no-warm-start
hybrid-schedule generate --size 8 --seed 42 --output examples/generated_instance.json
```

The reference run used Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, OR-Tools 9.15.6755, pandas 2.2.3 and Matplotlib 3.10.8. The commands below put fresh data in a separate directory. Optimizer results can vary slightly across numerical libraries.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 hybrid-schedule benchmark --output-dir replay
hybrid-schedule benchmark --sizes "4 6 8" --seeds "11 23" --shots 512 --no-cpsat --output-dir quick-run
python -m pip install -e ".[dev]"
python -m pytest -q
ruff check src tests examples
```

## Model and solver choices

The objective adds priority-weighted lateness, energy demand times the price of the assigned slot, and setup costs between consecutive families. The default weights are 1.0, 0.35 and 0.7. Slots are zero-indexed. [Methodology](docs/methodology.md) gives the equations, validation procedure and scope of the comparison.

| Solver | How it works | Main limitation |
|---|---|---|
| Exact DP | Stores the cheapest prefix for each job subset and final job | Exponential memory, capped at 20 jobs |
| CP-SAT | Assigns jobs to slots and linearizes family transitions | The proof applies to costs scaled to seven decimal places |
| Greedy and local search | Constructs a sequence, then improves it with pair swaps | Can stop at a local optimum |
| Random sampling | Draws uniform permutations and keeps the cheapest | Quickly loses coverage as the instance grows |
| Permutation QAOA | Mixes feasible orders through adjacent swaps | Factorial state count, capped at eight jobs and benchmarked through six |

The QAOA controls separate the contribution of the initial state, the number of layers and the optimization objective. The default warm start puts 70% of the probability on the heuristic order. Use `--no-warm-start` for uniform amplitudes. Use `--alpha 1` for mean cost or a smaller fraction for CVaR.

## Optional API

```bash
python -m pip install -e ".[api]"
uvicorn hybrid_scheduler.api:app --host 0.0.0.0 --port 8000
```

The service exposes `GET /health`, `POST /solve/exact` and `POST /solve/heuristic`. Scenario analysis and permutation simulation run through the CLI.

## Further work

The current model assumes unit durations and a single machine. Extensions include release times, processing durations, machine eligibility, uncertain demand, and comparisons with simulated annealing and tabu search at matched evaluation budgets.

For a smaller quantum example, see [Constrained QAOA](https://github.com/MiladGhadimi/constrained-qaoa-comparison), which tests feasibility and optimal sampling with two different mixers.

## Author

**Milad Ghadimi**  
Optimization, Applied AI & Quantum Computing Engineer

[LinkedIn](https://www.linkedin.com/in/milad-ghadimi/) | [GitHub](https://github.com/MiladGhadimi) | [Google Scholar](https://scholar.google.com/citations?user=QH53hSAAAAAJ&hl=en)

## License

MIT
