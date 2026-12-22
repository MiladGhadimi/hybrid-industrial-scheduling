# Methodology

## 1. Scope

This benchmark studies a single-machine production-sequencing layer. Every job must appear exactly once. The model captures slot-dependent lateness and electricity costs plus sequence-dependent setup costs between product families.

The scope is intentionally narrower than a job-shop scheduling system. Machine eligibility, maintenance windows, workforce constraints, and stochastic processing times are left for extensions so that the exact, heuristic, and quantum formulations remain independently auditable.

## 2. Objective

Let `J={0,...,n-1}` be the jobs and let `pi` be a permutation. Job `pi[t]` occupies slot `t`. Each job has due slot `d_j`, priority `q_j`, energy demand `e_j`, and family `f_j`. Each slot has price `p_t`, while `s(a,b)` is the changeover cost from family `a` to `b`.

Slots are unit length. There is no processing-time term, and jobs carry no duration field: a
duration that does not enter the objective would suggest the model captures something it does not.
Sequence-dependent durations are a named roadmap item, not a silent omission.

```text
C(pi) = sum_t [lambda_L q_pi[t] max(0, t-d_pi[t])
                 + lambda_E e_pi[t] p_t]
        + sum_(t=0)^(n-2) lambda_C s(f_pi[t], f_pi[t+1]).
```

The default weights are `lambda_L=1.0`, `lambda_E=0.35`, and `lambda_C=0.7`. They are stored in every instance and can be changed without modifying solver code.

### 2a. A fixed sequence under uncertain electricity prices

Run the six-job example with the following command.

```bash
hybrid-schedule scenarios examples/sample_instance.json examples/price_scenarios.json
```

The [scenario file](../examples/price_scenarios.json) is a JSON array. Each entry supplies a
unique `name`, a positive `probability`, and a list of finite `energy_prices` in slot order.
Negative prices are allowed. The probabilities must sum to one. The instance's original prices
define the nominal plan and only enter the expectation if included in the scenario file.

The planner commits to one sequence before prices are known. With scenario probabilities
$q_s$ and prices $p_{s,t}$, the expected price at slot $t$ is
$\bar p_t = \sum_s q_s p_{s,t}$. Since lateness and setup costs are fixed for a given sequence
and its energy cost is linear in prices, every sequence satisfies

$$
\sum_s q_s C(\pi, p_s) = C(\pi, \bar p).
$$

Solving the exact DP at the expected prices therefore minimizes expected total cost over
fixed sequences. The [report](../results/price_scenarios.json) evaluates both the nominal and
planned orders against every scenario. It also solves each scenario independently to find the
minimum cost under perfect foresight. Subtracting that minimum from the planned cost gives the
scenario regret. The probability-weighted mean regret is the **expected value of perfect
information**. It bounds how much knowing future prices could help in this model.

In the example, the planned sequence saves 0.37905 cost units in the early spike and costs
0.0206745 and 0.024675 more in the standard and late-spike cases. Weighting those changes gives
an expected saving of 0.118629 units. Knowing prices before choosing the order would save a
further 0.0140385 units on average. These values depend on the synthetic inputs and the chosen
weights. A different probability distribution can change which sequence is best.

The planner runs exact DP once per distinct price vector, including the nominal and expected
vectors. It inherits the solver's exponential cost and 20-job cap. It assumes fixed demand,
one machine and no rescheduling. It optimizes the mean cost, so individual scenarios can worsen.

## 3. Exact baseline

For subset `S` and final job `j in S`, define `D[S,j]` as the cheapest sequence containing exactly the jobs in `S` and ending in `j`. The slot of `j` is `|S|-1`.

```text
D[{j},j] = placement(j,0)
D[S,j] = placement(j,|S|-1)
         + min_(i in S\{j}) [D[S\{j},i] + transition(i,j)].
```

Backpointers recover the optimal permutation. Complexity is `O(n^2 2^n)` time and `O(n 2^n)` memory.

## 3b. CP-SAT baseline

The CP-SAT model independently checks the exact dynamic program. It uses assignment variables `x[j][t]`, one `ExactlyOne` per job and per slot, and family indicators
`in_family[a][t]` that linearise the sequence-dependent changeover term through one Boolean per
(a, b, t) triple. CP-SAT uses integer coefficients scaled by $10^7$. Generated instances
combine two decimals for energy demand, three for slot prices and two for the energy weight.
Seven decimal places retain the full product. For inputs with more precision, CP-SAT certifies
optimality for the rounded model. The reported schedule is rescored at the original precision.

CP-SAT proves optimality on all 24 benchmark instances and agrees with the dynamic program on every
one. Because the two solvers share only the `SchedulingInstance` cost primitives and not their
search, that agreement is meaningful evidence that the objective is implemented consistently.

## 4. Classical heuristic

The construction phase chooses the next job using slot placement cost, transition cost from the current last job, and an urgency correction. A deterministic tie-break makes runs reproducible. Pair-swap local search then accepts the best improving exchange until reaching a local optimum.

The implementation favours transparency over highly tuned metaheuristics. It provides a credible fast baseline while keeping the decision process easy to inspect.

## 5. Constraint-preserving QAOA

The feasible computational basis contains the `n!` job permutations, not all binary strings of a one-hot encoding. The cost Hamiltonian is diagonal in this basis. The mixer is the adjacency matrix of the graph connecting permutations that differ by one adjacent swap.

Because every mixer edge connects two permutations, the state remains feasible. This avoids selecting a penalty coefficient for one-hot constraints.

The warm-start state places probability 0.7 on the schedule returned by greedy local search and spreads probability 0.3 uniformly across its adjacent-swap neighbours. A `--no-warm-start` variant uses the uniform superposition instead, which is what isolates the circuit's contribution from the classical hint's. For depth `p`, alternating cost and mixer evolutions are applied:

```text
|psi(gamma,beta)> = product_l exp(-i beta_l H_M) exp(-i gamma_l H_C) |psi_0>.
```

At `p=0` no evolution is applied and the reported distribution is `|psi_0>` itself. This arm is run
in the benchmark deliberately: it is the baseline that separates "the circuit helped" from "the
warm start was already good".

SciPy's sparse `expm_multiply` applies the mixer evolution without forming a dense matrix exponential.

### 5b. Choice of merit function

Differential evolution optimises CVaR at level `alpha`, the mean cost of the cheapest `alpha` tail
of the measured distribution. `alpha = 1` recovers the plain expectation used in v0.1.0.

Expectation is a poor choice for this warm-start configuration on these instances. If `|psi_0>`
already places most of its mass on a
near-optimal permutation, then any mixing redistributes probability toward the bulk of the
spectrum, which is worse on average. The expectation therefore *increases* under mixing, and the
optimiser's best move is `beta -> 0`: the variational problem is minimised by not running the
circuit. Measured `beta` values on the benchmark instances were 0.023, 0.000 (exactly at the
boundary), 0.138 and 0.013, and the arm returned its own warm-start schedule on 9 of 9 instances.

CVaR at small `alpha` is insensitive to the bulk and rewards any mass placed on excellent
permutations, so it does not penalise mixing. Measured `beta` values under CVaR are an order of
magnitude larger (0.49-1.04).

This is an observation about the merit function on these instances. It is not a proof that
expectation-based warm-start QAOA cannot help in general, and no claim of quantum speedup follows
from any arm here.

### 5c. Readout

The reported schedule is the **best of K measured samples**, which is how a sampler is used in
practice. v0.1.0 reported the single most probable permutation (argmax); that readout is retained
in the `argmax_*` columns because it is not merely a weaker choice but an actively misleading one
here. A distribution that spreads mass onto the optimum scores well on best-of-K and badly on
argmax, so the CVaR arms register 0.00% mean gap under best-of-shots and 11-40% under argmax. The
argmax readout cannot observe the improvement it is meant to measure.

For the same reason, success probability is informative but not sufficient as a standalone
quality score. In these runs it decreases (0.553 -> 0.369 -> 0.146) while the expected best-of-128
result improves, because concentration and optimum-finding are different things. For a run with single-shot
success probability $p_i$, the probability of at least one optimum in $K$ independent shots is
$1-(1-p_i)^K$. Compute this quantity per instance and then average it. Applying the formula to
the mean single-shot probability overstates the result when instances have different success
probabilities.

A best-of-K readout also needs its own control, or the shot budget does the work and the sampler
takes the credit. The benchmark therefore includes a uniform random sampler at the same budget.
With 128 shots this baseline solves n=4 with very high probability (24 feasible permutations) and
has an exact expected 4.75% mean gap with a 60.5% probability of returning an optimum across the
nine common-scope instances, while
collapsing to 47.8% mean gap over the full n=4-16 range.

## 6. Metrics

The [summary](../results/summary.json) reports `full_scope` over the instances each method
ran and `common_scope` over the intersection. Use the latter to compare methods.
`paired_comparison` counts objective wins, losses and ties on shared instances. Two different
orders can tie in cost.

The [raw results](../results/benchmark.csv) distinguish the following quantities.

- `objective` is the cost of the returned schedule. For a sampler this is the best of K draws.
- `optimal` records agreement with exact DP within a tolerance of 0.0000001 percentage points.
  `proved_optimal` records a solver certificate from exact DP or CP-SAT.
- `gap_percent` is 100 times the cost difference divided by the absolute reference value,
  with a denominator floor of 1e-12.
- `expected_objective` is the mean cost of a **single** draw. `expected_best_of_shots_objective`
  is the mean minimum of K independent draws.
- `success_probability` sums probability over every optimal permutation.
  `probability_optimum_with_shots` measures the chance of hitting any optimum in K draws.
  Blank cells indicate unavailable or inapplicable quantities. `distribution_runs` counts
  how many instances supplied distribution statistics.
- `runtime_seconds` measures elapsed time and includes any exact distribution analysis.

Benchmark CSV files retain seven decimal places for costs so that paired comparisons preserve
the precision of the generated objective. Gaps and optimality flags are computed before CSV
rounding. The benchmark limits both exact sampling-distribution analysis and the permutation
simulator to eight jobs, since both enumerate all orders. Ordinary random sampling still uses
only the requested number of draws on larger instances.

## 7. Reproducibility

Instances use deterministic local random generators. The QAOA optimizer receives the same seed as the corresponding instance. Benchmark rows preserve size, seed, method, objective decomposition, runtime, gap, success probability, and expected objective.

Correctness tests verify:

- generated-instance reproducibility and exact replay of the example scenario report;
- fixed-order expected costs and perfect-foresight costs against all 720 six-job permutations;
- agreement between the scaled CP-SAT bound and the original cost on a seven-decimal fixture;
- preservation of exact objective ties after round-tripping benchmark CSV files;
- permutation validation and cost decomposition;
- exact-DP agreement with brute force for n = 4, 5, 6 across two seeds, including that the
  returned order achieves the reported objective;
- heuristic feasibility and consistency with the exact lower bound;
- QAOA feasibility and probability metadata bounds;
- mixer Hermiticity (`max|M - M^dagger| = 0`) and connectivity of the permutation graph;
- norm preservation of the mixer evolution, so that the renormalisation in `probabilities()` is
  numerical hygiene rather than a patch over a non-unitary step;
- CVaR reducing exactly to the expectation at `alpha = 1`, and monotonicity in `alpha`;
- `p=0` reproducing the warm-start distribution with zero optimizer evaluations;
- backward-compatible loading of v0.1.0 instances carrying the removed `processing_time` field;
- the two reporting guards: that `common_scope` excludes instances a method skipped, and that
  `paired_comparison` detects a method identical to its baseline.

## 8. Interpretation and limitations

The benchmark does not establish quantum advantage, and nothing in it should be read as evidence
toward one. Concretely:

- Every quantum arm runs at n <= 6, where enumerating all `n!` permutations costs about 3 ms and
  yields the exact optimum. The quantum arms are strictly dominated by brute force at the sizes at
  which they run, and by CP-SAT everywhere.
- `solve_qaoa` itself enumerates all `n!` permutation costs, because reporting success probability
  requires knowing the optimum. Its reported runtime is optimiser overhead on top of an
  already-solved problem and is not a solve time. No runtime here supports a scaling claim.
- The CVaR arms reaching 9/9 optimal is a statement about a 9-instance, n <= 6 sample under a
  128-shot readout. It shows that the v0.1.0 result was limited by the merit function and the
  readout rather than by the formulation. It does not show that the approach scales, and the
  cold-start arms (2.145% mean gap at p=3) indicate that most of the warm arms' performance comes
  from the classical schedule they start from.
- Statevector simulation assumes noiseless evolution and exact expectation values. A device
  implementing this mixer would need a Cayley-graph walk on `S_n`; no resource estimate is offered
  and none should be inferred.

Warm-start QAOA depends on a classical schedule and its results should be interpreted as hybrid
refinement evidence at small scale.

The synthetic instances are controlled experiments, not customer data. Industrial deployment would require calibration of weights and setup matrices, additional operational constraints, larger classical solvers, uncertainty handling, and validation with domain experts.
