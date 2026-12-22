"""Discover and dispatch one of the methods in the default benchmark."""

from __future__ import annotations

from math import isfinite

from .benchmark import QAOA_ARMS
from .exact import solve_exact
from .heuristic import solve_heuristic, solve_random_sampling
from .model import ScheduleResult, SchedulingInstance
from .qaoa import MAX_QAOA_SIZE, solve_qaoa

try:
    from .cpsat import solve_cpsat
except ImportError:  # The cpsat extra is optional.
    solve_cpsat = None


def _qaoa_name(depth: int, alpha: float, warm: bool) -> str:
    prefix = "warm" if warm else "cold"
    suffix = f"_cvar{alpha:g}" if alpha < 1 else ""
    return f"{prefix}_start_permutation_qaoa_p{depth}{suffix}"


_QAOA_METHODS = {_qaoa_name(*arm): arm for arm in QAOA_ARMS}


def available_methods(size: int) -> tuple[str, ...]:
    """List runnable method names for this job count, independent of calibration data.

    Install the cpsat extra to include OR-Tools. The simulator supports up to
    eight jobs, though the default benchmark records timings only through six.
    """
    if type(size) is not int or size < 2:
        raise ValueError("size must be an integer of at least two")
    methods = []
    if size <= 20:
        methods.append("exact_dp")
    if solve_cpsat is not None:
        methods.append("cpsat")
    methods.extend(("greedy_local_search", "random_sampling"))
    if size <= MAX_QAOA_SIZE:
        methods.extend(_QAOA_METHODS)
    return tuple(methods)


def solve_method(
    instance: SchedulingInstance,
    method: str,
    *,
    seed: int = 0,
    time_limit_seconds: float | None = None,
) -> ScheduleResult:
    """Run one named benchmark configuration without evaluating other methods.

    The remaining time is a cooperative hint for CP-SAT's internal search,
    capped at 30 seconds. Setup, validation and the other solvers can overrun.
    Callers with an end-to-end deadline must time and check the returned result.
    CP-SAT raises RuntimeError if it stops without a feasible incumbent.
    """
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    if time_limit_seconds is not None and (
        isinstance(time_limit_seconds, bool)
        or not isinstance(time_limit_seconds, (float, int))
        or not isfinite(time_limit_seconds)
        or time_limit_seconds <= 0
    ):
        raise ValueError("time_limit_seconds must be finite and positive")
    if method == "cpsat" and solve_cpsat is None:
        raise ImportError('CP-SAT requires OR-Tools. Install with pip install -e ".[cpsat]"')
    if method not in available_methods(instance.size):
        raise ValueError(f"Unknown or unavailable method {method!r} for {instance.size} jobs")

    if method == "exact_dp":
        return solve_exact(instance)
    if method == "cpsat":
        limit = 30.0 if time_limit_seconds is None else min(30.0, time_limit_seconds)
        return solve_cpsat(instance, max_seconds=limit)
    if method == "greedy_local_search":
        return solve_heuristic(instance)
    if method == "random_sampling":
        return solve_random_sampling(instance, shots=128, seed=seed, analyse_distribution=instance.size <= 6)
    depth, alpha, warm = _QAOA_METHODS[method]
    return solve_qaoa(
        instance, depth=depth, alpha=alpha, warm_start=warm, seed=seed, maxiter=28, shots=128
    )
