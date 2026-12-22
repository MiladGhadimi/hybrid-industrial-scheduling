"""Plan a fixed production sequence before electricity prices are known."""

from __future__ import annotations

from dataclasses import replace
from functools import cache
from math import fsum, isclose, isfinite
from typing import TypedDict

from .exact import solve_exact
from .model import ScheduleResult, SchedulingInstance


class PriceScenario(TypedDict):
    name: str
    probability: float
    energy_prices: list[float]


def _finite(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def _validate(scenarios: list[PriceScenario], size: int) -> None:
    if not isinstance(scenarios, list) or not scenarios:
        raise ValueError("Provide a non-empty JSON array of price scenarios.")
    names = set()
    for i, scenario in enumerate(scenarios):
        if not isinstance(scenario, dict) or set(scenario) != {"name", "probability", "energy_prices"}:
            raise ValueError(f"Scenario {i} requires exactly name, probability and energy_prices.")
        name = scenario["name"]
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("Scenario names must be non-empty and unique.")
        names.add(name)
        probability = scenario["probability"]
        if not _finite(probability) or not 0 < probability <= 1:
            raise ValueError(f"{name} requires a probability in (0, 1].")
        prices = scenario["energy_prices"]
        if not isinstance(prices, list) or len(prices) != size or not all(_finite(p) for p in prices):
            raise ValueError(f"{name} requires {size} finite energy prices, one per slot.")
    if not isclose(fsum(s["probability"] for s in scenarios), 1.0, rel_tol=1e-12):
        raise ValueError("Scenario probabilities must sum to 1.")


def analyse_price_scenarios(instance: SchedulingInstance, scenarios: list[PriceScenario]) -> dict:
    """Compare nominal and expected-cost plans under the same distribution of prices.

    For a fixed schedule the cost is affine in the slot prices. Solving once at
    their weighted mean therefore minimizes expected cost over all fixed orders.
    Separate per-scenario optima measure the value of advance price information.
    """
    _validate(scenarios, instance.size)
    expected_prices = tuple(
        fsum(s["probability"] * s["energy_prices"][t] for s in scenarios)
        for t in range(instance.size)
    )

    @cache
    def optimum(prices: tuple[float, ...]) -> ScheduleResult:
        return solve_exact(replace(instance, energy_prices=prices))

    nominal = optimum(tuple(instance.energy_prices))
    planned = optimum(expected_prices)
    rows = []
    for scenario in scenarios:
        prices = tuple(scenario["energy_prices"])
        realized = replace(instance, energy_prices=prices)
        planned_cost = realized.evaluate(planned.order)["objective"]
        lower_bound = optimum(prices).objective
        rows.append({
            "name": scenario["name"],
            "probability": scenario["probability"],
            "nominal_cost": realized.evaluate(nominal.order)["objective"],
            "planned_cost": planned_cost,
            "perfect_foresight_cost": lower_bound,
            "regret": planned_cost - lower_bound,
        })

    def expected(field: str) -> float:
        return fsum(row["probability"] * row[field] for row in rows)

    nominal_cost = expected("nominal_cost")
    planned_cost = expected("planned_cost")
    foresight_cost = expected("perfect_foresight_cost")
    # Round only the final report, after every optimization and expectation.
    for row in rows:
        for field in ("nominal_cost", "planned_cost", "perfect_foresight_cost", "regret"):
            row[field] = round(row[field], 12)
    return {
        "instance": instance.name,
        "expected_prices": [round(p, 12) for p in expected_prices],
        "nominal_job_order": [instance.jobs[j].id for j in nominal.order],
        "planned_job_order": [instance.jobs[j].id for j in planned.order],
        "nominal_expected_cost": round(nominal_cost, 12),
        "planned_expected_cost": round(planned_cost, 12),
        "expected_savings": round(nominal_cost - planned_cost, 12),
        "expected_perfect_foresight_cost": round(foresight_cost, 12),
        "expected_value_of_perfect_information": round(planned_cost - foresight_cost, 12),
        "scenarios": rows,
    }
