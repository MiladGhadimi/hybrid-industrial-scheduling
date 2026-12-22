import io
import json
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from itertools import permutations
from pathlib import Path
from unittest.mock import patch

from hybrid_scheduler import SchedulingInstance, analyse_price_scenarios
from hybrid_scheduler.cli import main
from hybrid_scheduler.generator import generate_instance

ROOT = Path(__file__).resolve().parents[1]
INSTANCE = ROOT / "examples/sample_instance.json"
SCENARIOS = ROOT / "examples/price_scenarios.json"


class PriceScenarioTests(unittest.TestCase):
    def test_fixed_plan_and_foresight_match_exhaustive_search(self):
        instance = SchedulingInstance.load(INSTANCE)
        scenarios = json.loads(SCENARIOS.read_text(encoding="utf-8"))
        report = analyse_price_scenarios(instance, scenarios)
        orders = list(permutations(range(instance.size)))
        expected = [0.0] * len(orders)
        for scenario, row in zip(scenarios, report["scenarios"], strict=True):
            realized = replace(instance, energy_prices=tuple(scenario["energy_prices"]))
            costs = [realized.evaluate(order)["objective"] for order in orders]
            for i, cost in enumerate(costs):
                expected[i] += scenario["probability"] * cost
            self.assertAlmostEqual(row["perfect_foresight_cost"], min(costs))
            self.assertAlmostEqual(row["regret"], row["planned_cost"] - min(costs))

        optimum = orders[expected.index(min(expected))]
        self.assertEqual(report["planned_job_order"], [instance.jobs[j].id for j in optimum])
        self.assertAlmostEqual(report["planned_expected_cost"], min(expected))
        self.assertGreater(report["expected_savings"], 0)
        self.assertGreater(report["expected_value_of_perfect_information"], 0)
        self.assertAlmostEqual(
            report["expected_value_of_perfect_information"],
            sum(row["probability"] * row["regret"] for row in report["scenarios"]),
        )

    def test_single_price_curve_has_zero_regret_even_with_negative_prices(self):
        instance = replace(generate_instance(3), energy_prices=(-0.5, 0.1, 0.9))
        curve = {"name": "only", "probability": 1.0, "energy_prices": list(instance.energy_prices)}
        report = analyse_price_scenarios(instance, [curve])
        self.assertEqual(report["nominal_job_order"], report["planned_job_order"])
        self.assertEqual(report["expected_savings"], 0)
        self.assertEqual(report["expected_value_of_perfect_information"], 0)

    def test_rejects_malformed_distributions(self):
        instance = generate_instance(2)
        curve = {"name": "spot", "probability": 1, "energy_prices": [0.5, 0.7]}
        half = dict(curve, probability=0.5)
        for invalid in (
            [], [{}], [half], [half, half], [dict(curve, probability=True)],
            [dict(curve, probability=-1)], [dict(curve, probability=float("nan"))],
            [dict(curve, energy_prices=[1])], [dict(curve, energy_prices=[1, float("inf")])],
            [dict(curve, energy_prices=[0, "0.5"])],
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                analyse_price_scenarios(instance, invalid)

    def test_cli_reproduces_example(self):
        argv = ["hybrid-schedule", "scenarios", str(INSTANCE), str(SCENARIOS)]
        with patch("sys.argv", argv), redirect_stdout(io.StringIO()) as output:
            main()
        saved = ROOT / "results/price_scenarios.json"
        self.assertEqual(json.loads(output.getvalue()), json.loads(saved.read_text(encoding="utf-8")))
