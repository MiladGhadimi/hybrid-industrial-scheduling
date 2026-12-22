"""Portfolio method names and settings must stay compatible with the benchmark."""

import csv
import unittest
from pathlib import Path
from unittest.mock import patch

from hybrid_scheduler import portfolio
from hybrid_scheduler.generator import generate_instance
from hybrid_scheduler.portfolio import available_methods, solve_method


class PortfolioTests(unittest.TestCase):
    def test_published_methods_and_small_instance(self):
        path = Path(__file__).resolve().parents[1] / "results" / "benchmark.csv"
        with path.open(encoding="utf-8", newline="") as file:
            rows = {r["method"]: r for r in csv.DictReader(file) if r["size"] == "4" and r["seed"] == "11"}
        if portfolio.solve_cpsat is None:
            rows.pop("cpsat")
        self.assertCountEqual(available_methods(4), rows.keys())
        instance = generate_instance(4, 11)
        for method, row in rows.items():
            with self.subTest(method=method):
                if "permutation_qaoa" in method and row["depth"] != "0":
                    with patch.object(portfolio, "solve_qaoa") as simulate:
                        solve_method(instance, method, seed=11)
                    simulate.assert_called_once_with(
                        instance, depth=int(row["depth"]), alpha=float(row["alpha"]),
                        warm_start=row["warm_start"] == "True", seed=11, maxiter=28, shots=128,
                    )
                else:
                    result = solve_method(instance, method, seed=11)
                    self.assertEqual(result.method, method)
                    self.assertAlmostEqual(result.objective, float(row["objective"]))
                    self.assertAlmostEqual(instance.evaluate(result.order)["objective"], result.objective)

    def test_size_limits_apply_before_execution(self):
        name = "warm_start_permutation_qaoa_p0"
        self.assertIn(name, available_methods(8))
        self.assertNotIn(name, available_methods(9))
        self.assertIn("exact_dp", available_methods(20))
        self.assertNotIn("exact_dp", available_methods(21))
        for size, method in ((9, name), (21, "exact_dp"), (3, "unknown")):
            with self.assertRaises(ValueError):
                solve_method(generate_instance(size), method)
        sample = solve_method(generate_instance(7), "random_sampling")
        self.assertEqual(sample.metadata["shots"], 128)
        self.assertNotIn("success_probability", sample.metadata)

    def test_optional_cpsat_and_time_limit(self):
        instance = generate_instance(4)
        with patch.object(portfolio, "solve_cpsat", None):
            self.assertNotIn("cpsat", available_methods(4))
            with self.assertRaises(ImportError):
                solve_method(instance, "cpsat")
        for requested, capped in ((None, 30.0), (0.25, 0.25), (55.0, 30.0)):
            with patch.object(portfolio, "solve_cpsat") as solve:
                solve_method(instance, "cpsat", time_limit_seconds=requested)
                solve.assert_called_once_with(instance, max_seconds=capped)

    def test_rejects_bad_inputs(self):
        instance = generate_instance(3)
        for size in (1, 3.5, True):
            with self.assertRaises(ValueError):
                available_methods(size)
        for limit in (0, -1.0, float("inf"), float("nan"), True, "4"):
            with self.assertRaises(ValueError):
                solve_method(instance, "exact_dp", time_limit_seconds=limit)
        for seed in (-1, 2**32, 0.5, True):
            with self.assertRaises(ValueError):
                solve_method(instance, "random_sampling", seed=seed)
