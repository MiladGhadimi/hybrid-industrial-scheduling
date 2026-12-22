"""Cross-check the published benchmark without re-running all optimizers."""

import csv
import json
import unittest
from itertools import permutations
from pathlib import Path
from statistics import mean

from hybrid_scheduler.benchmark import summarize
from hybrid_scheduler.generator import generate_instance
from hybrid_scheduler.heuristic import solve_random_sampling

RESULTS = Path(__file__).resolve().parents[1] / "results"


class PublishedResultsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (RESULTS / "benchmark.csv").open(newline="", encoding="utf-8") as file:
            cls.rows = list(csv.DictReader(file))

    def test_summary_is_generated_from_csv(self):
        saved = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summarize(self.rows), saved)
        self.assertEqual(saved["instances"], 24)
        self.assertEqual(len(saved["common_scope_instances"]), 9)
        self.assertEqual(saved["full_scope"]["random_sampling"]["distribution_runs"], 9)

    def test_reported_optima_against_reference(self):
        reference = {
            r["instance"]: float(r["objective"]) for r in self.rows if r["method"] == "exact_dp"
        }
        self.assertEqual(len(reference), 24)
        self.assertEqual(len({(r["instance"], r["method"]) for r in self.rows}), len(self.rows))
        for row in self.rows:
            with self.subTest(instance=row["instance"], method=row["method"]):
                cost = float(row["objective"])
                best = reference[row["instance"]]
                self.assertGreaterEqual(cost, best)
                self.assertEqual(row["optimal"] == "True", cost == best)
                self.assertAlmostEqual(float(row["gap_percent"]), 100 * (cost - best) / best, places=4)
                if row["method"] in {"exact_dp", "cpsat"}:
                    self.assertEqual(row["proved_optimal"], "True")
                    self.assertEqual(cost, best)
                else:
                    self.assertEqual(row["proved_optimal"], "")
                if row["method"] == "random_sampling" or "permutation_qaoa" in row["method"]:
                    self.assertEqual(row["shots"], "128")
                    has_distribution = int(row["size"]) <= 6
                    self.assertEqual(bool(row["success_probability"]), has_distribution)
                    self.assertEqual(bool(row["expected_objective"]), has_distribution)

    def test_uniform_expectation_is_a_single_draw(self):
        instance = generate_instance(4, 11)
        costs = [instance.evaluate(order)["objective"] for order in permutations(range(4))]
        stats = solve_random_sampling(instance, shots=128, seed=11, analyse_distribution=True).metadata
        self.assertAlmostEqual(stats["expected_objective"], mean(costs))
        self.assertGreater(stats["expected_objective"], stats["expected_best_of_shots_objective"])
