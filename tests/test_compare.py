import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from hybrid_scheduler.benchmark import paired_comparison
from hybrid_scheduler.cli import main


class CompareTests(unittest.TestCase):
    def test_duplicate_results_fail_in_either_order_on_either_side(self):
        baseline = {"instance": "n6", "method": "greedy", "objective": 10}
        sample = {"instance": "n6", "method": "sampler", "objective": 8}
        for other in (12, 8):
            rows = [baseline, sample, dict(sample, objective=other)]
            for left, right in (("greedy", "sampler"), ("sampler", "greedy")):
                for order in (rows, rows[::-1]):
                    with self.assertRaisesRegex(ValueError, "Duplicate.*sampler.*n6"):
                        paired_comparison(order, left, right)

    def test_invalid_objectives_do_not_count_as_ties_or_wins(self):
        baseline = {"instance": "n6", "method": "greedy", "objective": 10}
        for value in ("NaN", "inf", "-inf", "", "invalid", None):
            sample = {"instance": "n6", "method": "sampler", "objective": value}
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "finite.*sampler.*n6"):
                paired_comparison([baseline, sample], "greedy", "sampler")

    def test_missing_pair_keys_are_reported(self):
        with self.assertRaisesRegex(ValueError, "Missing method"):
            paired_comparison([{"instance": "n6", "objective": 10}], "greedy", "sampler")
        with self.assertRaisesRegex(ValueError, "Missing instance.*greedy"):
            paired_comparison([{"method": "greedy", "objective": 10}], "greedy", "sampler")

    def test_only_shared_instances_and_requested_methods_affect_the_result(self):
        unrelated = {"instance": "n6", "method": "other", "objective": "NaN"}
        rows = [
            {"instance": "n6", "method": "greedy", "objective": "10"},
            {"instance": "n6", "method": "sampler", "objective": "10.0000000005"},
            {"instance": "n8", "method": "greedy", "objective": "15"},
            unrelated, unrelated,
        ]
        report = paired_comparison(rows, "greedy", "sampler")
        self.assertEqual(report["instances"], 1)
        self.assertEqual(report["identical"], 1)

    def test_cli_reports_bad_csv_without_a_comparison(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "overlap.csv"
            path.write_text(
                "instance,method,objective\nn6,greedy,10\nn6,sampler,12\nn6,sampler,8\n", encoding="utf-8"
            )
            args = ["hybrid-schedule", "compare", str(path), "greedy", "sampler"]
            with (
                patch("sys.argv", args),
                redirect_stdout(io.StringIO()) as output,
                redirect_stderr(io.StringIO()) as error,
                self.assertRaises(SystemExit) as exc,
            ):
                main()
        self.assertEqual(exc.exception.code, 2)
        self.assertEqual(output.getvalue(), "")
        self.assertRegex(error.getvalue(), "Duplicate.*sampler.*n6")
