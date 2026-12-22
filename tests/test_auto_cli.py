"""Integration with installed policies without requiring a real provider."""

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from hybrid_scheduler.cli import main
from hybrid_scheduler.model import SchedulingInstance

INSTANCE = str(Path(__file__).resolve().parents[1] / "examples/sample_instance.json")
LIMITS = ("--time-ms", "12.5", "--budget", "0.015")


def entry(name):
    point = Mock()
    point.name = name
    point.load.return_value.return_value = {"selected": "exact_dp"}
    return point


def invoke(*args):
    with patch("sys.argv", ["hybrid-schedule", *args]), redirect_stdout(io.StringIO()) as output:
        main()
    return json.loads(output.getvalue())


class AutoCliTests(unittest.TestCase):
    def setUp(self):
        self.provider = entry("local")
        self.discover = self.enterContext(patch("hybrid_scheduler.cli.metadata.entry_points"))
        self.discover.return_value = [self.provider]

    def assert_error(self, message, *args):
        with redirect_stderr(io.StringIO()) as error, self.assertRaises(SystemExit) as exc:
            invoke("auto", INSTANCE, *args)
        self.assertEqual(exc.exception.code, 2)
        self.assertIn(message, error.getvalue())

    def test_only_provider_receives_seconds_and_defaults(self):
        self.assertEqual(invoke("auto", INSTANCE, *LIMITS), {"selected": "exact_dp"})
        self.discover.assert_called_once_with(group="hybrid_scheduler.policies")
        self.provider.load.return_value.assert_called_once_with(
            SchedulingInstance.load(INSTANCE), time_limit_seconds=0.0125,
            budget=0.015, seed=0, dry_run=False,
        )

    def test_explicit_provider_and_zero_limits(self):
        alternate = entry("other")
        self.discover.return_value.append(alternate)
        invoke("auto", INSTANCE, "--time-ms", "0", "--budget", "0",
               "--policy", "other", "--seed", "34", "--dry-run")
        self.provider.load.assert_not_called()
        alternate.load.return_value.assert_called_once_with(
            SchedulingInstance.load(INSTANCE), time_limit_seconds=0, budget=0, seed=34, dry_run=True,
        )

    def test_missing_unknown_or_ambiguous_policy_does_not_import_providers(self):
        self.discover.return_value = []
        self.assert_error("No policy installed", *LIMITS)
        alternate = entry("other")
        self.discover.return_value = [self.provider, alternate]
        self.assert_error("--policy", *LIMITS)
        self.assert_error("Unknown policy", *LIMITS, "--policy", "absent")
        alternate.name = "local"
        self.assert_error("Multiple providers", *LIMITS, "--policy", "local")
        self.provider.load.assert_not_called()
        alternate.load.assert_not_called()

    def test_invalid_limits_block_discovery(self):
        self.assert_error("--budget", "--time-ms", "1")
        self.assert_error("--time-ms", "--budget", "1")
        for value in ("nan", "inf", "-1"):
            for flag in ("--budget", "--time-ms"):
                self.assert_error("finite non-negative", *LIMITS, flag, value)
        self.discover.assert_not_called()

    def test_other_commands_skip_policy_discovery(self):
        self.assertEqual(invoke("solve", INSTANCE, "--method", "exact")["method"], "exact_dp")
        self.discover.assert_not_called()

    def test_policy_must_return_a_finite_json_object(self):
        self.provider.load.return_value.return_value = ["not a dict"]
        self.assert_error("JSON object", *LIMITS)
        self.provider.load.return_value.return_value = {"objective": float("nan")}
        self.assert_error("JSON", *LIMITS)
