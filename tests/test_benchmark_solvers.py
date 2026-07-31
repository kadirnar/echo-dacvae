"""Formatting tests for the solver-duration comparison."""

import unittest

from vyvotts.benchmark_solvers import _markdown_table
from vyvotts.configuration import SOLVERS


class SolverBenchmarkTest(unittest.TestCase):
    def test_table_contains_every_solver(self):
        result = {
            "configuration": {"num_steps": 16},
            "solvers": {
                solver: {
                    "summary": {
                        "ttft": {"median_s": 0.1},
                        "ttfa": {"median_s": 1.0, "p95_s": 1.1},
                    },
                    "median_rtf": 0.5,
                    "quality": {"word_error_rate": 0.0, "passed": True},
                }
                for solver in SOLVERS
            },
        }

        table = _markdown_table(result)

        for solver in SOLVERS:
            self.assertIn(f"| {solver} |", table)
        self.assertIn("| WER | Meaningful |", table)


if __name__ == "__main__":
    unittest.main()
