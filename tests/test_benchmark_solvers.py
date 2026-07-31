"""Formatting tests for the solver-duration comparison."""

import unittest

from vyvotts.benchmark_solvers import _markdown_table, compare_solvers
from vyvotts.configuration import SOLVER_NFE_PER_STEP, SOLVERS


class SolverBenchmarkTest(unittest.TestCase):
    def test_table_contains_every_solver(self):
        result = {
            "configuration": {"num_steps": 16, "measured_runs": 3},
            "solvers": {
                solver: {
                    "num_steps": 16,
                    "nfe": 16,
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
        self.assertIn("| NFE |", table)
        self.assertIn("| WER | Meaningful |", table)

    def test_nfe_costs_cover_every_solver(self):
        self.assertEqual(set(SOLVER_NFE_PER_STEP), set(SOLVERS))
        self.assertEqual(SOLVER_NFE_PER_STEP["euler"], 1)
        self.assertEqual(SOLVER_NFE_PER_STEP["midpoint"], 2)
        self.assertEqual(SOLVER_NFE_PER_STEP["heun"], 2)
        self.assertEqual(SOLVER_NFE_PER_STEP["rk4"], 4)

    def test_nfe_budget_must_be_unambiguous_and_evenly_divisible(self):
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            compare_solvers(num_steps=16, nfe_budget=16)
        with self.assertRaisesRegex(ValueError, "divide evenly"):
            compare_solvers(nfe_budget=3)


if __name__ == "__main__":
    unittest.main()
