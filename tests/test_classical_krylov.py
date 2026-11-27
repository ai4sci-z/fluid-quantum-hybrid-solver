"""Check the classical control against known solutions and resource semantics."""
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse

from common.classical_krylov import ClassicalKrylovSolver, matched_gmres
from common.qls import QLSConfig
from common.solvers import LinearSystem


class ClassicalKrylovTests(unittest.TestCase):
    def test_nonsymmetric_known_solution_without_quantum_calls(self):
        n = 17
        A = sparse.diags([-0.4*np.ones(n-1), 2*np.ones(n), 0.7*np.ones(n-1)],
                         [-1, 0, 1], format="csr")
        truth = np.sin(np.arange(n))
        with patch.object(ClassicalKrylovSolver, "vqls", side_effect=AssertionError("quantum call")):
            result = matched_gmres(LinearSystem(A, A @ truth), subspace=3, rtol=1e-10)
        self.assertTrue(result.metadata["converged"])
        self.assertFalse(result.metadata["quantum"])
        self.assertEqual(result.metadata["vqls_calls"], 0)
        self.assertEqual(result.metadata["readout_calls"], 0)
        self.assertEqual(result.metadata["measurement_totals"]["state_preparations"], 0)
        np.testing.assert_allclose(result.x, truth, atol=1e-9)
        self.assertAlmostEqual(result.residual_history[-1], np.linalg.norm(A @ (truth-result.x)), places=13)
        for inner in result.metadata["inner"]:
            self.assertAlmostEqual(inner["predicted_residual"], inner["actual_residual"], places=13)

    def test_zero_rhs_and_exhausted_budget(self):
        A = sparse.diags(np.arange(1., 9.), format="csr")
        zero = matched_gmres(LinearSystem(A, np.zeros(8)))
        self.assertTrue(zero.metadata["converged"])
        self.assertEqual(zero.metadata["outer_iterations"], 0)
        result = ClassicalKrylovSolver(QLSConfig(subspace=1, max_restarts=1, rtol=1e-12)).solve(
            LinearSystem(A, np.ones(8)))
        self.assertFalse(result.metadata["converged"])
        self.assertEqual(result.metadata["stop"], "restart_budget")
        self.assertGreater(result.residual_history[-1], result.metadata["target"])


if __name__ == "__main__":
    unittest.main()
