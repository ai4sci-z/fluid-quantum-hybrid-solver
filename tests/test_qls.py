import unittest
import numpy as np
from scipy import sparse
from common.qls import QLSConfig,QuantumLinearSolver
from common.solvers import LinearSystem, solve


class SolverTests(unittest.TestCase):
    def test_named_backends_and_signed_amplitude(self):
        system = LinearSystem(np.diag([1.2, 1.]), np.array([-1.2, 2.]))
        for backend in ["vqls", "iterative_qls", "subspace_qls"]:
            result = solve(system, backend)
            self.assertTrue(result.metadata["quantum"])
            self.assertGreater(result.metadata["readout_calls"], 0)
            self.assertAlmostEqual(result.residual_history[-1], np.linalg.norm(system.b-system.A@result.x))
            if backend != "vqls":
                self.assertTrue(result.metadata["converged"])
                np.testing.assert_allclose(result.x, [-1., 2.], atol=1e-6)
            else:
                # Recovering magnitude/sign is part of the single-state solve.
                self.assertLess(np.linalg.norm(result.x-[-1.,2.]), .1)
        for backend in ["vqls", "iterative_qls", "subspace_qls"]:
            zero = solve(LinearSystem(sparse.eye(3), np.zeros(3)), backend)
            self.assertTrue(zero.metadata["converged"])
            self.assertEqual(zero.metadata["readout_calls"], 0)

    def test_configuration_rejects_invalid_budgets_and_tolerances(self):
        for overrides in [{"rtol": -1.}, {"atol": float("nan")},
                          {"shots": 1.5}, {"subspace": True}, {"learning_rate": 0}]:
            with self.assertRaises(ValueError):
                QuantumLinearSolver(QLSConfig(**overrides))

    def test_signed_nonsymmetric_known_solution(self):
        A=np.array([[2.,.5,0,0],[-.3,2,.4,0],[0,-.2,1.5,.2],[.1,0,0,1.]])
        expected=np.array([1.,-2.,.3,-.7])
        for mode in ["exact","shots","shadows"]:
            result=QuantumLinearSolver(QLSConfig(mode=mode,seed=8,rtol=1e-6)).solve(LinearSystem(A,A@expected))
            self.assertTrue(result.metadata["converged"])
            self.assertLess(np.linalg.norm(result.x-expected)/np.linalg.norm(expected),3e-6)
            for inner in result.metadata["inner"]:
                self.assertAlmostEqual(inner["predicted_residual"],inner["actual_residual"],places=11)
            if mode!="exact": self.assertGreater(result.metadata["measurement_totals"]["state_preparations"],0)

    def test_sparse_padding_and_zero_rhs(self):
        n=7; A=sparse.diags([np.full(n-1,-.3),np.full(n,2.),np.full(n-1,-.3)],[-1,0,1]).tocsr()
        expected=np.linspace(-1,1,n)
        solver=QuantumLinearSolver(QLSConfig(subspace=3,rtol=1e-7,seed=10))
        result=solver.solve(LinearSystem(A,A@expected))
        self.assertLess(np.linalg.norm(result.x-expected),2e-6)
        self.assertTrue(any(t["padded_dimension"]>t["original_dimension"] for t in result.metadata["training"]))
        zero=solver.solve(LinearSystem(A,np.zeros(n)))
        self.assertEqual(zero.metadata["readout_calls"],0)
        np.testing.assert_array_equal(zero.x,np.zeros(n))

    def test_refinement_monotone_and_budget_failure_reported(self):
        A=np.diag([1.,2.,3.,4.])+np.eye(4,k=1)*.2
        b=np.array([1.,-1.,.2,.3])
        solver=QuantumLinearSolver(QLSConfig(mode="shots",shots=128,seed=4,max_refinements=5))
        _,record=solver.iterative(A,b,rtol=1e-12)
        self.assertTrue(np.all(np.diff(record["residual_history"])<=1e-12))
        result=QuantumLinearSolver(QLSConfig(max_restarts=1,subspace=1,rtol=1e-14)).solve(LinearSystem(A,b))
        self.assertFalse(result.metadata["converged"])


if __name__=="__main__": unittest.main()
