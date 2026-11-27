import unittest
import numpy as np
from common.quantum import statevector, density_matrix, readout_density, shadow_density, cnot


class QuantumTests(unittest.TestCase):
    def test_gate_order_and_norm(self):
        state = statevector(np.array([np.pi/2, 0, 0, 0]), 2)
        np.testing.assert_allclose(state, [1/np.sqrt(2), 0, 0, 1/np.sqrt(2)], atol=1e-14)
        np.testing.assert_allclose(cnot(2, 0, 1) @ np.array([0,0,1,0]), [0,0,0,1])
        for q in range(1, 5):
            theta = np.random.default_rng(q).normal(size=2*q)
            self.assertAlmostEqual(float(np.linalg.norm(statevector(theta, q))), 1)

    def test_parameter_shift_gradient(self):
        rng = np.random.default_rng(5)
        theta = rng.normal(size=6)
        B = rng.normal(size=(8,8))
        M = B.T@B
        def loss(t):
            s = statevector(t, 3)
            return float(np.real(s.conj() @ M @ s))
        for j in range(6):
            shift = np.zeros(6); shift[j] = np.pi/2
            analytic = (loss(theta+shift)-loss(theta-shift))/2
            shift[j] = 1e-5
            finite = (loss(theta+shift)-loss(theta-shift))/2e-5
            self.assertAlmostEqual(analytic, finite, places=7)

    def test_noise_trace_and_positivity(self):
        theta = np.arange(6)*.3
        state = statevector(theta, 3)
        np.testing.assert_allclose(density_matrix(theta, 3, 0), np.outer(state,state.conj()))
        for p in [.001,.1,1]:
            rho = density_matrix(theta, 3, p)
            self.assertAlmostEqual(float(np.trace(rho).real), 1)
            self.assertGreaterEqual(np.linalg.eigvalsh(rho).min(), -1e-14)

    def test_sign_recovery_counterexamples(self):
        for state in [np.array([1,2,-2,1])/np.sqrt(10), np.array([0,0,1,-1])/np.sqrt(2)]:
            rho = np.outer(state,state)
            for mode in ["shots","shadows"]:
                x, stats = readout_density(rho, mode, np.random.default_rng(12), 40000)
                error = min(np.linalg.norm(x-state), np.linalg.norm(x+state))
                self.assertLess(error,.025)
                self.assertGreater(stats["state_preparations"], 0)
                other,_ = readout_density(np.outer(-state,-state),mode,np.random.default_rng(12),40000)
                np.testing.assert_array_equal(x,other)

    def test_shadow_reconstructs_offdiagonals(self):
        state = np.array([1,2,-2,1])/np.sqrt(10)
        rho = np.outer(state,state).astype(complex)
        estimate,_ = shadow_density(rho,200000,np.random.default_rng(88))
        self.assertLess(np.linalg.norm(estimate-rho),.03)


if __name__ == "__main__":
    unittest.main()
