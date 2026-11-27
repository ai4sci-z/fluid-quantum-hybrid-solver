"""验证边界条件、解析解收敛及守恒性，而非量子算法性能。"""

import unittest

import numpy as np

from common.problems import advection_diffusion, couette, couette_reference, cylinder
from common.runner import experiment
from common.solvers import LinearSystem, solve


class BaselineTests(unittest.TestCase):
    def test_couette_linear_steady_profile(self):
        c = dict(interior_points=15, height=2, viscosity=0.2, dt=0.02, wall_speed=1.3)
        A, boundary, y = couette(c)
        steady = c["wall_speed"] * y / c["height"]
        np.testing.assert_allclose(A @ steady, steady + boundary, atol=1e-13)
        np.linalg.cholesky(A)

    def test_couette_refinement_against_continuous_solution(self):
        errors = []
        for n, dt in [(15, 0.01), (31, 0.0025)]:
            c = dict(case="couette", interior_points=n, height=1, viscosity=0.1,
                     dt=dt, steps=round(0.2 / dt), wall_speed=1)
            _, metrics, _ = experiment(c)
            errors.append(metrics["final_relative_error_vs_analytic"])
        self.assertLess(errors[1], errors[0] * 0.5)

    def test_cylinder_boundary_and_refinement(self):
        errors = []
        for nr, nt in [(6, 12), (12, 24)]:
            c = dict(radius=1, outer_radius=4, radial_cells=nr, angular_cells=nt, freestream_speed=1)
            system, reference, _, _ = cylinder(c)
            np.testing.assert_allclose(system.A, system.A.T, atol=1e-13)
            np.linalg.cholesky(system.A)
            result = solve(system)
            self.assertLess(np.linalg.norm(system.A @ result.x - system.b) / np.linalg.norm(system.b), 1e-12)
            errors.append(np.linalg.norm(result.x - reference) / np.linalg.norm(reference))
        self.assertLess(errors[1], errors[0] * 0.5)

    def transport_config(self):
        return dict(case="advection_diffusion", nx=8, ny=6, length=1, dt=0.02, steps=10,
                    diffusivity=0.02, velocity_scale=1, blob_width=0.12, center_x=0.3, center_y=0.4)

    def test_transport_conservation_and_constant_state(self):
        c = self.transport_config()
        A, _, _, _, divergence = advection_diffusion(c)
        np.testing.assert_allclose(divergence, 0, atol=1e-13)
        np.testing.assert_allclose(A.sum(axis=0), 1, atol=1e-13)
        np.testing.assert_allclose(A @ np.ones(A.shape[0]), 1, atol=1e-13)
        _, metrics, _ = experiment(c)
        self.assertLess(metrics["relative_mass_drift"], 1e-12)
        self.assertGreaterEqual(metrics["minimum_concentration"], -1e-14)
        self.assertLessEqual(metrics["max_variance_increment"], 1e-14)

    def test_diffusion_fourier_mode(self):
        c = self.transport_config()
        c["velocity_scale"] = 0
        A, _, x, y, _ = advection_diffusion(c)
        X, Y = np.meshgrid(x, y)
        mode = np.cos(2 * np.pi * X) * np.cos(2 * np.pi * Y)
        eigenvalue = -4 * (np.sin(np.pi / c["nx"])**2 * c["nx"]**2
                          + np.sin(np.pi / c["ny"])**2 * c["ny"]**2)
        expected = mode.ravel() / (1 - c["dt"] * c["diffusivity"] * eigenvalue)
        np.testing.assert_allclose(np.linalg.solve(A, mode.ravel()), expected, atol=1e-13)

    def test_unknown_solver_is_explicit(self):
        system = LinearSystem(np.eye(4), np.ones(4))
        with self.assertRaises(ValueError):
            solve(system, "unknown_backend")

    def test_zero_rhs_and_complex_input(self):
        system = LinearSystem(np.eye(4), np.zeros(4))
        np.testing.assert_array_equal(solve(system).x, np.zeros(4))
        with self.assertRaises(ValueError):
            LinearSystem(np.eye(2, dtype=complex), np.ones(2))


if __name__ == "__main__":
    unittest.main()
