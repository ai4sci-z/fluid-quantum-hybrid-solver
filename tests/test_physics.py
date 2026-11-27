"""Physical postprocessing checks against exact limits and integral balances."""
import unittest
import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import spsolve
from common.physics_validation import couette_diagnostics, cylinder_fields
from common.problems import advection_diffusion, couette_reference, cylinder
from experiments.collect_metrics import exact_couette_wall_shear, transport_diagnostics


class PhysicsDiagnosticsTests(unittest.TestCase):
    def test_wall_shear_steady_limit_and_transient_derivative(self):
        config = dict(height=1.7, viscosity=.13, wall_speed=.8)
        y = np.arange(1, 33)*config["height"]/33
        steady = config["wall_speed"]*y/config["height"]
        shear = couette_diagnostics(config, steady)
        expected = config["viscosity"]*config["wall_speed"]/config["height"]
        self.assertAlmostEqual(shear["lower_wall_shear"], expected, places=13)
        self.assertAlmostEqual(shear["upper_wall_shear"], expected, places=13)
        np.testing.assert_allclose(exact_couette_wall_shear(config, 1000), expected, atol=1e-14)
        t, h = .3, 1e-4
        points = np.array([0., h, 2*h, config["height"]-2*h,
                           config["height"]-h, config["height"]])
        u = couette_reference(points, t, config)
        difference = config["viscosity"]*np.array([
            (-3*u[0]+4*u[1]-u[2])/(2*h),
            (3*u[-1]-4*u[-2]+u[-3])/(2*h)])
        np.testing.assert_allclose(difference, exact_couette_wall_shear(config, t), atol=3e-8)

    def test_cylinder_velocity_and_pressure_recover_analytic_limit(self):
        metrics = []
        for nr, nt in [(8, 24), (16, 48)]:
            config = dict(radial_cells=nr, angular_cells=nt, radius=1.,
                          outer_radius=4., freestream_speed=1.5)
            _, exact, _, _ = cylinder(config)
            fields, values = cylinder_fields(config, exact)
            metrics.append(values)
            # Analytic stagnation and side pressure distribution is dimensionless.
            np.testing.assert_allclose(fields["cp_analytic"],
                                       1-4*np.sin(fields["theta"])**2, atol=1e-14)
        self.assertLess(metrics[1]["weighted_velocity_error"], metrics[0]["weighted_velocity_error"]*.6)
        self.assertLess(metrics[1]["surface_cp_rms_error"], metrics[0]["surface_cp_rms_error"]*.6)

    def test_transport_integral_balance_and_maximum_principle(self):
        config = dict(nx=7, ny=9, length=1.3, dt=.03, diffusivity=.02,
                      velocity_scale=1.2, blob_width=.15, center_x=.3, center_y=.4)
        A, initial, _, _, _ = advection_diffusion(config)
        states = [initial]
        for _ in range(6):
            states.append(spsolve(csc_matrix(A), states[-1]))
        metrics = transport_diagnostics(config, np.array(states))
        self.assertLess(metrics["relative_mass_drift"], 2e-14)
        self.assertGreaterEqual(metrics["minimum_over_all_times"], 0.)
        self.assertLess(metrics["maximum_maximum_increment"], 0.)
        self.assertGreater(metrics["minimum_minimum_increment"], 0.)
        self.assertLess(metrics["maximum_variance_increment"], 0.)


if __name__ == "__main__":
    unittest.main()
