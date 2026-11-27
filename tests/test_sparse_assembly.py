"""Direct sparse assembly preserves the previous finite-volume operators.

The small reference fixture was saved from the dense implementation before the
storage refactor. Its rectangular transport mesh exercises both face spacings.
"""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse

from common.problems import couette, cylinder, advection_diffusion
from experiments.run_study import build


COUETTE = dict(interior_points=7, height=1.7, viscosity=.13, dt=.017, wall_speed=.9)
CYLINDER = dict(radial_cells=3, angular_cells=8, radius=.8, outer_radius=3.1,
                freestream_speed=1.2)
TRANSPORT = dict(nx=5, ny=4, length=1.3, dt=.017, diffusivity=.023,
                 velocity_scale=.8, blob_width=.15, center_x=.31, center_y=.43)


class SparseAssemblyTests(unittest.TestCase):
    def test_original_discrete_operators_and_boundary_data(self):
        with np.load(Path(__file__).parent / 'data/discretization_reference.npz') as ref:
            for sparse_output in [False, True]:
                A, b, y = couette(COUETTE, sparse_output=sparse_output)
                np.testing.assert_array_equal(A.toarray() if sparse_output else A, ref['couette_A'])
                np.testing.assert_array_equal(b, ref['couette_b'])
                np.testing.assert_array_equal(y, ref['couette_y'])
                system, exact, r, theta = cylinder(CYLINDER, sparse_output=sparse_output)
                np.testing.assert_array_equal(system.A.toarray() if sparse_output else system.A,
                                              ref['cylinder_A'])
                for value, name in [(system.b, 'b'), (exact, 'ref'), (r, 'r'), (theta, 'theta')]:
                    np.testing.assert_array_equal(value, ref['cylinder_' + name])
                A, initial, x, y, divergence = advection_diffusion(TRANSPORT, sparse_output=sparse_output)
                np.testing.assert_array_equal(A.toarray() if sparse_output else A, ref['transport_A'])
                for value, name in [(initial, 'initial'), (x, 'x'), (y, 'y'), (divergence, 'divergence')]:
                    np.testing.assert_array_equal(value, ref['transport_' + name])

    def test_large_transport_sparse_path_and_conservation(self):
        config = {**TRANSPORT, 'nx': 64, 'ny': 64}
        # A production grid must not take the compatibility dense-output path.
        with patch.object(sparse.csr_matrix, 'toarray', side_effect=AssertionError('dense materialization')):
            A, forcing, initial, coordinates = build('advection_diffusion', config)
        self.assertTrue(sparse.isspmatrix_csr(A))
        self.assertLessEqual(A.nnz, 5 * 64**2)
        self.assertLess(A.data.nbytes + A.indices.nbytes + A.indptr.nbytes, 300_000)
        np.testing.assert_allclose(np.asarray(A.sum(axis=0)).ravel(), 1, atol=2e-13)
        np.testing.assert_allclose(A @ np.ones(64**2), 1, atol=2e-13)
        np.testing.assert_allclose(coordinates['velocity_divergence'], 0, atol=2e-13)
        off_diagonal = A - sparse.diags(A.diagonal())
        self.assertLessEqual(off_diagonal.max(), 0)
        self.assertTrue(np.all(initial > 0))
        np.testing.assert_array_equal(forcing, 0)

    def test_sparse_cylinder_energy_and_linear_storage(self):
        config = {**CYLINDER, 'radial_cells': 24, 'angular_cells': 48}
        with patch.object(sparse.csr_matrix, 'toarray', side_effect=AssertionError('dense materialization')):
            A, _, _, _ = build('cylinder', config)
        self.assertTrue(sparse.isspmatrix_csr(A))
        self.assertLessEqual(A.nnz, 5 * 24 * 48)
        self.assertEqual((A - A.T).nnz, 0)
        # Integral negative-Laplacian with nonempty Dirichlet boundary is SPD.
        for seed in range(3):
            v = np.random.default_rng(seed).normal(size=A.shape[0])
            self.assertGreater(float(v @ (A @ v)), 0)
        self.assertGreater(np.sum(A @ np.ones(A.shape[0])), 0)


if __name__ == '__main__':
    unittest.main()
