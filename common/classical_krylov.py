"""Classical control with exactly the production Arnoldi/QR/restart outer loop.

Only the projected triangular solve is replaced. This is a mechanism control,
not an optimized classical performance baseline.
"""

import numpy as np

from .qls import QLSConfig, QuantumLinearSolver


class ClassicalKrylovSolver(QuantumLinearSolver):
    """Solve each projected system classically while keeping the same outer loop."""

    def iterative(self, A, b, rtol=None):
        x = np.linalg.solve(A, b)
        normb = float(np.linalg.norm(b))
        residual = float(np.linalg.norm(b - A @ x))
        target = max(self.config.atol, self.config.inner_rtol * normb)
        return x, {
            "residual_history": [normb, residual], "alpha": [],
            "stop": "classical_projected_solve", "target": target,
            "converged": residual <= target,
            "vqls_start": 0, "vqls_end": 0,
        }

    def solve(self, system):
        result = super().solve(system)
        result.backend = "classical_matched_restarted_gmres"
        result.metadata.update(
            quantum=False,
            simulator=None,
            inner_backend="numpy.linalg.solve",
            readout_description="not applicable: classical projected solve",
            measurement_totals={"state_preparations": 0},
            comparison_scope="same Arnoldi, two-pass orthogonalization, QR and restart; exact projected solve",
        )
        return result


def matched_gmres(system, *, subspace=4, rtol=1e-6, atol=1e-12, max_restarts=250):
    """Convenient classical control with explicit stopping criteria."""
    config = QLSConfig(subspace=subspace, rtol=rtol, atol=atol,
                       max_restarts=max_restarts)
    return ClassicalKrylovSolver(config).solve(system)
