"""Paper-inspired VQLS, residual refinement, and restarted Arnoldi/QR.

No inverse, direct solve, or classical optimizer solution is used to produce a
quantum correction. Dense classical QR only generates the subspace problem.
"""

from dataclasses import asdict, dataclass
import math

import numpy as np
from scipy import sparse

from .quantum import readout
from .solvers import LinearSystem, SolveResult


@dataclass
class QLSConfig:
    mode: str = "exact"
    shots: int = 4096
    noise: float = 0.0
    seed: int = 20261118
    subspace: int = 4
    rtol: float = 1e-7
    atol: float = 1e-12
    max_restarts: int = 250
    inner_rtol: float = 0.025
    max_refinements: int = 12
    training_steps: int = 100
    initial_samples: int = 4
    learning_rate: float = 1.0
    direction_tolerance: float = 0.015


class QuantumLinearSolver:
    def __init__(self, config=None):
        self.config = config or QLSConfig()
        c = self.config
        if c.mode not in {"exact", "shots", "shadows"}:
            raise ValueError("mode must be exact, shots or shadows")
        if c.mode == "exact" and c.noise:
            raise ValueError("exact readout has no mixed-state direction")
        if not np.isfinite(c.noise) or not 0 <= c.noise <= 1 or c.shots < 1:
            raise ValueError("invalid noise probability or shots")
        budgets = (c.shots, c.subspace, c.training_steps, c.initial_samples,
                   c.max_refinements, c.max_restarts)
        if any(isinstance(value, bool) or not isinstance(value, (int, np.integer))
               or value < 1 for value in budgets):
            raise ValueError("budgets must be positive integers")
        tolerances = (c.rtol, c.atol, c.inner_rtol, c.direction_tolerance)
        if any(not np.isfinite(value) or value < 0 for value in tolerances):
            raise ValueError("tolerances must be finite and nonnegative")
        if not np.isfinite(c.learning_rate) or c.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        self.rng = np.random.default_rng(c.seed)
        self.readout_records = []
        self.training_records = []

    def _direction(self, theta, q):
        direction, stats = readout(theta, q, self.config.mode, self.rng,
                                   shots=self.config.shots, noise=self.config.noise)
        self.readout_records.append(stats)
        return direction

    def vqls(self, A, b):
        """Return normalized approximate correction and its training record."""
        A, b = np.asarray(A, float), np.asarray(b, float)
        n = len(b)
        if np.linalg.norm(b) == 0:
            return np.zeros(n), {"stop": "zero_rhs", "loss_history": []}
        q = max(1, int(math.ceil(math.log2(n))))
        padded = 2**q
        # Auxiliary identity block stays comparable to the normalized matrix.
        scale = float(np.linalg.norm(A, 2))
        if scale == 0:
            raise ValueError("zero matrix with nonzero rhs")
        B = np.eye(padded)
        B[:n, :n] = A / scale
        target = np.zeros(padded)
        target[:n] = b / np.linalg.norm(b)
        M = B.T @ (np.eye(padded) - np.outer(target, target)) @ B
        def evaluate(theta):
            direction = self._direction(theta, q)
            loss = max(0.0, float(direction @ M @ direction))
            image_norm = float(np.linalg.norm(B @ direction)**2)
            ratio = math.sqrt(loss / image_norm) if image_norm > 0 else 1.0
            return loss, ratio, direction

        start = len(self.readout_records)
        candidates = []
        for _ in range(self.config.initial_samples):
            theta = self.rng.uniform(0, 2*np.pi, 2*q)
            candidates.append((theta, evaluate(theta)))
        theta, (loss, ratio, direction) = min(candidates, key=lambda item: item[1][0])
        history, ratios = [loss], [ratio]
        stop = "training_budget"
        for _ in range(self.config.training_steps):
            if ratio <= self.config.direction_tolerance:
                stop = "direction_tolerance"
                break
            # Raw loss is kept for paper comparison, but never alone proves convergence.
            # For ideal pure states this is the exact parameter-shift rule.
            # Finite-count amplitude/sign reconstruction makes it a biased,
            # stochastic estimate; no unbiased-gradient claim is made.
            grad = np.zeros(theta.size)
            for j in range(theta.size):
                shift = np.zeros(theta.size)
                shift[j] = np.pi/2
                grad[j] = (evaluate(theta + shift)[0] - evaluate(theta - shift)[0])/2
            if np.linalg.norm(grad) < 1e-12:
                stop = "small_gradient"
                break
            candidate_theta = theta - self.config.learning_rate * grad
            new_loss, new_ratio, new_direction = evaluate(candidate_theta)
            if new_loss > loss:
                # Paper Alg.4 keeps the previous state when a step raises the loss.
                stop = "loss_increased"
                break
            theta, loss, ratio, direction = candidate_theta, new_loss, new_ratio, new_direction
            history.append(loss)
            ratios.append(ratio)
        # A fresh final measurement avoids reusing the luckiest noisy loss sample.
        direction = self._direction(theta, q)
        out = direction[:n]
        norm = np.linalg.norm(out)
        if norm > 0:
            out = out/norm
        record = {"qubits": q, "original_dimension": n, "padded_dimension": padded,
                  "matrix_scale": scale, "loss_history": history,
                  "direction_residual_history": ratios, "theta": theta.tolist(),
                  "stop": stop, "readout_calls": len(self.readout_records)-start}
        self.training_records.append(record)
        return out, record

    def iterative(self, A, b, rtol=None):
        """Residual correction with signed optimal amplitude, Eq.(8)-(10)."""
        A, b = np.asarray(A, float), np.asarray(b, float)
        x = np.zeros_like(b)
        r = b.copy()
        normb = float(np.linalg.norm(b))
        target = max(self.config.atol, normb*(rtol if rtol is not None else self.config.inner_rtol))
        history, alphas = [normb], []
        training_start = len(self.training_records)
        stop = "refinement_budget"
        for _ in range(self.config.max_refinements):
            if np.linalg.norm(r) <= target:
                stop = "residual_tolerance"
                break
            direction, _ = self.vqls(A, r)
            z = A @ direction
            denominator = float(z @ z)
            if denominator <= np.finfo(float).tiny:
                stop = "zero_direction"
                break
            alpha = float(r @ z / denominator)
            x += alpha * direction
            r = b - A @ x
            alphas.append(alpha)
            history.append(float(np.linalg.norm(r)))
        if np.linalg.norm(r) <= target:
            stop = "residual_tolerance"
        return x, {"residual_history": history, "alpha": alphas, "stop": stop,
                   "target": target, "converged": bool(np.linalg.norm(r) <= target),
                   "vqls_start": training_start, "vqls_end": len(self.training_records)}

    def solve(self, system):
        """Classical Arnoldi/QR with actual iterative VQLS triangular solves."""
        self.readout_records, self.training_records = [], []
        A, b = system.A, system.b
        n = len(b)
        x, residual = np.zeros(n), b.copy()
        normb = float(np.linalg.norm(b))
        target = max(self.config.atol, self.config.rtol*normb)
        history, inner_records = [normb], []
        stop = "restart_budget"
        for restart in range(self.config.max_restarts):
            beta = float(np.linalg.norm(residual))
            if beta <= target:
                stop = "residual_tolerance"
                break
            m = min(self.config.subspace, n)
            V = np.zeros((n, m+1))
            H = np.zeros((m+1, m))
            V[:, 0] = residual / beta
            k = m
            for j in range(m):
                w = A @ V[:, j]
                original_norm = float(np.linalg.norm(w))
                # Two-pass modified Gram-Schmidt keeps the residual identity reliable.
                for _ in range(2):
                    for i in range(j+1):
                        coefficient = float(V[:, i] @ w)
                        H[i, j] += coefficient
                        w -= coefficient * V[:, i]
                H[j+1, j] = np.linalg.norm(w)
                if H[j+1, j] <= 1e-13*max(original_norm, np.finfo(float).tiny):
                    k = j+1
                    break
                V[:, j+1] = w / H[j+1, j]
            Q, Rbar = np.linalg.qr(H[:k+1, :k], mode="complete")
            g = Q.T @ np.eye(k+1)[:, 0] * beta
            R = Rbar[:k, :]
            y, inner = self.iterative(R, g[:k])
            candidate = x + V[:, :k] @ y
            new_residual = b - A @ candidate
            achieved = float(np.linalg.norm(new_residual))
            predicted = float(np.sqrt(np.linalg.norm(g[:k]-R@y)**2 + g[k]**2))
            inner.update(restart=restart, subspace_dimension=k, predicted_residual=predicted,
                         actual_residual=achieved, triangular_condition=float(np.linalg.cond(R)),
                         qr_tail=float(abs(g[k])))
            inner_records.append(inner)
            if achieved > beta * (1+1e-10):
                stop = "inexact_correction_increased_residual"
                break
            x, residual = candidate, new_residual
            history.append(achieved)
            if achieved <= target:
                stop = "residual_tolerance"
                break
            if len(history) >= 8 and history[-1] >= history[-7]*(1-1e-8):
                stop = "stagnation"
                break
        measurement_totals = {}
        for item in self.readout_records:
            for key, value in item.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    measurement_totals[key] = measurement_totals.get(key, 0) + value
        metadata = {
            "quantum": True, "simulator": "NumPy gate-level circuit simulator",
            "config": asdict(self.config), "converged": bool(np.linalg.norm(residual) <= target),
            "stop": stop, "target": target, "outer_iterations": len(inner_records),
            "vqls_calls": len(self.training_records), "readout_calls": len(self.readout_records),
            "measurement_totals": measurement_totals,
            "inner": inner_records, "training": self.training_records,
            "readout_description": {
                "exact": "ideal statevector",
                "shots": "computational probabilities and separately measured pair coherence",
                "shadows": "computational probabilities and corrected local-Pauli classical shadows",
            }[self.config.mode],
        }
        return SolveResult(x, f"subspace_iterative_vqls_{self.config.mode}", history, metadata)


def solve_exact(system):
    return QuantumLinearSolver().solve(system)


def solve_direct(system, method="iterative_qls", config=None):
    """Small-system VQLS controls, without an Arnoldi/QR outer iteration.

    A single VQLS state gives a direction only, so its signed least-squares
    amplitude is recovered before returning a solution. Failure to attain the
    requested residual is reported in metadata, never replaced by a direct
    classical solution. Sparse inputs are materialized only for this small
    dense quantum-system path; use ``subspace_qls`` for larger systems.
    """
    if method not in {"vqls", "iterative_qls"}:
        raise ValueError("direct method must be vqls or iterative_qls")
    solver = QuantumLinearSolver(config)
    A = system.A.toarray() if sparse.issparse(system.A) else system.A
    b = system.b
    normb = float(np.linalg.norm(b))
    target = max(solver.config.atol, solver.config.rtol * normb)
    if method == "iterative_qls":
        x, refinement = solver.iterative(A, b, rtol=solver.config.rtol)
        history = refinement["residual_history"]
        stop = refinement["stop"]
    else:
        direction, training = solver.vqls(A, b)
        image = A @ direction
        denominator = float(image @ image)
        alpha = float(b @ image / denominator) if denominator > np.finfo(float).tiny else 0.0
        x = alpha * direction
        history = [normb, float(np.linalg.norm(b - A @ x))]
        stop = "residual_tolerance" if history[-1] <= target else "single_vqls"
        refinement = {"alpha": [alpha], "training": training}
    totals = {}
    for record in solver.readout_records:
        for key, value in record.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                totals[key] = totals.get(key, 0) + value
    metadata = {
        "quantum": True, "simulator": "NumPy gate-level circuit simulator",
        "config": asdict(solver.config), "target": target,
        "converged": bool(history[-1] <= target), "stop": stop,
        "vqls_calls": len(solver.training_records),
        "readout_calls": len(solver.readout_records), "measurement_totals": totals,
        "training": solver.training_records, "refinement": refinement,
    }
    return SolveResult(x, f"{method}_{solver.config.mode}", history, metadata)
