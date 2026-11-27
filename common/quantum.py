"""Gate-level simulator and count-only real-state readout.

Qubit 0 is the most significant bit. Finite-shot routines use only sampled
computational probabilities and measured coherences to construct directions.
"""

from functools import lru_cache
from itertools import product
import numpy as np

I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]], complex)
Z = np.diag([1, -1]).astype(complex)


@lru_cache(None)
def wire_operator(q, wire, name):
    local = {"X": X, "Y": Y, "Z": Z}[name]
    result = np.array([[1.0]], complex)
    for i in range(q):
        result = np.kron(result, local if i == wire else I)
    return result


def rotation(q, wire, theta):
    c, s = np.cos(theta/2), np.sin(theta/2)
    local = np.array([[c, -s], [s, c]], complex)
    result = np.array([[1.0]], complex)
    for i in range(q):
        result = np.kron(result, local if i == wire else I)
    return result


@lru_cache(None)
def cnot(q, control, target):
    indices = np.arange(2**q)
    out = indices.copy()
    mask = ((indices >> (q-1-control)) & 1) != 0
    out[mask] ^= 1 << (q-1-target)
    gate = np.zeros((2**q, 2**q), complex)
    gate[out, indices] = 1
    return gate


def gates(theta, q):
    if q < 1 or np.shape(theta) != (2*q,):
        raise ValueError("Fig.B13 ansatz requires 2*q angles and q>=1")
    for i in range(q):
        yield rotation(q, i, theta[i]), (i,)
    for i in range(q-1):
        yield cnot(q, i, i+1), (i, i+1)
    for i in range(q):
        yield rotation(q, i, theta[q+i]), (i,)


def statevector(theta, q):
    state = np.zeros(2**q, complex)
    state[0] = 1
    for gate, _ in gates(theta, q):
        state = gate @ state
    return state


def density_matrix(theta, q, noise=0.0):
    if not 0 <= noise <= 1:
        raise ValueError("noise is total Pauli error probability in [0,1]")
    if noise == 0:
        state = statevector(theta, q)
        return np.outer(state, state.conj())
    rho = np.zeros((2**q, 2**q), complex)
    rho[0, 0] = 1
    for gate, wires in gates(theta, q):
        rho = gate @ rho @ gate.conj().T
        for wire in wires:
            errors = sum(wire_operator(q, wire, name) @ rho @ wire_operator(q, wire, name)
                         for name in ("X", "Y", "Z"))
            rho = (1-noise)*rho + (noise/3)*errors
    return rho


def probabilities(values):
    p = np.maximum(np.real(values), 0)
    return p / p.sum()


def pair_expectation_sample(rho, i, j, shots, rng):
    """Measure Oij with eigenvalues +1,-1,0; eigenbasis outcomes only."""
    mass = float(np.real(rho[i, i] + rho[j, j]))
    coherence = float(2*np.real(rho[i, j]))
    p = probabilities([(mass+coherence)/2, (mass-coherence)/2, 1-mass])
    counts = rng.multinomial(shots, p)
    return float((counts[0]-counts[1])/shots)


@lru_cache(None)
def shadow_settings(q):
    """Local Pauli measurement bases and inverse-channel snapshot operators."""
    bases = [
        np.array([[1, 1], [1, -1]], complex)/np.sqrt(2),
        np.array([[1, 1], [1j, -1j]], complex)/np.sqrt(2),
        I,
    ]
    output = []
    for selection in product(range(3), repeat=q):
        U = np.array([[1]], complex)
        for a in selection:
            U = np.kron(U, bases[a])
        snapshots = []
        for outcome in range(2**q):
            snapshot = np.array([[1]], complex)
            for wire, a in enumerate(selection):
                bit = (outcome >> (q-1-wire)) & 1
                ket = bases[a][:, bit]
                snapshot = np.kron(snapshot, 3*np.outer(ket, ket.conj())-I)
            snapshots.append(snapshot)
        output.append((U, np.array(snapshots)))
    return output


def shadow_density(rho, shots, rng):
    q = int(np.log2(len(rho)))
    settings = shadow_settings(q)
    allocation = rng.multinomial(shots, np.full(len(settings), 1/len(settings)))
    estimate = np.zeros_like(rho, dtype=complex)
    occupied = 0
    for count, (U, snapshots) in zip(allocation, settings):
        if count == 0:
            continue
        occupied += 1
        p = probabilities(np.diag(U.conj().T @ rho @ U))
        counts = rng.multinomial(int(count), p)
        estimate += np.einsum("i,ijk->jk", counts, snapshots)
    return estimate/shots, occupied


def readout_density(rho, mode, rng, shots=4096):
    """Return real direction reconstructed without inspecting amplitude signs."""
    if mode not in {"shots", "shadows"} or shots < 1:
        raise ValueError("finite readout needs shots or shadows and shots>=1")
    counts = rng.multinomial(shots, probabilities(np.diag(rho)))
    probability = counts/shots
    support = np.flatnonzero(counts)
    anchor = int(np.argmax(counts))
    signs = np.ones(len(rho))
    stats = {"state_preparations": int(shots), "measurement_settings": 1,
             "probability_shots": int(shots), "coherence_shots": 0,
             "zero_coherence_estimates": 0}
    if mode == "shadows":
        estimate, settings = shadow_density(rho, shots, rng)
        stats["state_preparations"] += shots
        stats["coherence_shots"] += shots
        stats["measurement_settings"] += settings
    for index in support:
        if index == anchor:
            continue
        if mode == "shots":
            value = pair_expectation_sample(rho, anchor, int(index), shots, rng)
            stats["state_preparations"] += shots
            stats["coherence_shots"] += shots
            stats["measurement_settings"] += 1
        else:
            value = float(2*np.real(estimate[anchor, index]))
        if value == 0:
            stats["zero_coherence_estimates"] += 1
        signs[index] = 1 if value >= 0 else -1
    return signs*np.sqrt(probability), stats


def readout(theta, q, mode, rng, shots=4096, noise=0.0):
    if mode == "exact":
        if noise:
            raise ValueError("exact statevector cannot read a noisy mixed state")
        return np.real(statevector(theta, q)), {
            "state_preparations": 0, "measurement_settings": 0,
            "probability_shots": 0, "coherence_shots": 0,
            "ideal_state_evaluations": 1}
    rho = density_matrix(theta, q, noise)
    return readout_density(rho, mode, rng, shots)
