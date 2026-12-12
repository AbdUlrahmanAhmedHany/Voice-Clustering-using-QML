"""Quantum feature map circuits, Qiskit statevector kernels, diagnostics, and test overlap evaluation."""

import hashlib
import pathlib
from itertools import product, combinations
import numpy as np
from joblib import Parallel, delayed
from qiskit import QuantumCircuit
from qiskit.circuit.library import unitary_overlap
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import Statevector, state_fidelity

from src.config import CACHE_VERSION, KERNEL_DIR
from src.features import to_angles


def feature_map(x, ent, reps=1):
    """Build an n-qubit RY feature map with optional CX entangling layers."""
    if ent not in ("none", "linear", "full"):
        raise ValueError(f"Unknown entanglement: {ent}")
    n = len(x)
    qc = QuantumCircuit(n)
    layers = reps + 1  # Data-encoding layers; reps entangling blocks sit between them
    for layer in range(layers):
        for i, v in enumerate(x):
            qc.ry(float(v) / layers, i)  # Total rotation per qubit stays x across reps
        if layer == layers - 1:
            break  # Skip entangler after the final layer (cancels in kernel overlaps)
        if ent == "linear":
            for i in range(n - 1):
                qc.cx(i, i + 1)
        elif ent == "full":
            for i in range(n):
                for j in range(i + 1, n):
                    qc.cx(i, j)
    return qc


def quantum_kernel(Z, scale, ent, reps, mode="global", bias=0.0, kernel_dir=KERNEL_DIR, use_cache=True):
    """Compute (or load cached) exact Statevector fidelity matrix."""
    Z = np.ascontiguousarray(Z, dtype=np.float64)

    if use_cache:
        key = hashlib.sha256(
            CACHE_VERSION.encode()
            + repr((Z.shape, scale, ent, reps, mode, bias)).encode()
            + Z.tobytes()
        ).hexdigest()
        cache_dir = pathlib.Path(kernel_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"{key}.npy"
        if cache_path.exists():
            return np.load(cache_path)

    angles = to_angles(Z, mode=mode, scale=scale, bias=bias)
    states = np.asarray([Statevector.from_instruction(feature_map(x, ent, reps)).data for x in angles])
    K = np.abs(states.conj() @ states.T) ** 2

    if use_cache:
        np.save(cache_path, K)
    return K


def quantum_cross_kernel(Z_eval, Z_train, scale, ent, reps, mode="global", bias=0.0, kernel_dir=KERNEL_DIR, use_cache=True):
    """Compute (or load cached) exact Statevector cross-fidelity matrix between Z_eval and Z_train."""
    Z_eval = np.ascontiguousarray(Z_eval, dtype=np.float64)
    Z_train = np.ascontiguousarray(Z_train, dtype=np.float64)

    if use_cache:
        key = hashlib.sha256(
            (CACHE_VERSION + "-cross").encode()
            + repr((Z_eval.shape, Z_train.shape, scale, ent, reps, mode, bias)).encode()
            + Z_eval.tobytes() + Z_train.tobytes()
        ).hexdigest()
        cache_dir = pathlib.Path(kernel_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"{key}.npy"
        if cache_path.exists():
            return np.load(cache_path)

    # Fit angle bounds strictly on Z_train so validation/test points do not leak range info
    angles_eval = to_angles(Z_eval, mode=mode, scale=scale, bias=bias, fit_reference=Z_train)
    angles_train = to_angles(Z_train, mode=mode, scale=scale, bias=bias)
    states_eval = np.asarray([Statevector.from_instruction(feature_map(x, ent, reps)).data for x in angles_eval])
    states_train = np.asarray([Statevector.from_instruction(feature_map(x, ent, reps)).data for x in angles_train])
    K = np.abs(states_eval.conj() @ states_train.T) ** 2

    if use_cache:
        np.save(cache_path, K)
    return K


def kernel_diagnostics(K, n_top=3):
    """Summarize off-diagonal similarities and top kernel eigenvalues."""
    off = K[np.triu_indices_from(K, k=1)]  # Upper triangle excludes unit diagonal and duplicates
    eig = np.sort(np.linalg.eigvalsh(K))[::-1]
    return {"off_mean": off.mean(), "off_std": off.std(),
            **{f"eig{i + 1}": eig[i] for i in range(n_top)}}


def _eval_overlap_chunk(pairs, angles_a, angles_b, ent, reps, shots, seed):
    """Evaluate a batch of unitary_overlap circuits using StatevectorSampler."""
    sampler = StatevectorSampler(seed=seed)  # Per-worker sampler avoids shared state across processes
    circs_a = [feature_map(a, ent, reps) for a in angles_a]
    circs_b = [feature_map(b, ent, reps) for b in angles_b]
    zero_bits = "0" * circs_a[0].num_qubits

    # Build U_i^dagger U_j overlap circuits and measure all qubits
    overlaps = []
    for i, j in pairs:
        qc = unitary_overlap(circs_a[i], circs_b[j])
        qc.measure_all()
        overlaps.append(qc)

    res = sampler.run(overlaps, shots=shots).result()
    # Fidelity is the empirical probability of measuring |0...0>
    return [(i, j, pub.data.meas.get_counts().get(zero_bits, 0) / shots)
            for (i, j), pub in zip(pairs, res)]


def chunk_list(items, chunk_size=2000):
    """Split a sequence into fixed-size chunks for parallel dispatch."""
    return [items[k:k + chunk_size] for k in range(0, len(items), chunk_size)]


def compute_or_load_test_kernels(train_angles, test_angles, mode, scale, bias, ent, reps,
                                 shots=4096, seed=0, n_jobs=10, kernel_dir=KERNEL_DIR):
    """Build or load cached train-train and test-train kernels via unitary_overlap + StatevectorSampler."""
    n_tr, n_te = len(train_angles), len(test_angles)
    cache_dir = pathlib.Path(kernel_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    test_cache_key = hashlib.sha256(
        (CACHE_VERSION + "-test-sampler").encode()
        + repr((train_angles.shape, test_angles.shape, mode, scale, bias, ent, reps, shots, seed)).encode()
        + train_angles.tobytes()
        + test_angles.tobytes()
    ).hexdigest()
    train_k_path = cache_dir / f"{test_cache_key}_train.npy"
    cross_k_path = cache_dir / f"{test_cache_key}_cross.npy"

    if train_k_path.exists() and cross_k_path.exists():
        print(f"Loaded cached test kernels from {cache_dir}/")
        return np.load(train_k_path), np.load(cross_k_path)

    # Symmetric train-train kernel (upper triangle only)
    tr_pairs = list(combinations(range(n_tr), 2))
    tr_results = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(_eval_overlap_chunk)(chunk, train_angles, train_angles, ent, reps, shots, seed + idx)
        for idx, chunk in enumerate(chunk_list(tr_pairs, 2000))
    )
    train_k = np.eye(n_tr, dtype=np.float64)
    for chunk_out in tr_results:
        for i, j, fid in chunk_out:
            train_k[i, j] = train_k[j, i] = fid

    # Rectangular test-train cross-kernel
    cross_pairs = list(product(range(n_te), range(n_tr)))
    cross_results = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(_eval_overlap_chunk)(chunk, test_angles, train_angles, ent, reps, shots, seed + 1000 + idx)
        for idx, chunk in enumerate(chunk_list(cross_pairs, 2000))
    )
    cross_k = np.zeros((n_te, n_tr), dtype=np.float64)
    for chunk_out in cross_results:
        for i, j, fid in chunk_out:
            cross_k[i, j] = fid

    np.save(train_k_path, train_k)
    np.save(cross_k_path, cross_k)
    print(f"Saved test kernels to {train_k_path.name} and {cross_k_path.name}")
    return train_k, cross_k