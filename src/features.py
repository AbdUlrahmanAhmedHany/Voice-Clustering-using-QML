"""Utterance feature extraction, standardization, PCA, and angle mapping."""

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


def summarize(blocks):
    """Summarize each utterance as 25 features: 12 cepstral means, 12 stds, and frame count."""
    return np.array([
        np.concatenate([np.asarray(b).mean(0), np.asarray(b).std(0), [len(b)]])
        for b in blocks
    ])


def make_features(X, n_max=None):
    """Standardize features and fit PCA; returns (Xs, Z, pca, scaler)."""
    scaler = StandardScaler().fit(X)  # Fit only on training data to avoid leakage
    Xs = scaler.transform(X)
    pca = PCA(n_max).fit(Xs)          # n_max=None keeps all 25 orthogonal components
    return Xs, pca.transform(Xs), pca, scaler


def to_angles(Z, mode="global", scale=1.0, bias=0.0, fit_reference=None):
    """Map PCA scores to qubit rotation angles in [0, pi * scale] + bias."""
    fit_reference = Z if fit_reference is None else fit_reference
    Z0 = Z - fit_reference.min(axis=0)  # Shift by training minima
    span = np.ptp(fit_reference, axis=0)  # Scale by training column ranges
    if mode == "global":
        Z0 = Z0 * (np.pi / span.max())    # Shared factor preserves relative component variances
    elif mode == "column":
        Z0 = Z0 * (np.pi / span)          # Per-column factor maps each component to [0, pi]
    else:
        raise ValueError(f"Unknown scaling mode: {mode}")
    return Z0 * scale + bias              # Apply scale and constant angle offset (radians)