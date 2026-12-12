"""Cross-validation, held-out test evaluation, bootstrap, and cluster-alignment metrics."""

from itertools import product
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import KernelPCA
from sklearn.metrics import adjusted_rand_score as ari, f1_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold

from src.config import BIASES, ENTANGLEMENTS, KPCA_DIMS, N_CLUSTERS, N_SEEDS, REPS, SCALES, SEED
from src.features import make_features, to_angles
from src.quantum import compute_or_load_test_kernels, kernel_diagnostics, quantum_cross_kernel, quantum_kernel


def matched_f1(y_true, y_pred, n_clusters):
    """Match arbitrary cluster IDs to true labels via Hungarian assignment, then compute macro-F1."""
    # Rows are true speaker IDs, columns are cluster IDs; Hungarian matching maximizes overlap
    C = confusion_matrix(y_true, y_pred, labels=np.arange(n_clusters))
    r, c = linear_sum_assignment(-C)
    mapping = dict(zip(c, r))
    return f1_score(y_true, [mapping[p] for p in y_pred], average="macro")


def evaluate_classical(X, y, sizes, n_clusters, n_seeds, n_folds=5, seed0=0):
    """Evaluate classical K-means across PCA and full features using stratified CV."""
    y0 = y - y.min()
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed0)

    fold_sets = []
    # Fit scaler and PCA strictly inside each training fold to prevent leakage
    for tr_idx, va_idx in skf.split(X, y):
        Xs_tr, Z_tr, pca_fold, scaler_fold = make_features(X[tr_idx])
        Xs_va = scaler_fold.transform(X[va_idx])
        Z_va = pca_fold.transform(Xs_va)
        sets_tr = {**{f"PCA{n}": Z_tr[:, :n] for n in sizes}, "full": Xs_tr}
        sets_va = {**{f"PCA{n}": Z_va[:, :n] for n in sizes}, "full": Xs_va}
        fold_sets.append((sets_tr, sets_va, y[tr_idx], y0[tr_idx], y[va_idx], y0[va_idx]))

    feature_names = [f"PCA{n}" for n in sizes] + ["full"]
    rows = []
    for (fold, (sets_tr, sets_va, y_tr, y0_tr, y_va, y0_va)), fname, s in product(
        enumerate(fold_sets), feature_names, range(n_seeds)
    ):
        F_tr, F_va = sets_tr[fname], sets_va[fname]
        km = KMeans(n_clusters, n_init=10, random_state=seed0 + s).fit(F_tr)
        pred_tr = km.labels_
        pred_va = km.predict(F_va)
        rows.append({
            "features": fname, "fold": fold, "seed": s,
            "train_ari": ari(y_tr, pred_tr),
            "train_f1": matched_f1(y0_tr, pred_tr, n_clusters),
            "cv_ari": ari(y_va, pred_va),
            "cv_f1": matched_f1(y0_va, pred_va, n_clusters),
        })
    return pd.DataFrame(rows)


def _eval_one_quantum_config(cfg, fold_splits, Z_full, n_clusters, n_seeds, seed0, kpca_dims):
    """Evaluate one quantum hyperparameter config across all CV folds and seeds."""
    size, mode, bias, scale, ent, reps = cfg
    K_full = quantum_kernel(Z_full[:, :size], scale, ent, reps, mode, bias, use_cache=True)
    diag = kernel_diagnostics(K_full)
    rows = []

    for fold, (Z_tr, Z_va, y_tr, y0_tr, y_va, y0_va) in enumerate(fold_splits):
        F_tr, F_va = Z_tr[:, :size], Z_va[:, :size]
        K_tr = quantum_kernel(F_tr, scale, ent, reps, mode, bias, use_cache=False)
        K_va_tr = quantum_cross_kernel(F_va, F_tr, scale, ent, reps, mode, bias, use_cache=False)

        kpca = KernelPCA(n_components=kpca_dims, kernel="precomputed")
        emb_tr = kpca.fit_transform(K_tr)
        emb_va = kpca.transform(K_va_tr)

        for s in range(n_seeds):
            km = KMeans(n_clusters, n_init=10, random_state=seed0 + s).fit(emb_tr)
            pred_tr = km.labels_
            pred_va = km.predict(emb_va)
            rows.append({
                "features": f"PCA{size}",
                "mode": mode, "bias": bias, "scale": scale,
                "entanglement": ent, "reps": reps,
                "fold": fold, "seed": s,
                "train_ari": ari(y_tr, pred_tr),
                "train_f1": matched_f1(y0_tr, pred_tr, n_clusters),
                "cv_ari": ari(y_va, pred_va),
                "cv_f1": matched_f1(y0_va, pred_va, n_clusters),
                **diag,
            })
    return rows


def evaluate_quantum(X, Z_full, y, sizes, n_clusters, n_seeds, n_folds=5,
                     seed0=0, modes=("global", "column"), biases=BIASES,
                     scales=SCALES, entanglements=ENTANGLEMENTS, reps=REPS,
                     kpca_dims=KPCA_DIMS, n_jobs=10):
    """Sweep quantum hyperparameters in parallel across CPU cores using stratified CV."""
    y0 = y - y.min()
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed0)

    fold_splits = []
    # Fit scaler and PCA strictly inside each training fold to prevent leakage
    for tr_idx, va_idx in skf.split(X, y):
        _, Z_tr, pca_fold, scaler_fold = make_features(X[tr_idx])
        Z_va = pca_fold.transform(scaler_fold.transform(X[va_idx]))
        fold_splits.append((Z_tr, Z_va, y[tr_idx], y0[tr_idx], y[va_idx], y0[va_idx]))

    # Skip duplicate 'none' entries since unentangled circuits ignore both reps and bias
    valid_grid = [
        cfg for cfg in product(sizes, modes, biases, scales, entanglements, reps)
        if not (cfg[4] == "none" and (cfg[5] != reps[0] or cfg[2] != biases[0]))
    ]

    nested_rows = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(_eval_one_quantum_config)(cfg, fold_splits, Z_full, n_clusters, n_seeds, seed0, kpca_dims)
        for cfg in valid_grid
    )
    return pd.DataFrame([row for cfg_rows in nested_rows for row in cfg_rows])


def selected_config_text(config, quantum=False, kpca_dims=KPCA_DIMS, n_clusters=N_CLUSTERS, n_features=None):
    """Format a selected model configuration as a concise summary string."""
    if quantum:
        return (
            f"{config['features']}; mode={config['mode']}; bias={config['bias']:g}; "
            f"scale={config['scale']:g}; entanglement={config['entanglement']}; "
            f"reps={int(config['reps'])}; kpca_dims={kpca_dims}"
        )
    if config["features"] == "full":
        rep_label = f"all {n_features} standardized features" if n_features else "all standardized features"
    else:
        rep_label = config["features"]
    return f"{rep_label}; clusters={n_clusters}; n_init=10"


def evaluate_quantum_test(train_feats, test_feats, y_test_labels, config,
                          kpca_dims=KPCA_DIMS, n_clusters=N_CLUSTERS, n_seeds=N_SEEDS, seed0=SEED, n_jobs=10):
    """Evaluate the CV-selected quantum model on the held-out test split."""
    q_mode, q_scale, q_bias = config["mode"], config["scale"], config["bias"]
    q_ent, q_reps = config["entanglement"], int(config["reps"])

    tr_angles = np.ascontiguousarray(to_angles(train_feats, mode=q_mode, scale=q_scale, bias=q_bias), dtype=np.float64)
    te_angles = np.ascontiguousarray(
        to_angles(test_feats, mode=q_mode, scale=q_scale, bias=q_bias, fit_reference=train_feats), dtype=np.float64
    )

    train_k, cross_k = compute_or_load_test_kernels(
        tr_angles, te_angles, q_mode, q_scale, q_bias, q_ent, q_reps, shots=4096, seed=seed0, n_jobs=n_jobs
    )

    kpca = KernelPCA(n_components=kpca_dims, kernel="precomputed")
    tr_emb = kpca.fit_transform(train_k)
    te_emb = kpca.transform(cross_k)

    y_test0 = y_test_labels - y_test_labels.min()
    rows, preds_all, seed0_preds = [], [], None
    for s in range(n_seeds):
        km = KMeans(n_clusters, n_init=10, random_state=seed0 + s).fit(tr_emb)
        preds = km.predict(te_emb)
        preds_all.append(preds.copy())
        if s == 0:
            seed0_preds = preds.copy()
        rows.append({
            "model": "Best quantum", "seed": seed0 + s,
            "ari": ari(y_test_labels, preds),
            "f1": matched_f1(y_test0, preds, n_clusters),
        })
    return pd.DataFrame(rows), np.asarray(preds_all), seed0_preds


def evaluate_classical_test(train_feats, test_feats, y_test_labels, n_clusters=N_CLUSTERS, n_seeds=N_SEEDS, seed0=SEED):
    """Evaluate the CV-selected classical K-means model on the held-out test split."""
    y_test0 = y_test_labels - y_test_labels.min()
    rows, preds_all, seed0_preds = [], [], None
    for s in range(n_seeds):
        km = KMeans(n_clusters, n_init=10, random_state=seed0 + s).fit(train_feats)
        preds = km.predict(test_feats)
        preds_all.append(preds.copy())
        if s == 0:
            seed0_preds = preds.copy()
        rows.append({
            "model": "Best classical K-means", "seed": seed0 + s,
            "ari": ari(y_test_labels, preds),
            "f1": matched_f1(y_test0, preds, n_clusters),
        })
    return pd.DataFrame(rows), np.asarray(preds_all), seed0_preds


def run_test_bootstrap(y_true, predictions_by_model, order, n_replicates=1000, seed=0):
    """Run speaker-stratified bootstrap resampling on held-out test predictions."""
    rng = np.random.default_rng(seed)
    speaker_idx = [np.flatnonzero(y_true == spk) for spk in np.unique(y_true)]
    scores = {name: np.empty(n_replicates) for name in order}
    for b in range(n_replicates):
        b_idx = np.concatenate([rng.choice(idx, size=len(idx), replace=True) for idx in speaker_idx])
        for name, preds_by_seed in predictions_by_model.items():
            scores[name][b] = np.mean([ari(y_true[b_idx], p[b_idx]) for p in preds_by_seed])
    return scores


def aligned_confusion_matrix(y_true_1idx, cluster_ids, n_clusters):
    """Align cluster IDs to 1-indexed true speakers via Hungarian matching and return confusion matrix."""
    y0_true = y_true_1idx - 1
    raw_cm = confusion_matrix(y0_true, cluster_ids, labels=np.arange(n_clusters))
    spk_ids, cl_ids = linear_sum_assignment(-raw_cm)
    mapping = dict(zip(cl_ids, spk_ids))
    matched = np.array([mapping[c] for c in cluster_ids])
    return confusion_matrix(y0_true, matched, labels=np.arange(n_clusters))


def align_clusters_for_display(true_speakers, cluster_ids, n_clusters):
    """Map cluster IDs to 1-indexed speaker IDs for error visualization only."""
    overlap = confusion_matrix(true_speakers - 1, cluster_ids, labels=np.arange(n_clusters))
    speaker_ids, cluster_labels = linear_sum_assignment(-overlap)
    mapping = {cluster: speaker + 1 for speaker, cluster in zip(speaker_ids, cluster_labels)}
    return np.array([mapping[cluster] for cluster in cluster_ids])