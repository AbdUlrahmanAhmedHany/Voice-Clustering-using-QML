# Quantum vs. Classical Speaker Clustering (UCI Japanese Vowels)

Benchmarking **Quantum Kernel PCA + K-means** against **Classical K-means** on the UCI Japanese Vowels dataset using a modular Python codebase (`src/`), a three-stage notebook pipeline (`notebooks/`), 5-fold stratified cross-validation, and held-out test evaluation.

## Project Structure

```text
.
├── notebooks/
│   ├── 01_classical.ipynb               # Data prep, EDA, PCA variance, classical K-means CV
│   ├── 02_quantum.ipynb                 # Quantum kernel sanity checks, parallel CV sweep & diagnostics
│   └── 03_testing_and_conclusion.ipynb  # Model selection, held-out 30% test evaluation & conclusions
├── src/
│   ├── __init__.py
│   ├── config.py                        # Hyperparameters, seeds, folds, and directory paths
│   ├── data.py                          # UCI download, 70/30 speaker-stratified split, data loading
│   ├── features.py                      # 25-feature summarization, StandardScaler, PCA, angle mapping
│   ├── quantum.py                       # ZZ feature map, Statevector & StatevectorSampler kernels, diagnostics
│   └── evaluation.py                    # Stratified CV, parallel quantum sweep, Hungarian F1, bootstrap CIs
├── data/
│   ├── raw/                             # Downloaded UCI archive and extracted files
│   └── processed/                       # Re-split 70% train (448) / 30% test (192) files
└── results/
    ├── classical_baselines.csv          # Classical 5-fold CV results
    ├── quantum_results.csv              # Quantum 5-fold CV sweep results
    └── kernels/                         # Cached test kernels (and full-train diagnostic kernels)
```

## Dataset & Feature Pipeline

- **Dataset:** 640 utterances across 9 speakers from the UCI Japanese Vowels dataset (combining the original `ae.train` [270] and `ae.test` [370] splits), re-split into a speaker-stratified **70% train (448 utterances)** and **30% held-out test (192 utterances)** set.
- **Speaker Balance Note:** Speaker 3 has 83 of the 448 training utterances (~19%, compared to ~11% if balanced across the 9 speakers).
- **Features (25 total per utterance):** 12 LPC cepstrum means + 12 LPC cepstrum standard deviations + 1 utterance frame count.
- **Standardization & PCA:** `StandardScaler` and `PCA` are fit strictly inside each training fold (or on the 70% training split for test evaluation) to prevent data leakage. On the 448 training utterances, `PCA8`, `PCA10`, and `PCA12` capture **72.3%**, **79.7%**, and **85.6%** of cumulative variance, respectively.

## Methodology

1. **Classical Baselines (`01_classical.ipynb`):** Evaluates K-means (`k = 9`, `n_init = 10`, averaged over 10 seeds) across `PCA8`, `PCA10`, `PCA12`, and all 25 standardized features (`full`) using 5-fold stratified CV.
2. **Quantum Kernel Sweep (`02_quantum.ipynb`):**
   - Encodes `PCA8`, `PCA10`, and `PCA12` features into qubit rotation angles via `to_angles(..., mode, scale, bias)` and a `ZZ`-entangling feature map (`entanglement` $\in \{\text{none}, \text{linear}, \text{full}\}$, `reps` $\in \{1, 2\}$).
   - Uses exact `Statevector` fidelity ($|S S^\dagger|^2$) in parallel across CPU workers (`joblib.Parallel`) for the 5-fold CV sweep, followed by `KernelPCA(n_components=12, kernel="precomputed")` and K-means.
3. **Held-Out Test Evaluation (`03_testing_and_conclusion.ipynb`):**
   - Selects the single best quantum and single best classical configuration strictly by **mean CV ARI**.
   - Evaluates the quantum winner on the 30% test set using Qiskit `unitary_overlap` + `StatevectorSampler` (`shots = 4096`), and computes 1,000-replicate bootstrap 95% confidence intervals, Hungarian-matched F1 scores, and aligned confusion matrices.

## Key Results

### 5-Fold Cross-Validation Summary (448 Training Utterances)

| Model | Features | Best Settings | Train ARI | Train F1 | CV ARI | CV F1 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Quantum KernelPCA + K-means** | **PCA12** | `mode=column; bias=2; scale=0.5; ent=linear; reps=2` | **0.828** | **0.904** | **0.827** | **0.910** |
| Quantum KernelPCA + K-means | PCA10 | `mode=column; bias=0.75; scale=1.5; ent=linear; reps=1` | 0.800 | 0.891 | 0.806 | 0.893 |
| Quantum KernelPCA + K-means | PCA8 | `mode=global; bias=0; scale=1.5; ent=none; reps=1` | 0.700 | 0.813 | 0.690 | 0.806 |
| **Classical K-means** | **full (25)** | `clusters=9; n_init=10` | **0.825** | **0.908** | **0.812** | **0.905** |
| Classical K-means | PCA12 | `clusters=9; n_init=10` | 0.793 | 0.888 | 0.784 | 0.885 |
| Classical K-means | PCA10 | `clusters=9; n_init=10` | 0.760 | 0.863 | 0.725 | 0.848 |
| Classical K-means | PCA8 | `clusters=9; n_init=10` | 0.666 | 0.782 | 0.634 | 0.772 |

### Held-Out 30% Test Evaluation (192 Test Utterances, 10 Seeds)

| Model | Configuration | CV Mean ARI | Test Mean ARI (SD) | Test Mean F1 (SD) | Test ARI 95% CI |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Best Quantum** | `PCA12; mode=column; bias=2; scale=0.5; ent=linear; reps=2; kpca_dims=12` | 0.827 | **0.874** (0.010) | **0.934** (0.006) | [0.821, 0.933] |
| **Best Classical K-means** | `all 25 standardized features; clusters=9; n_init=10` | 0.812 | **0.870** (0.008) | **0.932** (0.005) | [0.820, 0.927] |

- **RQ1 (Quantum vs. Classical on Test Set):** Paired difference ($\Delta\text{ARI}$ = Quantum $-$ Classical) = **+0.004** (K-means restart SD = `0.014`, 95% bootstrap CI `[-0.056, +0.061]`). Because the 95% CI includes zero, there is no statistically significant difference between the best quantum and best classical models on the held-out test set.
- **RQ2 (Entanglement & Kernel Concentration):** Entangled circuits achieved a slightly higher best CV ARI (**0.827**) than unentangled `none` circuits (**0.817**). Across 348 configurations per feature size, median off-diagonal kernel SD decreased from `0.1791` (`PCA8`) to `0.1557` (`PCA10`) to `0.1377` (`PCA12`)—shrinking in 289/348 matched settings (median change `-0.0248`). At `scale = 2`, `none`/`column` off-diagonal kernel means collapsed to `0.010–0.037` with the lowest mean CV ARI (`0.091`).

## Quickstart

```bash
pip install -r requirements.txt
```

Run the notebooks in order from `notebooks/`:
1. `notebooks/01_classical.ipynb` — generates `data/processed/` and `results/classical_baselines.csv`
2. `notebooks/02_quantum.ipynb` — runs the parallel CV sweep and saves `results/quantum_results.csv`
3. `notebooks/03_testing_and_conclusion.ipynb` — evaluates the best CV models on the held-out 30% test split
