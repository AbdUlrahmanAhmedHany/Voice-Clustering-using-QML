# Voice Clustering with Quantum Kernels

This project compares classical clustering with clustering based on a quantum fidelity kernel for the Japanese Vowels dataset. The experiment asks:

1. Can a quantum kernel with spectral clustering group utterances by speaker as effectively as classical baselines?
2. How do the feature-map entanglement pattern, PCA dimension, angle scaling, circuit repetitions, and angle scale affect the results?

This is an experimental benchmark, not a claim of quantum advantage.

## Dataset

The notebook uses `ae.train` from the [Japanese Vowels dataset](https://archive.ics.uci.edu/dataset/128/japanese+vowels), UCI Machine Learning Repository (dataset ID 128), for the parameter sweep and model selection. It uses the official held-out `ae.test` set for a final comparison of three selected models. The training set contains 270 utterances: 30 utterances from each of 9 male speakers. Each utterance is a variable-length sequence of 12 LPC cepstral coefficients per frame. The test set contains new utterances from the same nine speakers, not unseen speakers.

If `data/raw/ae.train` is missing, the notebook downloads and extracts the dataset into `data/raw/`. The first run therefore needs internet access.

> Kudo, M., Toyama, J., & Shimbo, M. (1999). *Japanese Vowels* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5NS47. Licensed under CC BY 4.0. The original donors ask to be informed of any publication using the data.

## Environment and running

Use the project’s pinned dependencies and a Python environment supported by those packages. From PowerShell at the repository root:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
code speaker_clustering.ipynb
```

In VS Code, select the `.venv` Python interpreter as the notebook kernel, restart the kernel, then choose **Run All**. Run cells from top to bottom because later sections use objects built earlier in the notebook.

For a smaller smoke-test sweep, set `FAST=1` **before starting the notebook kernel**:

```powershell
$env:FAST = "1"
code speaker_clustering.ipynb
```

The fast setting reduces the PCA-size, scale, repetition, and seed grid. It does **not** reduce the dataset to fewer speakers; the notebook still loads all 270 utterances.

## Analysis workflow

The complete workflow is explained with Python comments throughout [`speaker_clustering.ipynb`](./speaker_clustering.ipynb), so the code and its explanations can be read together:

1. **Load and inspect data.** Blank-line-separated frame sequences are parsed as individual utterances. The notebook checks the expected number of utterances and plots frame counts by speaker.
2. **Create utterance features.** For each coefficient, calculate the mean and standard deviation across frames, producing 24 features per utterance. A second classical feature variant appends utterance length as a 25th feature.
3. **Standardize and reduce dimension.** Standardize each feature and fit PCA. The default experiment uses 8, 10, and 12 principal components; classical baselines also include all standardized features as a reference.
4. **Map PCA values to circuit angles.** `global` scaling maps the widest PCA column to a range of `[0, π]` with one shared factor, preserving relative column ranges. `column` scaling maps every PCA column to `[0, π]` separately. The configured scale and bias then adjust those angles.
5. **Build and evaluate quantum kernels.** The feature map encodes each utterance using `RY` rotations and optional `CX` entanglers (`none`, `linear`, or `full`). Qiskit’s exact statevector simulator produces the feature states. NumPy calculates the fidelity kernel:

   `K[i, j] = |<ψ(x_i) | ψ(x_j)>|²`

   The kernel is evaluated with precomputed-kernel spectral clustering and with KernelPCA followed by K-means (`kpca_kmeans`). The latter is not direct kernel K-means.
6. **Compare classical baselines.** The classical methods are K-means and RBF spectral clustering. RBF gamma candidates are based on the median pairwise distance.
7. **Score and compare.** ARI is the primary metric. Matched macro-F1 uses a one-to-one assignment between arbitrary cluster IDs and speaker labels. After selecting configurations on `ae.train`, the final evaluation fits the best quantum model, best classical model overall, and a matched classical counterpart on training utterances and scores their out-of-sample predictions on `ae.test`. Paired comparisons use the same seeds. The accompanying point plots use a train-fitted 2D PCA projection and mark incorrect assignments; cluster IDs are aligned to speakers for visualization only.

### Default sweep

| Setting | Values |
| --- | --- |
| PCA sizes | 8, 10, 12 |
| Classical feature variants | `base` (24 features), `len` (adds frame count) |
| Quantum feature variants | `base` (24 features), `len` (adds frame count) |
| Angle modes | `global`, `column` |
| Scales | 0.25, 0.5, 1, 2 |
| Entanglement | `none`, `linear`, `full` |
| Repetitions | 1, 2 entangling layers; duplicate `none` repetition settings are skipped |
| Clustering seeds | 10 |
| Quantum clustering methods | Spectral clustering, KernelPCA + K-means |

With these defaults, the classical sweep has 400 per-seed rows. The quantum sweep has 4,800 per-seed rows after skipping the redundant `none`/repetition combination; this includes both feature variants and both clustering methods. The combined training-sweep table therefore contains 5,200 rows. Separately, the held-out comparison evaluates three selected models over 10 seeds each.

## Metrics and interpretation

- **Adjusted Rand Index (ARI):** compares predicted clusters with speaker labels while ignoring arbitrary cluster numbering; higher is better.
- **Matched macro-F1:** first uses the Hungarian algorithm to find the cluster-to-speaker assignment with the largest overlap, then averages speaker F1 scores equally.
- **Seed variation:** seeds affect randomized clustering initializations. The exact statevector kernel is deterministic for fixed features and circuit settings; a kernel is reused across the seed repeats.
- **Matched classical comparisons:** quantum spectral results are paired by PCA size and seed against the mean of the tested RBF gamma settings. Quantum KernelPCA + K-means is paired against classical K-means using the same PCA size and seed.

Speaker labels are not inputs to the clustering algorithms, but they are used to compute scores. Training-set scores select the configurations; test labels from `ae.test` are used only for the final test ARI and error visualization. Do not use test scores to tune settings or select a winner. Because the official split contains the same nine speaker identities in both sets, the test comparison measures new utterances from known speakers, not generalization to unseen speakers. The simulator does not model hardware noise or finite-shot sampling.

## Kernel cache and outputs

- `results/kernels/*.npy`: completed quantum fidelity matrices. The cache key includes input data and kernel settings. If the feature map or angle transformation changes, increment `CACHE_VERSION` in the notebook so old cached kernels are not reused.
- `results/classical_baselines.csv`: per-seed classical results.
- `results/quantum_results.csv`: per-seed quantum results, including kernel diagnostics.
- Summary tables and figures are rendered in the notebook. Use the notebook’s Save As or `fig.savefig(...)` if you want to export plots separately.

Interrupted kernel calculations are not cached until the full matrix has been computed and saved. Re-running the notebook can reuse matrices from completed configurations.
