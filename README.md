# Voice Clustering with Quantum Kernels

This project compares classical clustering with clustering based on a quantum fidelity kernel for the Japanese Vowels dataset. The experiment asks:

1. Can a quantum kernel with spectral clustering group utterances by speaker as effectively as classical baselines?
2. How do the entanglement pattern, PCA dimension, angle-scaling mode, angle-scale value, and circuit repetitions affect the results?

The first question is addressed in the training sweep only: direct spectral clustering has no implemented out-of-sample assignment and is not evaluated on `ae.test`. The held-out comparison is quantum KernelPCA + K-means versus classical K-means. This is an experimental benchmark, not a claim of quantum advantage.

## Dataset

The notebook preserves the official train/test split: `ae.train` from the [Japanese Vowels dataset](https://archive.ics.uci.edu/dataset/128/japanese+vowels), UCI Machine Learning Repository (dataset ID 128), is used for the parameter sweep and model selection, while the held-out `ae.test` set is reserved for the final comparison of three selected models. The training set contains 270 utterances: 30 utterances from each of 9 male speakers. Each utterance is a variable-length sequence of 12 LPC cepstral coefficients per frame. The test set contains new utterances from the same nine speakers, not unseen speakers.

If any of the four files (`ae.train`, `ae.test`, `size_ae.train`, `size_ae.test`) is missing from `data/raw/`, the notebook downloads and extracts the dataset there. The first run therefore needs internet access.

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
2. **Create utterance features.** For each coefficient, calculate the mean and standard deviation across frames, producing 24 features per utterance. The `len` variant appends utterance length as a 25th feature and is evaluated in both the classical and quantum sweeps.
3. **Standardize and reduce dimension.** Standardize each feature and fit PCA. The default experiment uses 8, 10, and 12 principal components; classical baselines also include all standardized features as a reference.
4. **Map PCA values to circuit angles.** `global` scaling maps the widest PCA column to a range of `[0, π]` with one shared factor, preserving relative column ranges. `column` scaling maps every PCA column to `[0, π]` separately. The configured scale multiplies the angles; bias is added as an angle offset after scaling. The default sweep uses zero bias.
5. **Build and evaluate quantum kernels.** The feature map encodes each utterance using `RY` rotations and optional `CX` entanglers (`none`, `linear`, or `full`). Qiskit’s exact statevector simulator produces the feature states. NumPy calculates the fidelity kernel:

   `K[i, j] = |<ψ(x_i) | ψ(x_j)>|²`

   The kernel is evaluated with precomputed-kernel spectral clustering and with KernelPCA followed by K-means (`kpca_kmeans`). The latter is not direct kernel K-means. The quantum sweep runs both methods for both feature variants: `base` (24 features) and `len` (the 24 base features plus frame count).
6. **Compare classical baselines.** The classical methods are K-means and RBF spectral clustering. RBF gamma candidates are based on the median pairwise distance.
7. **Score and compare.** ARI is the primary metric. Matched macro-F1 uses a one-to-one assignment between arbitrary cluster IDs and speaker labels. After selecting supported configurations on `ae.train`, the final evaluation compares the best quantum KernelPCA + K-means configuration, the best classical K-means configuration, and a classical K-means counterpart matched to the quantum model's feature variant and PCA size. It scores out-of-sample predictions on `ae.test`. Paired comparisons reuse speaker-stratified bootstrap samples. The accompanying point plots use a train-fitted 2D PCA projection and mark incorrect assignments; cluster IDs are aligned to speakers for visualization only.

### Default sweep

| Setting | Values |
| --- | --- |
| PCA sizes | 8, 10, 12 |
| Classical feature variants | `base` (24 features), `len` (adds frame count) |
| Quantum feature variants | `base` (24 features), `len` (adds frame count) |
| Angle modes | `global`, `column` |
| Angle bias | 0.0 (default) |
| Scales | 0.25, 0.5, 1, 2 |
| Entanglement | `none`, `linear`, `full` |
| Repetitions | 1, 2 entangling layers; duplicate `none` repetition settings are skipped |
| Clustering seeds | 10 |
| Quantum clustering methods | Spectral clustering, KernelPCA + K-means |

With these defaults, the classical sweep has 400 per-seed rows. The quantum sweep has 240 unique kernel configurations (120 for a `base`-only sweep), after skipping the redundant `none`/repetition combination. Each kernel is reused by both clustering methods and evaluated over 10 seeds, giving 4,800 quantum per-seed rows across `base` and `len`. The held-out comparison evaluates three selected models over 10 K-means seeds each.

## Results

The held-out results below use configurations selected on `ae.train`. Bootstrap intervals resample the 370 test utterances within speaker 1,000 times, with each resample shared across models; they are conditional on the fixed training fits and K-means seeds.

| Held-out model | Mean test ARI | K-means restart SD | Speaker-stratified bootstrap 95% CI |
| --- | ---: | ---: | ---: |
| Quantum KernelPCA + K-means (`len` / PCA12) | 0.837 | 0.027 | [0.788, 0.885] |
| Best classical K-means (`len` / full features) | 0.826 | 0.047 | [0.782, 0.870] |
| Matched classical K-means (`len` / PCA12) | 0.835 | 0.019 | [0.784, 0.885] |

Paired quantum-minus-classical differences are +0.011 (95% CI [-0.012, +0.034]) versus the best classical K-means and +0.002 (95% CI [-0.006, +0.011]) versus its matched counterpart. Both intervals include zero, so the quantum result is effectively tied with the matched classical model; these comparisons do not establish a significant advantage. The best direct quantum spectral configuration reached 0.659 training ARI, but its out-of-sample performance is untested.

At matched repetitions, entangled settings beat the `none` kernel in 6 of 16 mode-by-scale mean-ARI comparisons, lost 10, and tied 0, averaging over feature variants, PCA sizes, methods, and seeds; this is not a general entanglement benefit. Kernel diagnostics report off-diagonal mean, SD, and leading eigenvalues, and plot mean ARI against off-diagonal mean. Low SD alone is ambiguous: a near-constant kernel has mean near 1, while a near-identity kernel has mean near 0. In the full sweep, `none` with column scaling at scale 2 yields off-diagonal means around 0.006–0.024 and KernelPCA + K-means ARI as low as 0.078; near-orthogonal utterance states leave little shared affinity structure.

## Metrics and interpretation

- **Adjusted Rand Index (ARI):** compares predicted clusters with speaker labels while ignoring arbitrary cluster numbering; higher is better.
- **Matched macro-F1:** first uses the Hungarian algorithm to find the cluster-to-speaker assignment with the largest overlap, then averages speaker F1 scores equally.
- **Seed variation:** seeds affect randomized clustering initializations. The exact statevector kernel is deterministic for fixed features and circuit settings; a kernel is reused across the seed repeats. The reported restart SD is distinct from test-sample uncertainty.
- **Bootstrap uncertainty:** speaker-stratified test-utterance resamples are paired across models; the intervals are conditional on the fixed training fits and seeds.
- **Matched classical counterpart:** the held-out comparison pairs quantum KernelPCA + K-means with classical K-means using the same feature variant and PCA size.
- **Kernel diagnostics:** off-diagonal mean distinguishes near-constant from near-identity kernels when spread is low; the notebook also relates kernel mean to training ARI.

Speaker labels are not inputs to the clustering algorithms, but they are used to compute scores. Training-set scores select the configurations; test labels from `ae.test` are used only for the final test ARI and error visualization. Do not use test scores to tune settings or select a winner. Because the official split contains the same nine speaker identities in both sets, the test comparison measures new utterances from known speakers, not generalization to unseen speakers. The simulator does not model hardware noise or finite-shot sampling.

## Kernel cache and outputs

- `results/kernels/*.npy`: completed quantum fidelity matrices. The cache key includes input data and kernel settings. If the feature map or angle transformation changes, increment `CACHE_VERSION` in the notebook so old cached kernels are not reused.
- `results/classical_baselines.csv`: per-seed classical results.
- `results/quantum_results.csv`: per-seed quantum results, including kernel diagnostics.
- Summary tables and figures are rendered in the notebook. Use the notebook’s Save As or `fig.savefig(...)` if you want to export plots separately.

Interrupted kernel calculations are not cached until the full matrix has been computed and saved. Re-running the notebook can reuse matrices from completed configurations.
