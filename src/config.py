"""Shared experiment configuration and path constants."""

SEED = 0                                   # Base random seed for reproducibility across splits, CV, and K-means
PCA_SIZES = [8, 10, 12]                    # PCA dimensions (also qubit counts for the quantum circuit)
N_FOLDS = 5                                # Number of speaker-stratified cross-validation folds
KPCA_DIMS = 12                             # Embedding dimension for quantum KernelPCA before K-means
ENTANGLEMENTS = ["none", "linear", "full"] # CX entangler topologies tested in the quantum feature map
REPS = [1, 2]                              # Number of entangling layers (circuit depth = reps + 1 data layers)
SCALES = [0.25, 0.5, 1, 1.5, 1.75, 2]      # Multiplicative angle scales applied after [0, pi] normalization
BIASES = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]  # Constant angle offsets (radians) added after scaling
N_SEEDS = 10                               # Number of K-means initialization restarts per configuration/fold
N_CLUSTERS = 9                             # 9 Japanese vowel speakers

DATA_DIR = "data/raw"                      # Raw UCI dataset download directory
PROCESSED_DIR = "data/processed"           # Stratified 70/30 re-split directory
KERNEL_DIR = "results/kernels"             # Disk cache for computed quantum kernel matrices (.npy)
RESULTS_DIR = "results"                    # Output directory for classical_baselines.csv and quantum_results.csv
CACHE_VERSION = "angles-v5-qiskit"         # Bump whenever feature map or kernel semantics change