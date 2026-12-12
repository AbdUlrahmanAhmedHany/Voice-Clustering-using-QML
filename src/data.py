"""Dataset download, parsing, stratified 70/30 re-splitting, and loading helpers."""

import pathlib
import urllib.request
import zipfile
import numpy as np
from sklearn.model_selection import train_test_split


def ensure_raw_data(data_dir):
    """Download and extract the UCI Japanese Vowels files if any are missing."""
    raw = pathlib.Path(data_dir)
    raw.mkdir(parents=True, exist_ok=True)
    required_files = ("ae.train", "ae.test", "size_ae.train", "size_ae.test")

    # Fetch the official UCI archive only if any required file is absent
    if not all((raw / name).exists() for name in required_files):
        url = "https://archive.ics.uci.edu/static/public/128/japanese+vowels.zip"
        zip_path = raw / "japanese_vowels.zip"
        urllib.request.urlretrieve(url, zip_path)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(raw)

    for name in required_files:
        assert (raw / name).exists(), f"Required dataset file not found: {name}"
        assert (raw / name).stat().st_size > 0, f"Dataset file is empty: {name}"
    return raw


def save_blocks(blocks, path):
    """Write blank-line-separated utterance frame arrays to disk."""
    with open(path, "w") as f:
        for block in blocks:
            for row in block:
                f.write(" ".join(str(val) for val in row) + "\n")
            f.write("\n")  # Blank line marks the boundary between consecutive utterances


def load_blocks(path):
    """Parse blank-line-separated utterances into arrays of shape (n_frames, 12)."""
    current, blocks = [], []
    with open(path) as f:
        for line in f:
            if line.strip():
                current.append([float(x) for x in line.split()])
            elif current:
                blocks.append(np.array(current))
                current = []
    if current:  # Keep trailing utterance even if the file lacks a final blank line
        blocks.append(np.array(current))
    return blocks


def split_and_save_dataset(raw_dir, processed_dir, test_size=0.30, seed=0):
    """Combine raw UCI splits, perform a speaker-stratified 70/30 split, and save."""
    raw_dir = pathlib.Path(raw_dir)
    processed_dir = pathlib.Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    # Load both official UCI files and their per-speaker utterance counts
    raw_train_blocks = load_blocks(raw_dir / "ae.train")
    raw_test_blocks = load_blocks(raw_dir / "ae.test")
    raw_train_counts = np.loadtxt(raw_dir / "size_ae.train", dtype=int)
    raw_test_counts = np.loadtxt(raw_dir / "size_ae.test", dtype=int)

    # Reconstruct 1-indexed speaker IDs (1..9) before merging both splits
    y_raw_train = np.repeat(np.arange(1, len(raw_train_counts) + 1), raw_train_counts)
    y_raw_test = np.repeat(np.arange(1, len(raw_test_counts) + 1), raw_test_counts)

    all_blocks = raw_train_blocks + raw_test_blocks
    all_y = np.concatenate([y_raw_train, y_raw_test])

    # Stratified split keeps each speaker's 70/30 proportion constant across train and test
    idx = np.arange(len(all_blocks))
    train_idx, test_idx = train_test_split(
        idx, test_size=test_size, stratify=all_y, random_state=seed
    )

    # Sort indices by speaker ID so consecutive utterances belong to the same speaker
    train_idx = train_idx[np.argsort(all_y[train_idx], kind="stable")]
    test_idx = test_idx[np.argsort(all_y[test_idx], kind="stable")]

    save_blocks([all_blocks[i] for i in train_idx], processed_dir / "ae.train")
    save_blocks([all_blocks[i] for i in test_idx], processed_dir / "ae.test")

    # Write matching per-speaker counts so labels can be reconstructed without storing them in ae.*
    new_train_counts = np.bincount(all_y[train_idx])[1:]
    new_test_counts = np.bincount(all_y[test_idx])[1:]
    np.savetxt(processed_dir / "size_ae.train", new_train_counts, fmt="%d", newline=" ")
    np.savetxt(processed_dir / "size_ae.test", new_test_counts, fmt="%d", newline=" ")
    return processed_dir


def load_split(processed_dir, split="train"):
    """Load utterances and reconstruct 1-indexed speaker labels for 'train' or 'test'."""
    processed_dir = pathlib.Path(processed_dir)
    blocks = load_blocks(processed_dir / f"ae.{split}")
    counts = np.atleast_1d(np.loadtxt(processed_dir / f"size_ae.{split}", dtype=int))
    y = np.repeat(np.arange(1, len(counts) + 1), counts)
    assert len(blocks) == int(counts.sum()), f"Block/count mismatch in {split} split."
    assert np.bincount(y)[1:].tolist() == counts.tolist()
    return blocks, y, counts