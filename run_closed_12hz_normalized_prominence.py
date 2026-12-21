"""Repeat the fixed-frequency prominence contrast using correlation-based GED."""

# Written with the assistance of ChatGPT Sol 6.2.

import h5py
import numpy as np
from scipy.linalg import eigh

from run_closed_12hz_network_correlations import (
    DRUGS, FS, ROOT, filter_narrowband, load_pattern, paired_stats, write_csv,
)

from study import OUTPUT, SUBJECTS

OUT = OUTPUT / "Closed12HzNormalizedProminence"

# Keep the source covariance scale used by the study. The fixed diagonal
# regularizer in the shared-reference analysis is expressed on this scale.
SOURCE_SCALE = 1e24


def source_covariances(subject, drug, frequency, width, n_samples):
    """Load one source recording and return narrowband and broadband voxel covariances."""
    path = (ROOT / "Results/SourceRecon/Closed"
            / f"{subject}_{drug}_preprocessed_ICAonly_ras_coregistered.mat")
    with h5py.File(path, "r") as file:
        source = file["vs_placebo" if drug == "PLA" else "vs_LSD"]
        # Read the HDF5 [sample, voxel] dataset into [voxel, sample] order.
        assert source.shape == (n_samples, 3559)
        broad = np.empty((3559, n_samples), dtype=np.float32, order="F")
        for start in range(0, n_samples, 4096):
            stop = min(start + 4096, n_samples)
            broad[:, start:stop] = source[start:stop, :].T * np.float32(SOURCE_SCALE)

    # Filter in voxel blocks to limit the temporary FFT arrays.
    narrow = np.empty_like(broad)
    for start in range(0, len(broad), 64):
        block = slice(start, start + 64)
        narrow[block] = filter_narrowband(broad[block], FS, frequency, width)
    return np.cov(narrow), np.cov(broad)


def correlation(cov):
    """Convert one covariance matrix to correlations using its own voxel variances."""
    sd = np.sqrt(cov.diagonal())
    assert np.all(np.isfinite(sd)) and np.all(sd > 0)
    return cov / sd[:, None] / sd[None, :]


def prominence(narrow, broad):
    # The manuscript used 1% broadband shrinkage and normalized the leading
    # generalized eigenvalue by the SUM over the complete eigenspectrum.
    broad = 0.99 * broad + 0.01 * broad.diagonal().mean() * np.eye(len(broad))
    narrow = narrow + 1e-6 * np.eye(len(narrow))
    eigenvalues = eigh(narrow, broad, lower=True, eigvals_only=True,
                        check_finite=False, overwrite_a=True, overwrite_b=True)
    return 100 * eigenvalues[-1] / eigenvalues.sum(), eigenvalues[-1]


def main():
    subjects = SUBJECTS
    assert len(subjects) == 14
    _, frequency, width, n_samples = load_pattern(subjects[0], "LSD")
    print(f"Analyzing {frequency} Hz with filter width parameter {width:.8f} Hz", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    for subject in subjects:
        for drug in DRUGS:
            narrow, broad = source_covariances(subject, drug, frequency, width, n_samples)
            # The original toolbox rescued very small source amplitudes with
            # an overall scale before applying the 1e-6 narrow covariance ridge.
            # For the correlation-based variant the unit diagonal already
            # supplies an absolute scale for that ridge.
            value, largest = prominence(correlation(narrow), correlation(broad))
            records.append(dict(subject=subject, drug=drug, center_hz=frequency,
                                prominence_pct=value, leading_eigenvalue=largest))
            print(f"{subject} {drug}: {value:.6f}%", flush=True)
        write_csv(OUT / "participant_prominence.csv", records)
    signs = 2 * ((np.arange(2 ** len(subjects))[:, None] >> np.arange(len(subjects))) & 1) - 1
    stats = []
    for measure in ("prominence_pct", "leading_eigenvalue"):
        pairs = [np.array([r[measure] for r in records if r["drug"] == drug]) for drug in DRUGS]
        paired_stats(stats, "all_source_voxels", measure, *pairs, signs)
    write_csv(OUT / "paired_tests.csv", stats)


if __name__ == "__main__":
    main()
