"""Paired variance-normalized source coupling at 12.0715 Hz in Closed rest."""

# Written with the assistance of ChatGPT Sol 6.2.

import h5py
import numpy as np
from scipy.io import loadmat
from scipy.spatial.distance import pdist
from scipy.stats import ttest_1samp

from study import DRUGS, LANDSCAPE, OUTPUT, ROOT, SUBJECTS, write_csv

OUT = OUTPUT / "Closed12HzNetworkCorrelations"
FS = 200


def gaussian_gain(samples, sampling_rate, frequency, width):
    """Gaussian frequency-domain gain using the original FREQ-NESS convention."""
    hz = np.linspace(0, sampling_rate, samples)
    sigma = width * (2 * np.pi - 1) / (4 * np.pi)
    gain = np.exp(-0.5 * ((hz - frequency) / sigma) ** 2)
    return gain / gain.max()


def filter_narrowband(data, sampling_rate, frequency, width):
    gain = gaussian_gain(data.shape[-1], sampling_rate, frequency, width)
    return 2 * np.fft.ifft(np.fft.fft(data, axis=-1) * gain, axis=-1).real


def load_pattern(subject, drug):
    path = LANDSCAPE / "Closed" / f"GED_{subject}_{drug}_prep.mat"
    ged = loadmat(path, variable_names=["GED"], simplify_cells=True)["GED"]
    freqs = ged["frex"]
    index = np.flatnonzero(np.isclose(freqs, 12.0715)).item()
    # Recreate the logarithmic width schedule in the original manuscript's toolbox.
    assert np.isclose(freqs[0], 2.439 / 12)
    width = (0.35 / 6) * len(freqs) ** (index / (len(freqs) - 1))
    # GED.pats is [voxel, component, frequency]. GED.ts stores time on axis 1.
    pattern = np.abs(ged["pats"][:, 0, index])
    return pattern / np.linalg.norm(pattern), float(freqs[index]), width, ged["ts"].shape[1]


def load_sources(subject, drug, voxels, n_samples):
    path = (ROOT / "Results/SourceRecon/Closed"
            / f"{subject}_{drug}_preprocessed_ICAonly_ras_coregistered.mat")
    with h5py.File(path, "r") as file:
        source = file["vs_placebo" if drug == "PLA" else "vs_LSD"]
        # MATLAB v7.3 source arrays appear as [sample, voxel] through h5py.
        assert source.shape == (n_samples, 3559)
        data = np.empty((len(voxels), n_samples), dtype=float)
        # Read contiguous time blocks because the file chunks span all voxels.
        for start in range(0, n_samples, 4096):
            stop = min(start + 4096, n_samples)
            data[:, start:stop] = source[start:stop, :][:, voxels].T
    assert np.isfinite(data).all() and np.all(data.std(axis=1) > 0)
    return data


def summarize(data, edges):
    correlations = np.corrcoef(data)[edges]
    return np.abs(correlations)


def paired_stats(rows, subset, contrast, placebo, lsd, signs):
    diff = lsd - placebo
    test = ttest_1samp(diff, 0)
    ci = test.confidence_interval()
    # For fixed squared norm, absolute t is monotone in absolute signed sum.
    threshold = abs(diff.sum())
    exact = np.mean(np.abs(signs @ diff) >= threshold - 1e-12)
    rows.append(dict(edges=subset, contrast=contrast, n=len(diff),
                     placebo_mean=placebo.mean(), LSD_mean=lsd.mean(),
                     difference=diff.mean(), se=diff.std(ddof=1) / np.sqrt(len(diff)),
                     ci95_low=ci.low, ci95_high=ci.high, t=test.statistic,
                     df=test.df, p_paired_t=test.pvalue, p_exact_sign_flip=exact))


def main():
    coords = loadmat(ROOT / "Data/MNI152_8mm_coord_dyi.mat")["MNI8"]
    subjects = SUBJECTS
    assert len(subjects) == 14 and coords.shape == (3559, 3)
    patterns = []
    metadata = set()
    for subject in subjects:
        pair = [load_pattern(subject, drug) for drug in DRUGS]
        patterns.append(np.mean([item[0] for item in pair], axis=0))
        metadata.update(item[1:] for item in pair)
        print(f"Loaded maps for {subject}", flush=True)
    assert len(metadata) == 1
    freq, width, n_samples = metadata.pop()
    print(f"Center {freq} Hz, width parameter {width:.8f} Hz, {n_samples} samples", flush=True)

    records = []
    for index, subject in enumerate(subjects):
        # Each held-out participant uses the same drug-balanced network for both sessions.
        template = np.mean(np.delete(patterns, index, axis=0), axis=0)
        n_core = int(np.ceil(len(coords) / 10))
        voxels = np.sort(np.argsort(-template, kind="stable")[:n_core])
        edges = np.triu_indices(n_core, k=1)
        far = pdist(coords[voxels]) >= 32
        assert far.any()
        for drug in DRUGS:
            source = load_sources(subject, drug, voxels, n_samples)
            narrow = filter_narrowband(source, FS, freq, width)
            broad_r = summarize(source, edges)
            narrow_r = summarize(narrow, edges)
            for name, mask in [("all_core_edges", slice(None)), ("edges_ge_32mm", far)]:
                records.append(dict(subject=subject, drug=drug, edges=name,
                                    n_voxels=n_core, n_edges=len(broad_r[mask]),
                                    center_hz=freq, filter_width_parameter_hz=width,
                                    narrowband=narrow_r[mask].mean(),
                                    broadband=broad_r[mask].mean()))
        print(f"Computed paired coupling for {subject}", flush=True)

    signs = 2 * ((np.arange(2 ** len(subjects))[:, None] >> np.arange(len(subjects))) & 1) - 1
    stats = []
    for name in ("all_core_edges", "edges_ge_32mm"):
        subset = [row for row in records if row["edges"] == name]
        bands = {}
        for band in ("narrowband", "broadband"):
            pair = [np.array([row[band] for row in subset if row["drug"] == drug])
                    for drug in DRUGS]
            bands[band] = pair
            paired_stats(stats, name, band, *pair, signs)
        excess = [narrow - broad for narrow, broad in zip(bands["narrowband"], bands["broadband"])]
        paired_stats(stats, name, "narrowband_minus_broadband", *excess, signs)
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "participant_coupling.csv", records)
    write_csv(OUT / "paired_tests.csv", stats)


if __name__ == "__main__":
    main()
