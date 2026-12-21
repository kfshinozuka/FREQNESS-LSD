"""Shared paths, participant order, and repeated-measures statistics."""

# Written with the assistance of ChatGPT 6.2 Sol.

import csv
import os
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.linalg import helmert
from scipy.stats import f

REPO = Path(__file__).resolve().parents[1]
# Point to the original study exports. Derived CSVs stay under OUTPUT.
ROOT = Path(os.environ.get("SPECTRAL_LANDSCAPE_INPUT", REPO)).expanduser()
LANDSCAPE = ROOT / "Results/Landscape"
OUTPUT = REPO / "outputs"
CONDITIONS = ("Open", "Closed", "Music", "Video")
# Condition-specific suffixes in the archived participant GED filenames.
STEMS = ("Open", "prep", "Musi", "Vide")
DRUGS = ("PLA", "LSD")
# These IDs follow the row order in the saved MATLAB arrays. Music lacks
# participant 7, so the paired manuscript analyses use the other 14 throughout.
ALL_IDS = (1, 2, 3, 4, 6, 7, 10, 12, 13, 14, 16, 17, 18, 19, 20)
IDS = tuple(i for i in ALL_IDS if i != 7)
SUBJECTS = tuple(f"sub-{i:03}" for i in IDS)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_prominence():
    """Return center frequencies and prominence [participant, frequency, condition, drug]."""
    spectra = []
    for condition in CONDITIONS:
        src = loadmat(LANDSCAPE / condition / f"evals__{condition}.mat")
        current = src["all_frex"].ravel()
        if not spectra:
            frequencies = current
        np.testing.assert_array_equal(current, frequencies)
        order = IDS if condition == "Music" else ALL_IDS
        # MATLAB stores evals_all as [component, participant, frequency, drug].
        # Select the leading component, expressed as a percentage of the full eigenspectrum.
        values = src["evals_all"][0]
        assert values.shape == (len(order), 30, 2)
        spectra.append(values[[order.index(i) for i in IDS]])
    return frequencies, np.stack(spectra, axis=2)


def rm_anova(values, names):
    """Orthogonal within-participant contrasts with Greenhouse–Geisser inference."""
    n = len(values)
    rows = []
    for order in range(1, len(names) + 1):
        for effect in combinations(range(len(names)), order):
            scores = values
            for axis, levels in enumerate(values.shape[1:], start=1):
                basis = (helmert(levels) if axis - 1 in effect
                         else np.ones((1, levels)) / np.sqrt(levels))
                scores = np.moveaxis(np.tensordot(scores, basis, axes=(axis, 1)), -1, axis)
            scores = scores.reshape(n, -1)
            mean = scores.mean(axis=0)
            residuals = scores - mean
            scatter = residuals.T @ residuals
            df = len(mean)
            statistic = n * (n - 1) * (mean @ mean) / np.trace(scatter)
            epsilon = np.clip(np.trace(scatter)**2 / (df * np.sum(scatter**2)), 1 / df, 1)
            df1, df2 = df * epsilon, df * (n - 1) * epsilon
            rows.append(dict(effect=" × ".join(names[i] for i in effect), F=statistic,
                             df1_GG=df1, df2_GG=df2, epsilon_GG=epsilon,
                             p_GG=f.sf(statistic, df1, df2)))
    return rows
