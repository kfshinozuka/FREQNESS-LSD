"""Run exact FREQ-NESS spatial tests with BH correction across 120 maps."""

# Written with the assistance of ChatGPT 6.2 Sol.

import contextlib
import os

import numpy as np
from scipy.io import loadmat
from scipy.stats import false_discovery_control

from study import CONDITIONS, DRUGS, LANDSCAPE, OUTPUT, ROOT, STEMS, SUBJECTS, write_csv


def load_condition(condition, stem, frequencies, n_voxels):
    # Load each GED once. The toolbox expects [voxel, component, frequency, participant].
    sessions = {}
    for drug in DRUGS:
        maps = np.empty((n_voxels, 1, len(frequencies), len(SUBJECTS)), dtype=np.float32)
        for i, subject in enumerate(SUBJECTS):
            path = LANDSCAPE / condition / f"GED_{subject}_{drug}_{stem}.mat"
            ged = loadmat(path, variable_names=["GED"], simplify_cells=True)["GED"]
            np.testing.assert_array_equal(ged["frex"].ravel(), frequencies)
            maps[:, 0, :, i] = ged["pats"][:, 0, :]
            del ged
        sessions[drug] = maps
    return sessions


def compare_map(sessions, coordinates, frequencies, index):
    from freqness import FREQNESS_SpatialComparison

    # A is placebo and B is LSD. Pass one frequency so the toolbox's maximum
    # cluster mass is taken within this map, across both cluster directions.
    inputs = [dict(pats=sessions[drug][:, :, index:index + 1, :],
                   frex=frequencies[index:index + 1]) for drug in DRUGS]
    with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet):
        result = FREQNESS_SpatialComparison(
            *inputs, coordinates, frex2compare=frequencies[index:index + 1],
            comps2compare=[1], design="within", test="ttest",
            condition_labels=("Placebo", "LSD"), map_mode="magnitude",
            normalization="l2", cluster_forming_alpha=0.001, connectivity=6,
            n_permutations="exact", plot_results=False, show=False,
        )
    assert result.exact_permutations and result.n_permutations == 2 ** len(SUBJECTS)
    return result.clusters

# FDR correction across the smallest within-map permutation p-value per 
# frequency per condition
def main():
    coordinates = loadmat(ROOT / "Data/MNI152_8mm_coord_dyi.mat")["MNI8"]
    frequencies = loadmat(LANDSCAPE / "Closed/evals__Closed.mat")["all_frex"].ravel()
    assert coordinates.shape == (3559, 3) and len(frequencies) == 30
    maps, clusters = [], []
    for condition, stem in zip(CONDITIONS, STEMS, strict=True):
        sessions = load_condition(condition, stem, frequencies, len(coordinates))
        for index, frequency in enumerate(frequencies):
            observed = compare_map(sessions, coordinates, frequencies, index)
            largest = max(observed, key=lambda cluster: cluster.mass, default=None)
            map_p = largest.p_corrected if largest is not None else 1.0
            maps.append(dict(condition=condition, frequency_hz=frequency, p_within_map=map_p))
            for cluster in observed:
                x, y, z = cluster.peak_mni
                clusters.append(dict(
                    condition=condition, frequency_hz=frequency, mass=cluster.mass,
                    voxels=cluster.size, peak_t=cluster.peak_t, peak_x=x, peak_y=y,
                    peak_z=z, p_within_map=cluster.p_corrected,
                ))
            print(f"{condition} {frequency:.5f} Hz: map p = {map_p:.6f}", flush=True)
    for row, q in zip(maps, false_discovery_control([row["p_within_map"] for row in maps])):
        row["q_BH"] = q
    out = OUTPUT / "spatial"
    write_csv(out / "spatial_120_map_fdr.csv", sorted(maps, key=lambda row: row["p_within_map"]))
    if clusters:
        write_csv(out / "spatial_120_within_map_clusters.csv",
                  sorted(clusters, key=lambda row: -row["mass"]))


if __name__ == "__main__":
    main()
