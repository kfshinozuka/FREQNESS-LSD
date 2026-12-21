# FREQNESS-LSD

Analysis code for the LSD FREQ-NESS manuscript. Python 3.10+.

```sh
python -m pip install -r requirements.txt
export SPECTRAL_LANDSCAPE_INPUT=/path/to/study
python Scripts/scalar_results.py
```

Set the input path to the study folder containing the original `Data/` and `Results/` trees. All regenerated CSVs go to `outputs/`. The repository starts from saved FREQ-NESS outputs and source-reconstructed time series.

| Analysis | Command | Inputs relative to study folder |
|---|---|---|
| Prominence, alpha peaks, Rényi entropy, subjective correlations | `python Scripts/scalar_results.py` | `Results/Landscape/<condition>/evals__<condition>.mat`, participant GED files, and the 11D-ASC and Closed1 VAS files under `Data/Subjective/` |
| Spatial cluster tests | `python Scripts/run_spatial_120_exact.py` | Participant GED files under `Results/Landscape/<condition>/` and `Data/MNI152_8mm_coord_dyi.mat` |
| Variance-normalized prominence (S2a) | `python Scripts/run_closed_12hz_normalized_prominence.py` | Closed GED settings and `Results/SourceRecon/Closed/sub-*.mat` |
| Shared-reference prominence (S2b) | `python Scripts/run_closed_12hz_shared_broadband.py` | Same as S2a |
| Source coupling follow-up | `python Scripts/run_closed_12hz_network_correlations.py` | Same as S2a plus the MNI coordinates |

To run a single scalar analysis, append `prominence`, `peaks`, `entropy`, or `subjective`. Drug contrasts use LSD minus placebo. Participant labels and source file naming follow the study exports. The four alpha bins in the 7–13 Hz search are 7.2553, 8.4593, 9.6634 and 12.0715 Hz. The covariance-based sensitivity analyses read full source recordings and require several GB of memory.

This code-only release excludes input data, generated outputs, manuscript figures, preprocessing and source reconstruction, and the FREQ-NESS toolbox. The entropy analysis uses archived quadratic Rényi entropy files when available and otherwise recomputes entropy from the 30 retained GED eigenvalues. Participant data and ratings must be obtained separately from the study data custodians.

## Spatial tests

Install the Python portion of the [FREQ-NESS toolbox](https://github.com/mattiaRosso92/Frequency-resolved_brain_network_estimation_via_source_separation_FREQ-NESS) before running the spatial script:

```sh
python -m pip install /path/to/FREQNESS/python
python Scripts/run_spatial_120_exact.py
```

The wrapper calls `FREQNESS_SpatialComparison` separately for each frequency-by-condition map, with 16,384 exact paired sign flips per call. It uses the largest cluster’s within-map p-value (or 1 for a map with no clusters) and applies BH jointly across the 120 maps. See `outputs/spatial/spatial_120_map_fdr.csv` for the manuscript correction. The accompanying cluster table reports within-map p-values.

## Data conventions

- **Prominence.** `all_frex` contains the 30 center frequencies in Hz. `evals_all` is ordered component, participant, frequency, drug (placebo first). The analysis selects the leading component and matches the same 14 participants across conditions. Prominence is expressed as a percentage of the full generalized eigenspectrum.
- **Entropy and topography.** Participant GED files contain `evals` (retained component × frequency) and `pats` (voxel × component × frequency). Entropy is in nats. The MNI coordinate table has one row per map voxel, with XYZ coordinates in millimetres.
- **Source time series and ratings.** The sensitivity analyses use paired eyes-closed source time series sampled at 200 Hz. The exploratory 11D-ASC analysis uses LSD-session scores. The Closed1 VAS file contains paired LSD-minus-placebo scores. Ratings are matched by participant ID.
- **Outputs.** The scalar script writes ANOVA and paired contrast tables, individual peak measurements, and subjective correlations. Spatial and sensitivity results are written to their own subdirectories. Differences in prominence are in percentage points. Frequency differences are in Hz.
