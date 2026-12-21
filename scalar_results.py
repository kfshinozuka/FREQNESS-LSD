"""Manuscript prominence, individual peak, entropy, and subjective statistics."""

# Written with the assistance of ChatGPT 6.2 Sol.

import csv
import re
import sys

import numpy as np
from openpyxl import load_workbook
from scipy.io import loadmat
from scipy.stats import false_discovery_control, spearmanr, ttest_1samp

from study import CONDITIONS, DRUGS, IDS, LANDSCAPE, OUTPUT, ROOT, SUBJECTS
from study import load_prominence, rm_anova, write_csv


def paired_rows(differences, labels, fdr=False):
    rows = []
    for label, diff in zip(labels, differences, strict=True):
        test = ttest_1samp(diff, 0)
        ci = test.confidence_interval()
        rows.append(dict(**label, n=len(diff), LSD_minus_placebo=diff.mean(),
                         se=diff.std(ddof=1)/np.sqrt(len(diff)), ci95_low=ci.low,
                         ci95_high=ci.high, t=test.statistic, p=test.pvalue))
    if fdr:
        for row, q in zip(rows, false_discovery_control([row["p"] for row in rows])):
            row["q_BH"] = q
    return rows


def prominence():
    freq, vals = load_prominence()
    write_csv(OUTPUT / "prominence_anova.csv", rm_anova(vals, ("Frequency", "Condition", "Drug")))
    # Flatten frequency × condition in the same order as the contrast labels.
    differences = (vals[..., 1] - vals[..., 0]).reshape(len(IDS), -1)
    labels = [dict(frequency_hz=f, condition=c) for f in freq for c in CONDITIONS]
    rows = paired_rows(differences.T, labels)
    # Each row flips the entire profile of a participant together, preserving
    # dependence across the 120 contrasts in the max-|t| reference distribution.
    signs = 2 * ((np.arange(2**len(IDS))[:, None] >> np.arange(len(IDS))) & 1) - 1
    sums = signs @ differences
    t = sums * np.sqrt((len(IDS)-1) / (len(IDS)*np.sum(differences**2, axis=0)-sums**2))
    np.testing.assert_allclose(t[-1], [row["t"] for row in rows])
    maxima = np.abs(t).max(axis=1)
    for row, observed in zip(rows, np.abs(t[-1])):
        row["p_max_t_FWER"] = np.mean(maxima >= observed - 1e-12)
    write_csv(OUTPUT / "prominence_contrasts.csv", rows)


def peaks():
    freq, vals = load_prominence()
    # Use only the sampled alpha bins. This analysis does not interpolate peaks.
    bins = freq[(freq >= 7) & (freq <= 13)]
    alpha = vals[:, (freq >= 7) & (freq <= 13)]
    selected = alpha.argmax(axis=1)  # First (lowest-frequency) bin wins an exact tie.
    peak_frequency = bins[selected]
    height = alpha.max(axis=1)
    rows = [dict(subject=subject, condition=condition, drug=drug,
                 peak_frequency_hz=peak_frequency[i,c,j], peak_value=height[i,c,j])
            for i, subject in enumerate(SUBJECTS)
            for c, condition in enumerate(CONDITIONS) for j, drug in enumerate(DRUGS)]
    write_csv(OUTPUT / "individual_alpha_peaks.csv", rows)
    contrasts = []
    for measure, values in (("peak_frequency_hz", peak_frequency), ("peak_value", height)):
        write_csv(OUTPUT / f"{measure}_anova.csv", rm_anova(values, ("Condition", "Drug")))
        diff = values[..., 1] - values[..., 0]
        labels = [dict(measure=measure, condition=c) for c in CONDITIONS]
        contrasts.extend(paired_rows(diff.T, labels, fdr=measure == "peak_frequency_hz"))
        if measure == "peak_frequency_hz":
            overall = paired_rows([diff.mean(axis=1)], [dict(condition="All conditions")])
            write_csv(OUTPUT / "peak_frequency_overall.csv", overall)
    write_csv(OUTPUT / "peak_contrasts.csv", contrasts)


def entropy():
    freq, _ = load_prominence()
    values = np.empty((len(IDS), len(freq), len(CONDITIONS), len(DRUGS)))
    for c, condition in enumerate(CONDITIONS):
        for j, (drug, tag) in enumerate(zip(("placebo", "LSD"), DRUGS)):
            # Archived entropy columns follow the sorted GED filenames for this session.
            files = sorted((LANDSCAPE / condition).glob(f"GED*{tag}*.mat"))
            ids = [re.search(r"sub-\d+", p.name)[0] for p in files]
            archived = ROOT / f"Results/Entropy/H2_{drug}_{condition}_.mat"
            columns = [ids.index(i) for i in SUBJECTS]
            if archived.is_file():
                saved = loadmat(archived)[f"H2_{drug}"]
                assert saved.shape == (len(freq), len(ids))
                values[:, :, c, j] = saved[:, columns].T
                continue
            for participant, column in enumerate(columns):
                ged = loadmat(files[column], variable_names=["GED"], simplify_cells=True)["GED"]
                np.testing.assert_array_equal(ged["frex"], freq)
                eigenvalues = ged["evals"]
                assert eigenvalues.shape == (30, len(freq))
                # Entropy renormalizes within the 30 retained eigenvalues at each frequency.
                weights = eigenvalues / eigenvalues.sum(axis=0)
                values[participant, :, c, j] = -np.log(np.sum(weights**2, axis=0))
    write_csv(OUTPUT / "entropy_anova.csv", rm_anova(values, ("Frequency", "Condition", "Drug")))
    labels = [dict(frequency_hz=f, condition=c) for f in freq for c in CONDITIONS]
    contrasts = (values[..., 1]-values[..., 0]).reshape(len(IDS), -1)
    write_csv(OUTPUT / "entropy_contrasts.csv", paired_rows(contrasts.T, labels, fdr=True))


def subjective():
    freq, vals = load_prominence()
    i = np.flatnonzero(np.isclose(freq, 12.0715)).item()
    diff = vals[:, i, CONDITIONS.index("Closed"), 1] - vals[:, i, CONDITIONS.index("Closed"), 0]
    changes = dict(zip(IDS, diff))
    wb = load_workbook(ROOT / "Data/Subjective/11D_ASC_ratings.xlsx", read_only=True, data_only=True)
    asc = list(wb["Sheet1"].values)
    wb.close()
    # The ASC workbook supplies a single LSD-session score per subscale and subject.
    ratings = {int(m[1]): row[1:] for row in asc
               if (m := re.fullmatch(r"S(\d+)[A-Za-z]+", str(row[0])))}
    # Closed1 VAS values are already LSD minus placebo in the input CSV.
    with (ROOT / "Data/Subjective/LSD_VAS_all/VAS_Closed1_diff.csv").open() as stream:
        vas = {int(re.match(r"S(\d+)", row["Subject"])[1]): row
               for row in csv.DictReader(stream) if row["Subject"]}
    scales = ("Intensity", "simple", "complex", "Emotional_Arousal", "Positive_Mood", "Ego_Dissolution")
    for instrument, measures in (
        ("11D_ASC", {name: {i: ratings[i][j] for i in IDS}
                     for j, name in enumerate(asc[1][1:])}),
        ("VAS", {name: {i: vas[i][name] for i in IDS if i in vas
                        and vas[i][name] not in ("", "missing")} for name in scales}),
    ):
        rows = []
        for name, scores in measures.items():
            r = spearmanr([changes[i] for i in scores], [float(v) for v in scores.values()])
            rows.append(dict(scale=name, n=len(scores), rho=r.statistic, p=r.pvalue))
        for row, q in zip(rows, false_discovery_control([row["p"] for row in rows])):
            row["q_BH"] = q
        write_csv(OUTPUT / f"{instrument}_correlations.csv", rows)


if __name__ == "__main__":
    analyses = {"prominence": prominence, "peaks": peaks, "entropy": entropy, "subjective": subjective}
    for name in sys.argv[1:] or analyses:
        analyses[name]()
