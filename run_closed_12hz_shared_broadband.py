"""Test 12.1 Hz eyes-closed prominence with a shared broadband reference."""

# Written with the assistance of ChatGPT Sol 6.2.

import numpy as np

from run_closed_12hz_normalized_prominence import (
    load_pattern, prominence, source_covariances,
)
from run_closed_12hz_network_correlations import DRUGS, paired_stats, write_csv
from study import OUTPUT, SUBJECTS


def main():
    out = OUTPUT / "Closed12HzSharedBroadband"
    subjects = SUBJECTS
    assert len(subjects) == 14
    _, frequency, width, samples = load_pattern(subjects[0], "LSD")
    print(f"{frequency} Hz, filter width parameter {width:.8f} Hz, {samples} samples", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    records = []
    for subject in subjects:
        sessions = [source_covariances(subject, drug, frequency, width, samples)
                    for drug in DRUGS]
        # Keep each session’s narrowband covariance. Average only the paired
        # broadband matrices so the two decompositions use the same reference.
        shared_broadband = (sessions[0][1] + sessions[1][1]) / 2
        for drug, (narrow, broadband) in zip(DRUGS, sessions, strict=True):
            for reference, denominator in (("shared", shared_broadband),
                                           ("session_specific", broadband)):
                pct, raw = prominence(narrow, denominator)
                records.append(dict(subject=subject, drug=drug, reference=reference,
                                    center_hz=frequency, prominence_pct=pct,
                                    raw_leading_eigenvalue=raw))
                print(f"{subject} {drug} {reference}: {pct:.5f}%", flush=True)

    signs = 2 * ((np.arange(2 ** len(subjects))[:, None] >> np.arange(len(subjects))) & 1) - 1
    tests = []
    for reference in ("shared", "session_specific"):
        for measure in ("prominence_pct", "raw_leading_eigenvalue"):
            pair = [np.array([r[measure] for r in records
                              if r["drug"] == drug and r["reference"] == reference])
                    for drug in DRUGS]
            paired_stats(tests, reference, measure, *pair, signs)
    for row in tests:
        row["reference"] = row.pop("edges")
    write_csv(out / "participant_prominence.csv", records)
    write_csv(out / "paired_tests.csv", tests)


if __name__ == "__main__":
    main()
