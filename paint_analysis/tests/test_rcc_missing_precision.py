import re

import numpy as np
import pandas as pd
import pytest

from paint_analysis_gui import apply_drift_correction


@pytest.mark.parametrize("precision_columns", [(), ("lpx",), ("lpy",), ("lpx", "lpy")])
@pytest.mark.parametrize("pitch_nm", [0.0, 1040.0])
def test_rcc_missing_precision_matches_minimum_blur_without_changing_source(precision_columns, pitch_nm):
    # Exercise real Picasso rendering and RCC, including the lattice path.
    rng = np.random.default_rng(1234)
    centers = rng.uniform(12, 50, (20, 2))
    points = np.repeat(centers, 20, axis=0) + rng.normal(0, 0.5, (400, 2))
    locs = pd.concat([
        pd.DataFrame({"frame": np.full(len(points), 2 + 20 * segment, dtype=np.int64),
                      "x": points[:, 0] + segment * 0.3,
                      "y": points[:, 1] - segment * 0.2})
        for segment in range(4)
    ], ignore_index=True)
    locs.index += 100
    locs["photons"] = np.arange(len(locs), dtype=np.int32)
    locs.attrs["source"] = "coordinate-only"
    for name in precision_columns:
        locs[name] = np.float32(1.5)
    before = locs.copy(deep=True)
    explicit = locs.copy(deep=True)
    for name in ("lpx", "lpy"):
        if name not in explicit:
            explicit[name] = np.float32(1.0)
    info = [{"Frames": 80, "Pixelsize": 130.0, "Width": 64, "Height": 64}]

    def correct(data):
        progress = []
        result = apply_drift_correction(data, info, "rcc", 20, 7, 50,
                                       progress_callback=progress.append,
                                       rcc_lattice_pitch_nm=pitch_nm)
        percentages = [float(match[1]) for message in progress
                       if (match := re.search(r"([\d.]+)% overall", message))]
        assert percentages == sorted(percentages)
        assert percentages[0] == 0.0
        assert percentages[-1] == 100.0
        assert any("suppressing lattice" in message for message in progress) == (pitch_nm > 0)
        return result

    corrected, drift, _ = correct(locs)
    expected, expected_drift, _ = correct(explicit)

    assert np.isfinite(drift.to_numpy()).all()
    pd.testing.assert_frame_equal(drift, expected_drift)
    pd.testing.assert_frame_equal(corrected, expected.loc[:, locs.columns])
    pd.testing.assert_frame_equal(locs, before)
    pd.testing.assert_frame_equal(corrected.drop(columns=["x", "y"]), locs.drop(columns=["x", "y"]))
    assert corrected.attrs == locs.attrs
    corrected.iloc[0, corrected.columns.get_loc("x")] = -999
    pd.testing.assert_frame_equal(locs, before)
