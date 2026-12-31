from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

import paint_analysis_gui as gui
from temporal_preparation import prepare_temporal_localizations


@pytest.mark.parametrize("chunk_rows", [1, 3, 100])
def test_chunked_roi_and_frame_preparation_preserves_data_and_reports_real_counts(chunk_rows):
    raw = pd.DataFrame({
        "frame": np.array([7, 0, 1, 2, 3, 4, 5, 6], dtype=np.uint32),
        "x": np.arange(8, dtype=np.float32), "y": np.full(8, 2., dtype=np.float32),
        "photons": np.arange(8, dtype=np.int32) * 100,
    }, index=pd.Index(np.arange(8) + 30, name="localization"))
    raw.attrs = {"source": "original"}
    before = raw.copy(deep=True)
    updates = []
    result = prepare_temporal_localizations(raw, (500., 100., 300., 100.), 100., 2, 4,
                                            lambda percent, message: updates.append((percent, message)),
                                            chunk_rows=chunk_rows)
    pd.testing.assert_frame_equal(result, raw.iloc[3:6])
    assert updates[0][0] == 0.
    assert updates[-1][0] == 100.
    assert [p for p, _ in updates] == sorted(p for p, _ in updates)
    assert any("8/8 rows" in message for _, message in updates)
    if chunk_rows < 8:
        assert any(0 < p < 60 for p, _ in updates)
    assert any(60 < p < 100 for p, _ in updates)
    result.iloc[0, 1] = -100
    pd.testing.assert_frame_equal(raw, before)


@pytest.mark.parametrize("start,end", [(None, None), (0, 9)])
def test_unrestricted_preparation_reuses_source_without_full_copies(start, end):
    raw = pd.DataFrame({"frame": np.arange(10), "x": np.ones(10), "y": np.ones(10)})
    updates = []
    result = prepare_temporal_localizations(raw, None, 100., start, end,
                                            lambda *args: updates.append(args), chunk_rows=2)
    assert result is raw
    assert updates[-1][0] == 100.


def test_empty_selection_finishes_with_original_schema():
    raw = pd.DataFrame({"frame": np.arange(10, dtype=np.uint32), "x": np.ones(10), "y": np.ones(10)})
    updates = []
    result = prepare_temporal_localizations(raw, None, 100., 20, None,
                                            lambda *args: updates.append(args), chunk_rows=2)
    pd.testing.assert_frame_equal(result, raw.iloc[:0])
    assert updates[-1] == (100., "Prepared 0 localizations")


@pytest.mark.parametrize("stat,expected", [("mean", 11.), ("median", 3.), ("IQR mean", 8. / 3.)])
def test_window_gather_preserves_metric_statistics_and_source(stat, expected):
    raw = pd.DataFrame({"frame": [3, 0, 2, 1, 7], "photons": [36., 2., 4., 2., 10.]})
    # First window values sorted: 2, 2, 4, 36. The inclusive IQR retains 2, 2, 4.
    before = raw.copy(deep=True)
    app = SimpleNamespace(exposure_ms=Mock(get=lambda: 100.), link_radius_nm=Mock(get=lambda: 100.),
                          max_gap_frames=Mock(get=lambda: 1), _worker_status=Mock())
    updates = []
    result = gui.PaintAnalysisApp._temporal_series_for_locs(
        app, raw, "photons", stat, 4, 4, 100., progress_start=20., progress_span=79.,
        progress_callback=lambda *args: updates.append(args))
    np.testing.assert_array_equal(result["values"], [expected, 10.])
    np.testing.assert_array_equal(result["counts"], [4, 1])
    assert updates[0][0] == 20.
    assert updates[-1][0] == 99.
    pd.testing.assert_frame_equal(raw, before)


@pytest.mark.parametrize("cached_roi,use_roi,expected_roi", [(None, True, (0, 100, 0, 100)),
                                                           ((0, 100, 0, 100), True, None),
                                                           (None, False, None)])
def test_cached_events_use_measurable_preparation_without_eager_copy(cached_roi, use_roi, expected_roi):
    raw = pd.DataFrame({"frame": [1], "x": [1.], "y": [1.]})
    app = SimpleNamespace(linked_locs=raw, linked_params=(1,), _current_linked_params=lambda: (1,),
                          linked_roi_nm=cached_roi, roi_nm=(0, 100, 0, 100),
                          _same_roi=lambda a, b: a == b)
    prepare = Mock(side_effect=lambda source, roi: source)
    result, _ = gui.PaintAnalysisApp._cached_linked_events_for_scope(
        app, use_roi, 100., selection_callback=prepare)
    assert result is raw
    assert prepare.call_args.args[0] is raw
    assert prepare.call_args.args[1] == expected_roi
