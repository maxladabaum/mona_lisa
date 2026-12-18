import numpy as np
import pytest
from scipy.ndimage import gaussian_filter
from origami_analysis import render_localization_preview


def test_chunked_mapped_preview_matches_full_histogram(tmp_path):
    points = np.lib.format.open_memmap(tmp_path / 'points.npy', mode='w+', dtype=np.float32, shape=(250_003, 2))
    points[:] = np.random.default_rng(13).uniform(-30, 60, points.shape)
    points[100_000] = (np.nan, 2)
    points[200_000] = (3, np.inf)
    points[0] = (-30, -30)
    points[-1] = (60, 60)
    original = np.histogram2d
    finite = np.asarray(points)[np.isfinite(points).all(axis=1)]
    density, _, _ = original(finite[:, 0], finite[:, 1], bins=(90, 90), range=((-30,60),(-30,60)))
    density = gaussian_filter(density, sigma=1, mode='constant')
    expected = np.clip(density.T / (density.max() * .5), 0, 1)
    actual = render_localization_preview(points)
    np.testing.assert_allclose(actual['contrast'], expected)
    assert actual['extent'] == (-30, 60, -30, 60)


def test_large_mapped_source_has_bounded_python_allocations(tmp_path):
    import tracemalloc
    points = np.lib.format.open_memmap(tmp_path / 'large.npy', mode='w+', dtype=np.float32, shape=(2_000_000, 2))
    points[:] = 1
    tracemalloc.start()
    try:
        preview = render_localization_preview(points, max_pixels=100)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 16_000_000, f'Preview allocated {peak} bytes for a mapped source'
    assert preview['contrast'].size <= 100


def test_degenerate_and_elongated_extents_respect_pixel_limit():
    result = render_localization_preview(np.array([[0, 0], [1e7, 0]]), max_pixels=50, blur_nm=0)
    assert result['contrast'].size <= 50
    assert np.isfinite(result['contrast']).all()
    assert result['extent'][3] > result['extent'][2]
    with pytest.raises(ValueError, match='finite'):
        render_localization_preview(np.array([[np.nan, 0]]))


def test_preview_cache_reuses_views_without_retaining_source(monkeypatch):
    import gc
    import weakref
    from types import SimpleNamespace
    from unittest.mock import Mock
    import paint_analysis_gui as gui
    pixel = Mock(return_value=1.)
    app = SimpleNamespace(origami_preview_pixel_nm=SimpleNamespace(get=pixel),
                          origami_identification_generation=1)
    render = Mock(wraps=render_localization_preview)
    monkeypatch.setattr(gui, 'render_localization_preview', render)
    points = np.arange(100., dtype=float).reshape(50, 2).copy()
    reference = weakref.ref(points)
    first = gui.PaintAnalysisApp._current_source_preview(app, points.view())
    assert gui.PaintAnalysisApp._current_source_preview(app, points.view()) is first
    assert render.call_count == 1
    pixel.return_value = 2.
    gui.PaintAnalysisApp._current_source_preview(app, points)
    assert render.call_count == 2
    app.origami_identification_generation += 1
    gui.PaintAnalysisApp._current_source_preview(app, points)
    assert render.call_count == 3
    gui.PaintAnalysisApp._current_source_preview(app, points[:10])
    assert render.call_count == 4
    # The mock retains its arguments; clear those before testing ownership.
    render.reset_mock()
    del points
    gc.collect()
    assert reference() is None


@pytest.mark.parametrize('pixel_nm', [0.1, 0.3, 1.0])
def test_preview_matches_histogram_at_fractional_edges(pixel_nm):
    edges = np.linspace(-pixel_nm * 5, pixel_nm * 7, 13)
    x = np.concatenate([edges, np.nextafter(edges, -np.inf), np.nextafter(edges, np.inf)])
    points = np.column_stack([x, x[::-1]])
    actual = render_localization_preview(points, pixel_size_nm=pixel_nm, blur_nm=0)
    x0, x1, y0, y1 = actual['extent']
    height, width = actual['contrast'].shape
    counts, _, _ = np.histogram2d(points[:, 0], points[:, 1], bins=(width, height),
                                 range=((x0, x1), (y0, y1)))
    np.testing.assert_array_equal(actual['contrast'], np.clip(counts.T / (counts.max() * .5), 0, 1))
