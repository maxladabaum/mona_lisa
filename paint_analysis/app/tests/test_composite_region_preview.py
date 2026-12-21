import queue
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial import cKDTree

from origami_composite import image_region_preview_points, RegionPreviewCancelled, _progress_heartbeat, pose_basis
from test_origami_composite import footprint, settings, payload
from test_composite_export_progress import window_method
from test_composite_session import Variable


def test_chunk_scan_matches_old_spatial_query_for_rotated_example(tmp_path):
    rng = np.random.default_rng(182)
    source = np.memmap(tmp_path / 'source.dat', mode='w+', shape=(10003, 2), dtype=np.float32)
    source[:] = rng.uniform(-30, 30, source.shape)
    source[-2:] = [6, 2]  # preserve duplicate localizations
    corners = footprint((2, -3), 73)
    grid = np.array([[-3, -2], [3, 2]])
    cfg = settings()
    messages = []
    actual, count = image_region_preview_points(source, corners, grid, cfg, messages.append,
                                                chunk_size=137, max_points=len(source))
    center, basis = pose_basis(corners)
    radius = max(np.linalg.norm(grid, axis=1).max(), np.hypot(cfg.left_nm, cfg.top_nm) + np.hypot(cfg.width_nm, cfg.height_nm))
    ids = sorted(cKDTree(source).query_ball_point(center, radius))
    expected = (source[ids] - center) @ basis
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)
    assert count == len(ids)
    assert '100%' in messages[-1]


def test_dense_preview_is_bounded_reproducible_and_counts_all_matches():
    source = np.random.default_rng(83).uniform(-1, 1, (12345, 2))
    args = (source, footprint(), np.array([[0., 0.]]), settings())
    first, count = image_region_preview_points(*args, max_points=100, chunk_size=137)
    second, other_count = image_region_preview_points(*args, max_points=100, chunk_size=137)
    assert first.shape == (100, 2)
    assert count == other_count == len(source)
    np.testing.assert_array_equal(first, second)
    source_points = set(map(tuple, source))
    assert all(tuple(point) in source_points for point in first)


def test_preview_stops_between_chunks_and_rejects_nonfinite_source():
    source = np.zeros((301, 2))
    cancelled = threading.Event()
    def progress(text):
        if '100/301' in text:
            cancelled.set()
    with pytest.raises(RegionPreviewCancelled):
        image_region_preview_points(source, footprint(), np.zeros((1, 2)), settings(), progress,
                                    cancelled.is_set, chunk_size=100)
    source[-1] = np.nan
    with pytest.raises(ValueError, match='finite'):
        image_region_preview_points(source, footprint(), np.zeros((1, 2)), settings(), chunk_size=100)


@pytest.mark.parametrize('cancel', [False, True])
def test_preview_uses_only_selected_saved_crop_and_template_geometry(cancel):
    entered, release = threading.Event(), threading.Event()
    threads, shown = [], []
    a = payload([footprint()], [False])
    b = payload([footprint()], [True])
    a['params'] = {'grid': np.array([[100., 100.]])}
    b['params'] = {'grid': np.array([[2., 2.]])}
    class UnreadableAcquisition:
        def __array__(self, *args, **kwargs):
            raise AssertionError('Preview accessed the full acquisition')

        def __getitem__(self, key):
            raise AssertionError('Preview read acquisition rows')
    source = UnreadableAcquisition()
    saved_crop = np.array([[6., 2.]])
    b['picks'].regions = [saved_crop]
    results = dict(a=a, b=b)
    data = SimpleNamespace(origami_multi_template_results=results, origami_source_points_nm=source)
    window = SimpleNamespace(busy=False, preview_cancel=None, _closed=False, data_owner=data,
                             settings=settings, first_params=lambda: a['params'], full_grid=lambda params: params['grid'],
                             events=queue.Queue(), status=Variable(''), after=lambda *args: None, poll=lambda: None,
                             show_region_preview=shown.append)
    def exclusions(results, report):
        assert list(results) == ['b']
        return dict(b=np.array([[3., 3.]]))
    window.exclusions = exclusions
    def scan(source, corners, grid, cfg, report, cancelled):
        assert source is saved_crop
        np.testing.assert_array_equal(grid, b['params']['grid'])
        entered.set()
        assert release.wait(2)
        if cancelled():
            raise RegionPreviewCancelled()
        return source.copy(), len(source)
    def make_thread(**kwargs):
        thread = threading.Thread(**kwargs)
        threads.append(thread)
        return thread
    namespace = dict(threading=SimpleNamespace(Event=threading.Event, Thread=make_thread), np=np,
                     _progress_heartbeat=_progress_heartbeat, image_region_preview_points=scan,
                     RegionPreviewCancelled=RegionPreviewCancelled,
                     messagebox=SimpleNamespace(showerror=lambda *args, **kwargs: pytest.fail(str(args))))
    preview = window_method('preview_region', namespace)
    try:
        preview(window)
        assert entered.wait(2)
        assert window.busy  # click handler returned while crop preparation is blocked
        if cancel:
            window_method('cancel_region_preview', {})(window)
    finally:
        release.set()
        for thread in threads:
            thread.join(2)
    poll = window_method('poll', dict(queue=queue, record_diagnostic=lambda *args, **kwargs: None,
                                     messagebox=namespace['messagebox']))
    poll(window)
    assert not window.busy and window.preview_cancel is None
    if cancel:
        assert not shown and 'cancelled' in window.status.get()
    else:
        assert shown[0]['example'] == 'b'
        assert shown[0]['has_saved_crop']
        np.testing.assert_array_equal(shown[0]['sites'], [[3., 3.]])


def test_pose_only_reconstruction_preview_does_not_read_source_or_sample_points():
    class UnreadableAcquisition:
        def __array__(self, *args, **kwargs):
            raise AssertionError('Preview scanned source coordinates')

        def __getitem__(self, key):
            raise AssertionError('Preview read source coordinates')
    result = payload([footprint()])  # Standalone reconstructions retain poses, not crops.
    result['params'] = {'grid': np.array([[2., 2.]])}
    results = {'A': result}
    window = SimpleNamespace(busy=False, preview_cancel=None, _closed=False,
        data_owner=SimpleNamespace(origami_multi_template_results=results,
                                   origami_source_points_nm=UnreadableAcquisition()),
        settings=settings, first_params=lambda: result['params'],
        full_grid=lambda params: params['grid'],
        exclusions=lambda values, report: {'A': np.array([[3., 3.]])},
        events=queue.Queue(), status=Variable(''))
    def fail(*args, **kwargs):
        pytest.fail('Pose-only preview tried to scan localizations')
    namespace = dict(threading=SimpleNamespace(Event=threading.Event,
                         Thread=lambda target, **kw: SimpleNamespace(start=target)),
                     np=np, _progress_heartbeat=_progress_heartbeat,
                     image_region_preview_points=fail, RegionPreviewCancelled=RegionPreviewCancelled,
                     messagebox=SimpleNamespace(showerror=fail))
    window_method('preview_region', namespace)(window)
    events = []
    while not window.events.empty():
        events.append(window.events.get_nowait())
    assert not any(kind == 'preview_error' for kind, _ in events)
    preview = next(value for kind, value in events if kind == 'region_preview')
    assert preview['example'] == 'A' and not preview['has_saved_crop']
    assert preview['points'].shape == (0, 2) and preview['count'] == 0
    np.testing.assert_array_equal(preview['grid'], [[2., 2.]])
    np.testing.assert_array_equal(preview['sites'], [[3., 3.]])


def test_stale_preview_is_not_displayed():
    cfg = settings()
    data = SimpleNamespace(origami_multi_template_results={}, origami_source_points_nm=np.zeros((1, 2)))
    window = SimpleNamespace(settings=lambda: cfg, data_owner=data, status=Variable(''))
    preview = dict(settings=cfg, results={}, source=data.origami_source_points_nm)
    method = window_method('show_region_preview', dict(tk=SimpleNamespace(TclError=RuntimeError)))
    method(window, preview)
    assert 'Inputs changed' in window.status.get()


@pytest.mark.parametrize('sigma,sites', [(1., [[5., 2.]]), (0., [[5., 2.]]), (1., [])])
def test_preview_gaussian_overlay_matches_exclusion_without_source_access(sigma, sites):
    from dataclasses import replace
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from origami_composite_ui import CompositeWindow
    from origami_composite import marker_exclusion_weights
    cfg = replace(settings(), exclusion_radius_nm=sigma)
    figure = Figure()
    data = SimpleNamespace(origami_multi_template_results={}, origami_source_points_nm=object())
    window = SimpleNamespace(settings=lambda: cfg, data_owner=data, status=Variable(''),
        figure=figure, canvas=FigureCanvasAgg(figure), update_idletasks=lambda: None,
        reveal_preview=lambda: None)
    preview = dict(settings=cfg, results=data.origami_multi_template_results,
        source=data.origami_source_points_nm, sites=np.asarray(sites).reshape(-1, 2),
        grid=np.array([[0., 0.], [8., 4.]]), points=np.empty((0, 2)),
        example=None, has_saved_crop=False)
    CompositeWindow.show_region_preview(window, preview)
    axis = figure.axes[0]
    if sigma and sites:
        overlay = axis.images[0]
        xmin, xmax, ymin, ymax = overlay.get_extent()
        rows, cols = overlay.get_array().shape
        xs = xmin + (np.arange(cols)+.5)*(xmax-xmin)/cols
        ys = ymin + (np.arange(rows)+.5)*(ymax-ymin)/rows
        xx, yy = np.meshgrid(xs, ys)
        expected = 1-marker_exclusion_weights(np.column_stack((xx.ravel(), yy.ravel())), sites, sigma)
        np.testing.assert_allclose(overlay.get_array(), expected.reshape(rows, cols))
        assert overlay.get_array().max() > .99
        assert figure.axes[1].get_ylabel() == 'Marker signal removed (Gaussian)'
    else:
        assert not axis.images
        assert len(figure.axes) == 1
        if not sigma:
            assert 'disabled' in axis.get_title()


@pytest.mark.parametrize('fixed_region', [False, True])
def test_restore_manifest_region_repairs_geometry_without_changing_other_controls(fixed_region, monkeypatch):
    from unittest.mock import Mock
    from origami_composite_ui import CompositeWindow
    import origami_composite_ui as ui
    from test_classification_design import design_fixture
    from origami_composite import image_region_defaults
    manifest, grid, params = design_fixture()
    before = dict(left_nm=-55, top_nm=70, width_nm=28, height_nm=140,
                  rotation_deg=90, sigma_nm=2, blend_width_nm=0, blend_height_nm=0)
    owner = SimpleNamespace(origami_multi_template_results={'Green': dict(params=params)})
    window = SimpleNamespace(busy=False, batch_manifest=manifest, data_owner=owner,
        geometry_settings={}, full_grid=lambda p: grid, variables={k: Variable(str(v)) for k, v in before.items()},
        reconstruction_owner=SimpleNamespace(reconstruction_region=before) if fixed_region else None,
        status=Variable(''), invalidate=Mock(), lift=Mock(), build=Mock())
    alert = Mock()
    monkeypatch.setattr(ui.messagebox, 'showerror', alert)
    restored = CompositeWindow.restore_manifest_region(window, rebuild=True)
    if fixed_region:
        assert not restored
        assert 'Open the original analysis' in alert.call_args.args[1]
        assert {k: float(v.get()) for k, v in window.variables.items()} == before
        window.build.assert_not_called()
    else:
        assert restored
        expected = image_region_defaults(manifest['geometry'], grid, params)
        for key in ('left_nm', 'top_nm', 'width_nm', 'height_nm'):
            assert float(window.variables[key].get()) == pytest.approx(expected[key])
        assert window.variables['rotation_deg'].get() == '90'
        assert window.variables['sigma_nm'].get() == '2'
        window.invalidate.assert_called_once()
        window.build.assert_called_once()
        alert.assert_not_called()
