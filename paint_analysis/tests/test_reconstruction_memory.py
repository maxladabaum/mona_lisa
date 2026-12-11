"""Rebuilds must avoid duplicate coordinate buffers and exhausted swap space."""
from types import SimpleNamespace
from unittest.mock import Mock
import gc
import tracemalloc
import weakref

import numpy as np
import pytest

import origami_composite as composite
from test_composite_export_progress import window_method
from test_origami_composite import footprint, mapping, payload, settings


def test_source_filter_peak_is_close_to_one_retained_coordinate_array(monkeypatch):
    monkeypatch.setattr(composite, 'check_reconstruction_disk_headroom', lambda: None)
    source = np.tile([6., 2.], (400_000, 1))
    gc.collect()
    tracemalloc.start()
    try:
        retained = composite._reconstruction_source(
            source, dict(a=payload([footprint()])), ['a'], settings(), chunk_size=2048)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    np.testing.assert_array_equal(retained, source)
    # Allow bounded scan temporaries and packed masks, but not a second copy
    # of all retained points (the previous chunks + concatenate path).
    assert peak < retained.nbytes * 1.5


def test_extraction_buffers_released_before_final_image_processing(monkeypatch):
    original_source = composite._reconstruction_source
    original_orientation = composite._orient_composite_raster
    references = []

    def capture_source(*args, **kwargs):
        selected = original_source(*args, **kwargs)
        references.append(weakref.ref(selected))
        return selected

    def check_orientation(*args, **kwargs):
        assert references and all(ref() is None for ref in references)
        return original_orientation(*args, **kwargs)

    monkeypatch.setattr(composite, '_reconstruction_source', capture_source)
    monkeypatch.setattr(composite, '_orient_composite_raster', check_orientation)
    composite.reconstruct_composite(np.array([[6., 2.]]), dict(a=payload([footprint()])),
                                    dict(a=mapping()), settings())


@pytest.mark.parametrize('free, should_stop', [(221_134_848, True), (4 * 1024 ** 3, False)])
def test_startup_disk_headroom(monkeypatch, free, should_stop):
    monkeypatch.setattr(composite.sys, 'platform', 'darwin')
    monkeypatch.setattr(composite.shutil, 'disk_usage', lambda path: SimpleNamespace(free=free))
    if should_stop:
        with pytest.raises(RuntimeError, match='Free startup-disk space and retry'):
            composite.check_reconstruction_disk_headroom()
    else:
        composite.check_reconstruction_disk_headroom()


def test_disk_headroom_checked_again_before_allocating_retained_coordinates(monkeypatch):
    check = Mock(side_effect=[None, RuntimeError('swap space exhausted')])
    monkeypatch.setattr(composite, 'check_reconstruction_disk_headroom', check)
    monkeypatch.setattr(composite.time, 'monotonic', lambda: 0.)
    with pytest.raises(RuntimeError, match='swap space exhausted'):
        composite._reconstruction_source(np.array([[6., 2.]]), dict(a=payload([footprint()])),
                                         ['a'], settings())
    assert check.call_count == 2


@pytest.mark.parametrize('low_disk', [False, True])
def test_rebuild_releases_previous_preview_only_after_preflight(low_disk):
    previous = object()
    source = np.array([[6., 2.]])
    results = dict(a=payload([footprint()]))
    owner = SimpleNamespace(origami_identification_running=False, origami_identification_baseline=None,
                            origami_multi_template_results=results, origami_source_points_nm=source,
                            origami_multi_template_unclassified_count=0, origami_loaded_source_path='source.csv')
    window = SimpleNamespace(busy=False, data_owner=owner, status=Mock(), update_idletasks=Mock(),
                             settings=settings, rows={'a': {}}, mapping_values=lambda: dict(a=mapping()),
                             configuration=lambda: {}, reconstruction_mode=SimpleNamespace(get=lambda: 'overlay'),
                             batch_manifest=None, result=previous, result_inputs=(results, source),
                             figure=Mock(), canvas=Mock())
    thread = Mock()

    def start_worker():
        assert window.result is None and window.result_inputs is None
        window.figure.clear.assert_called_once()
        window.canvas.draw_idle.assert_called_once()

    thread.return_value.start.side_effect = start_worker
    disk_check = Mock(side_effect=RuntimeError('swap space exhausted') if low_disk else None)
    errors = Mock()
    collect = Mock()
    build = window_method('build', dict(record_diagnostic=Mock(), MODES=['overlay'],
        reconstruction_mapping_issues=composite.reconstruction_mapping_issues,
        check_reconstruction_disk_headroom=disk_check, gc=SimpleNamespace(collect=collect),
        threading=SimpleNamespace(Thread=thread), messagebox=SimpleNamespace(showerror=errors)))
    build(window)
    if low_disk:
        assert window.result is previous and not window.busy
        window.figure.clear.assert_not_called()
        thread.assert_not_called()
        errors.assert_called_once()
    else:
        assert window.busy
        collect.assert_called_once()
        thread.return_value.start.assert_called_once()
        errors.assert_not_called()
