"""Serial/parallel parity and process-boundary behavior for pose alignment."""
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
import multiprocessing
import os
from unittest import mock

import numpy as np
import pytest

import alignment_parallel as parallel
import classification_compute as compute
from benchmark_alignment import assert_alignment_equal, run_alignment, synthetic_alignment
from origami_analysis import _align_regions_by_image_correlation


@pytest.fixture(autouse=True)
def worker_setting(monkeypatch):
    # Exercise real subprocesses even on a one-/two-core CI host.
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    monkeypatch.setenv("PAINT_ALIGNMENT_WORKERS", "2")
    yield
    parallel.shutdown_alignment_workers()


@pytest.mark.parametrize("custom", [False, True])
def test_spawn_matches_serial_geometry_images_orientation_and_history(monkeypatch, custom):
    regions, options = synthetic_alignment(8)
    if not custom:
        options.pop("template_image")
    else:
        # Deliberately place a dark mask over a populated site to exercise the
        # expensive 180-degree retry, along with orientation and full-grid fits.
        options["alignment_dark_groups_nm"] = [dict(points_nm=[[-55., -21.]], mask_radius_nm=7.5)]
        options["max_dark_bright_ratio"] = 0.
    monkeypatch.setenv("PAINT_ALIGNMENT_WORKERS", "1")
    expected = run_alignment(regions, options)
    monkeypatch.setenv("PAINT_ALIGNMENT_WORKERS", "2")
    progress = []
    # The GUI calls alignment from a background thread, not the main thread.
    with ThreadPoolExecutor(max_workers=1) as caller:
        actual = caller.submit(
            run_alignment, regions,
            dict(options, progress_callback=lambda value, message: progress.append(value)),
        ).result(timeout=60)
    assert_alignment_equal(expected, actual)
    assert progress[-1] == 75
    assert progress == sorted(progress)
    assert parallel._pool is not None
    pool = parallel._pool
    # Repeated tiles reuse processes; output containers must not retain rows
    # from a previous tile or depend on completion order.
    repeated = run_alignment(list(reversed(regions)), options)
    assert parallel._pool is pool
    for left, right in zip(actual[0][0], reversed(repeated[0][0])):
        np.testing.assert_array_equal(left, right)
    if custom:
        assert any("180° bright refit" in entry["stage"]
                   for history in actual[1]["pose_history_output"] for entry in history)


def test_reference_and_small_inputs_stay_serial(monkeypatch):
    regions, options = synthetic_alignment(8)
    with mock.patch.object(parallel, "_run_parallel", side_effect=AssertionError("must stay serial")):
        _align_regions_by_image_correlation(regions[:1], **options)
        with compute.use_mode("reference"):
            _align_regions_by_image_correlation(regions, **options)


def test_worker_failure_falls_back_without_appending_partial_outputs(monkeypatch):
    regions, options = synthetic_alignment(8)
    monkeypatch.setenv("PAINT_ALIGNMENT_WORKERS", "1")
    expected = run_alignment(regions, options)
    monkeypatch.setenv("PAINT_ALIGNMENT_WORKERS", "2")
    with mock.patch.object(parallel, "_run_parallel", side_effect=BrokenProcessPool("test worker failure")):
        with pytest.warns(RuntimeWarning, match="retrying serially"):
            actual = run_alignment(regions, options)
    assert_alignment_equal(expected, actual)


def test_algorithm_errors_are_not_silently_retried():
    regions, options = synthetic_alignment(8)
    with mock.patch.object(parallel, "_run_parallel", side_effect=ValueError("invalid geometry")):
        with pytest.raises(ValueError, match="invalid geometry"):
            run_alignment(regions, options)


def test_worker_count_is_bounded_and_children_never_spawn(monkeypatch):
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    monkeypatch.delenv("PAINT_ALIGNMENT_WORKERS")
    assert parallel.alignment_worker_count() == 4
    monkeypatch.setenv("PAINT_ALIGNMENT_WORKERS", "40")
    assert parallel.alignment_worker_count() == 7
    monkeypatch.setenv("PAINT_ALIGNMENT_WORKERS", "1")
    assert parallel.alignment_worker_count() == 1
    monkeypatch.setenv("PAINT_ALIGNMENT_WORKERS", "bad")
    with pytest.raises(ValueError, match="positive integer"):
        parallel.alignment_worker_count()
    with mock.patch.object(multiprocessing, "current_process", return_value=mock.Mock(name="child")):
        assert parallel.alignment_worker_count() == 1


def test_dispatch_bounds_inflight_batches_and_restores_order():
    regions = [np.array([[float(index), 0.]]) for index in range(50)]
    pending, peak = [], 0

    class Executor:
        def submit(self, function, batch, options, requested):
            nonlocal peak
            future = Future()
            pending.append((future, batch))
            peak = max(peak, len(pending))
            return future

    def finish_last(futures, **kwargs):
        future, batch = pending.pop()
        values = np.array([region[0] for region in batch])
        future.set_result(((batch, values, values, values, values, 1., np.ones((2, 2))), {}))
        return {future}, set(futures) - {future}

    with mock.patch.object(parallel, "_get_pool", return_value=Executor()), mock.patch.object(parallel, "wait", side_effect=finish_last):
        result, outputs = parallel._run_parallel(regions, {}, (), None, 2)
    np.testing.assert_array_equal(result[1][:, 0], np.arange(50))
    assert peak <= 4
    assert outputs == {}
