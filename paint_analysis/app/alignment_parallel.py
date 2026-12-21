"""Bounded, reusable process workers for independent origami pose fits."""
from __future__ import annotations

import atexit
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from functools import wraps
import multiprocessing
import os
import sys
import threading
import warnings

import numpy as np


MIN_PARALLEL_CANDIDATES = 8
_pool = None
_pool_workers = 0
_pool_lock = threading.Lock()
_thread_limits = None
_OUTPUTS = ("aligned_image_output", "orientation_output", "pose_history_output")


def alignment_worker_count():
    """Leave a core for the GUI; avoid nested pools and unsafe interactive spawn."""
    if multiprocessing.current_process().name != "MainProcess":
        return 1
    main_path = getattr(sys.modules.get("__main__"), "__file__", None)
    if not main_path or main_path.startswith("<"):
        return 1
    available = max(1, (os.cpu_count() or 1) - 1)
    setting = os.environ.get("PAINT_ALIGNMENT_WORKERS")
    if setting is None:
        return min(4, available)
    try:
        requested = int(setting)
    except ValueError:
        raise ValueError("PAINT_ALIGNMENT_WORKERS must be a positive integer (1 disables parallel alignment).") from None
    if requested < 1:
        raise ValueError("PAINT_ALIGNMENT_WORKERS must be a positive integer (1 disables parallel alignment).")
    return min(requested, available)


def _initialize_worker():
    # A process already owns a CPU core. BLAS/OpenMP must not each start their
    # own full-size pool. Retain the controller for the lifetime of the worker.
    import origami_analysis  # Load NumPy AND SciPy's native libraries before limiting them.
    from threadpoolctl import threadpool_limits

    global _thread_limits
    _thread_limits = threadpool_limits(limits=1)


def shutdown_alignment_workers():
    """Release idle workers (also useful to benchmark cold startup explicitly)."""
    global _pool, _pool_workers
    with _pool_lock:
        pool, _pool = _pool, None
        _pool_workers = 0
    if pool is not None:
        pool.shutdown(wait=True, cancel_futures=True)


atexit.register(shutdown_alignment_workers)


def _get_pool(workers):
    global _pool, _pool_workers
    with _pool_lock:
        if _pool is not None and _pool_workers != workers:
            _pool.shutdown(wait=True, cancel_futures=True)
            _pool = None
        if _pool is None:
            # Never fork the Tk/scientific-library threads of the GUI process.
            _pool = ProcessPoolExecutor(
                max_workers=workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_initialize_worker,
            )
            _pool_workers = workers
        return _pool


def _align_batch(regions, options, requested_outputs):
    # Import in the child: no GUI objects, full source tables, callbacks, or
    # parent-owned caches cross the process boundary. Child dispatch is serial.
    from origami_analysis import _align_regions_by_image_correlation
    import classification_compute as compute

    outputs = {key: [] for key in requested_outputs}
    with compute.use_mode("cpu"):
        result = _align_regions_by_image_correlation(regions, **options, **outputs)
    return result, outputs


def _run_parallel(regions, options, requested_outputs, progress, workers):
    pool = _get_pool(workers)
    count = len(regions)
    # Small batches balance expensive retries while amortizing serialization.
    batch_size = min(4, max(1, (count + workers * 4 - 1) // (workers * 4)))
    batches = iter(range(0, count, batch_size))
    pending, completed = {}, {}
    finished = 0

    def submit_next():
        start = next(batches, None)
        if start is None:
            return False
        stop = min(count, start + batch_size)
        future = pool.submit(_align_batch, regions[start:stop], options, requested_outputs)
        pending[future] = (start, stop)
        return True

    try:
        if progress:
            progress(15.0, f"Aligning {count:,} candidates with {workers} CPU workers…")
        for _ in range(2 * workers):
            if not submit_next():
                break
        while pending:
            ready, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in ready:
                start, stop = pending.pop(future)
                completed[start] = future.result()
                finished += stop - start
                if progress:
                    progress(15.0 + 60.0 * finished / count,
                             f"Parallel alignment: {finished:,}/{count:,} candidates "
                             f"complete ({workers} CPU workers)…")
                submit_next()
    finally:
        for future in pending:
            future.cancel()

    ordered = [completed[start] for start in sorted(completed)]
    results = [item[0] for item in ordered]
    merged = (
        [region for result in results for region in result[0]],
        *(np.concatenate([result[index] for result in results], axis=0) for index in range(1, 5)),
        results[0][5], results[0][6],
    )
    outputs = {key: [entry for _, output in ordered for entry in output[key]]
               for key in requested_outputs}
    return merged, outputs


def parallel_alignment(function):
    """Dispatch whole candidate fits, preserving the serial algorithm/signature."""
    @wraps(function)
    def wrapped(regions, **kwargs):
        import classification_compute as compute

        workers = alignment_worker_count()
        if len(regions) < MIN_PARALLEL_CANDIDATES or workers == 1 or compute.mode() == "reference":
            return function(regions, **kwargs)
        options = dict(kwargs)
        progress = options.pop("progress_callback", None)
        # Cache keys contain parent object IDs. The serial path still uses its
        # existing thumbnail cache; parallel workers receive only small batches.
        options.pop("candidate_image_cache", None)
        outputs = {key: options.pop(key, None) for key in _OUTPUTS}
        requested = tuple(key for key, output in outputs.items() if output is not None)
        compute._log({"event": "parallel_alignment", "candidates": len(regions), "workers": workers})
        try:
            result, batch_outputs = _run_parallel(regions, options, requested, progress, workers)
        except (BrokenProcessPool, OSError) as exc:
            # Commit no partial output. Resource/startup failures can safely
            # retry serially; numerical/programming errors still propagate.
            shutdown_alignment_workers()
            warnings.warn(f"Parallel alignment unavailable; retrying serially: {exc}", RuntimeWarning)
            if progress:
                progress(15.0, "Parallel workers unavailable; retrying alignment serially…")
            return function(regions, **kwargs)
        for key in requested:
            outputs[key].extend(batch_outputs[key])
        return result

    return wrapped
