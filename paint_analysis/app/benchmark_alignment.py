"""Synthetic custom-template alignment benchmark; never reads experimental data."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.ndimage import gaussian_filter

from alignment_parallel import alignment_worker_count, shutdown_alignment_workers
from origami_analysis import _align_regions_by_image_correlation, ideal_grid_points


def synthetic_alignment(candidates=50):
    rng = np.random.default_rng(42)
    grid = ideal_grid_points(8, 12, 10., 6.)
    indices = np.unique(np.r_[np.arange(12), np.arange(0, 96, 12)])
    sites = grid[indices]
    occupied = np.unique(np.r_[indices, [30, 31, 42, 43, 55, 67]])
    template = np.zeros((43, 111))
    template[(sites[:, 1] + 21).astype(int), (sites[:, 0] + 55).astype(int)] = 1
    template = gaussian_filter(template, .7)
    regions = []
    for index in range(candidates):
        angle = np.deg2rad(13 + index * 21)
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        points = np.repeat(grid[occupied], 8, axis=0)
        points += rng.normal(0, .8, points.shape)
        regions.append(points @ rotation.T + [index * 200, 100])
    options = dict(
        rectangle_width_nm=130., rectangle_height_nm=62., requested_pixel_nm=1.,
        iterations=3, template_points_nm=sites, template_image=template,
        template_pixel_size_x_nm=1., template_pixel_size_y_nm=1.,
        template_spacing_x_nm=10., template_spacing_y_nm=6.,
        template_active_width_nm=110., template_active_height_nm=42.,
        max_patch_pixels=128, sparse_pose_site_count=1, sparse_site_radius_nm=7.5,
        sparse_min_site_localizations=5, refinement_grid_points_nm=grid,
        orientation_check=True,
    )
    return regions, options


def assert_alignment_equal(expected, actual):
    """Check geometry, pixels, orientation decisions and all pose-history records."""
    if isinstance(expected, dict):
        assert expected.keys() == actual.keys()
        for key in expected:
            assert_alignment_equal(expected[key], actual[key])
    elif isinstance(expected, (tuple, list)):
        assert len(expected) == len(actual)
        for left, right in zip(expected, actual):
            assert_alignment_equal(left, right)
    elif isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(expected, actual)
    else:
        assert expected == actual


def run_alignment(regions, options):
    outputs = dict(aligned_image_output=[], orientation_output=[], pose_history_output=[])
    result = _align_regions_by_image_correlation(regions, **options, **outputs)
    return result, outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=int, default=50)
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.candidates < 8 or args.repeats < 1 or not args.workers or min(args.workers) < 1:
        parser.error("Use at least 8 candidates, 1 repeat, and positive worker counts.")
    regions, options = synthetic_alignment(args.candidates)
    report = dict(synthetic_only=True, candidates=len(regions),
                  localizations_per_candidate=len(regions[0]), cpu_count=os.cpu_count(), timings=[])
    original = os.environ.get("PAINT_ALIGNMENT_WORKERS")
    try:
        os.environ["PAINT_ALIGNMENT_WORKERS"] = "1"
        expected = run_alignment(regions, options)
        for workers in args.workers:
            shutdown_alignment_workers()
            os.environ["PAINT_ALIGNMENT_WORKERS"] = str(workers)
            start = time.perf_counter()
            actual = run_alignment(regions, options)
            cold_seconds = time.perf_counter() - start
            assert_alignment_equal(expected, actual)
            seconds = []
            for _ in range(args.repeats):
                start = time.perf_counter()
                actual = run_alignment(regions, options)
                seconds.append(time.perf_counter() - start)
                assert_alignment_equal(expected, actual)
            row = dict(requested_workers=workers, workers=alignment_worker_count(),
                       first_call_seconds=cold_seconds, warm_seconds=seconds,
                       median_seconds=float(np.median(seconds)), parity="exact")
            report["timings"].append(row)
            print(json.dumps(row), flush=True)
    finally:
        shutdown_alignment_workers()
        if original is None:
            os.environ.pop("PAINT_ALIGNMENT_WORKERS", None)
        else:
            os.environ["PAINT_ALIGNMENT_WORKERS"] = original
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
