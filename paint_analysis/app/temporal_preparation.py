"""Bounded, measurable preparation of read-only temporal plot inputs."""
from copy import deepcopy

import numpy as np
import pandas as pd


def prepare_temporal_localizations(locs, roi_nm, pixelsize_nm, start, end,
                                   progress_callback, *, chunk_rows=500_000):
    """Filter once, reporting actual scan/copy work; reuse an unchanged table.

    The caller must treat the returned table as read-only, since an unrestricted
    selection shares the source. Filtered selections own their columns.
    """
    if chunk_rows <= 0:
        raise ValueError("Preparation chunk size must be positive.")
    if roi_nm is None and start is None and end is None:
        progress_callback(100., f"Prepared {len(locs):,} localizations (using loaded data)")
        return locs
    if roi_nm is not None:
        x0, x1 = sorted(np.asarray(roi_nm[:2]) / pixelsize_nm)
        y0, y1 = sorted(np.asarray(roi_nm[2:]) / pixelsize_nm)
    progress_callback(0., f"Selecting localizations: 0/{len(locs):,} rows")
    positions = []
    for left in range(0, len(locs), chunk_rows):
        right = min(left + chunk_rows, len(locs))
        mask = np.ones(right - left, dtype=bool)
        if roi_nm is not None:
            x = locs["x"].iloc[left:right].to_numpy(copy=False)
            y = locs["y"].iloc[left:right].to_numpy(copy=False)
            mask &= (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
        if start is not None or end is not None:
            frames = locs["frame"].iloc[left:right].to_numpy(copy=False)
            if start is not None:
                mask &= frames >= start
            if end is not None:
                mask &= frames <= end
        positions.append(np.flatnonzero(mask) + left)
        progress_callback(60. * right / len(locs),
                          f"Selecting localizations: {right:,}/{len(locs):,} rows")
    count = sum(len(part) for part in positions)
    if count == len(locs) or count == 0:
        progress_callback(100., f"Prepared {count:,} localizations")
        return locs if count else locs.iloc[:0]
    positions = np.concatenate(positions)
    index = locs.index.take(positions)
    columns = {}
    total = count * len(locs.columns)
    completed = 0
    for name in locs.columns:
        source = locs[name].to_numpy(copy=False)
        values = np.empty(count, dtype=source.dtype)
        for left in range(0, count, chunk_rows):
            right = min(left + chunk_rows, count)
            values[left:right] = source[positions[left:right]]
            completed += right - left
            progress_callback(60. + 40. * completed / total,
                              f"Preparing {name}: {right:,}/{count:,} selected rows")
        columns[name] = pd.Series(values, index=index, dtype=locs[name].dtype, copy=False)
    result = pd.DataFrame(columns, index=index, copy=False)
    result.columns = locs.columns.copy()
    result.attrs = deepcopy(locs.attrs)
    return result
