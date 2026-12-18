"""Parallel CSV parsing without a second full localization-table copy."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

try:
    import pyarrow as pa
    import pyarrow.csv as arrow_csv
except ImportError:
    pa = None
    arrow_csv = None

CSV_READ_BLOCK_SIZE = 1024 * 1024


class _ProgressReader:
    """Report bytes read by Arrow's input thread, without rescanning the file."""

    mode = "rb"

    def __init__(self, handle, size, callback):
        self.handle = handle
        self.size = max(1, size)
        self.callback = callback
        self.bytes_read = 0
        self.last_percent = -1

    @property
    def closed(self):
        return self.handle.closed

    def readable(self):
        return True

    def read(self, size=-1):
        data = self.handle.read(size)
        self.bytes_read += len(data)
        if data and self.callback is not None:
            fraction = min(1.0, self.bytes_read / self.size)
            percent = int(100 * fraction)
            # Avoid flooding the GUI queue with thousands of block updates.
            if percent > self.last_percent:
                self.last_percent = percent
                self.callback(83.0 * fraction, f"Loading CSV localizations: {percent}%")
        return data


def read_csv_arrow(
    path: Path,
    selected: dict[str, tuple[str, bool]],
    pixelsize: float,
    progress_callback: Callable[[float, str], None] | None = None,
) -> pd.DataFrame:
    """Read selected numeric columns in parallel, then consume their buffers.

    Arrow retains only selected columns. Consume one column at a time instead of
    combining the entire table or calling to_pandas(), both of which can briefly
    hold a second full table. The resulting NumPy arrays are writable, as required
    by downstream drift correction. Frame IDs need float64 until validation so
    integers above 2**24 aren't rounded before conversion to uint32.
    """
    column_types = {
        source: pa.float64() if target == "frame" else pa.float32()
        for source, (target, _is_nm) in selected.items()
    }
    # Match pandas' default missing-value spellings, including quoted values.
    null_values = arrow_csv.ConvertOptions().null_values + ["None", "<NA>"]
    with path.open("rb") as handle:
        table = arrow_csv.read_csv(
            _ProgressReader(handle, path.stat().st_size, progress_callback),
            read_options=arrow_csv.ReadOptions(use_threads=True, block_size=CSV_READ_BLOCK_SIZE),
            parse_options=arrow_csv.ParseOptions(newlines_in_values=True),
            convert_options=arrow_csv.ConvertOptions(
                include_columns=list(selected), column_types=column_types,
                null_values=null_values,
            ),
        )

    arrays = {}
    row_count = table.num_rows
    for index, (source, (target, is_nm)) in enumerate(selected.items()):
        column = table.column(0)
        table = table.remove_column(0)
        values = np.empty(row_count, dtype=np.float64 if target == "frame" else np.float32)
        offset = 0
        for chunk in column.iterchunks():
            end = offset + len(chunk)
            values[offset:end] = chunk.to_numpy(zero_copy_only=False)
            offset = end
        if is_nm:
            np.divide(values, np.float32(pixelsize), out=values)
        arrays[target] = values
        del column
        # Arrow and NumPy use separate allocators. Return freed Arrow pages so
        # they don't stay resident alongside the new writable NumPy arrays.
        pa.default_memory_pool().release_unused()
        if progress_callback is not None:
            progress_callback(
                83.0 + 10.0 * (index + 1) / len(selected),
                f"Preparing CSV localizations: {row_count:,} rows ({source})",
            )
    return pd.DataFrame(arrays, copy=False)
