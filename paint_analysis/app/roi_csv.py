"""Stream ROI CSV rows while preserving original text and numeric precision."""
from __future__ import annotations

from csv import reader as csv_reader

import numpy as np
import pandas as pd

import localization_csv


SOURCE_CHANGED = "The source CSV has changed since loading. Reload it before exporting."


def _csv_batches(path, columns, chunk_size, use_arrow):
    if not use_arrow:
        with pd.read_csv(path, dtype=str, keep_default_na=False, chunksize=chunk_size) as reader:
            yield from reader
        return
    pa = localization_csv.pa
    csv = localization_csv.arrow_csv
    # Arrow's skip_rows counts physical lines, including newlines within a
    # quoted header field. Read just the header to locate the first data row.
    with path.open("r", encoding="utf-8-sig", newline="") as header:
        reader = csv_reader(header)
        next(row for row in reader if any(field.strip() for field in row))
        header_lines = reader.line_num
    # All fields stay strings until after selection, preserving IDs, NA text,
    # and decimal formatting. Explicit names also preserve pandas' handling of
    # duplicate/unnamed source headers.
    with csv.open_csv(
        path,
        read_options=csv.ReadOptions(
            column_names=columns, skip_rows=header_lines,
            block_size=localization_csv.CSV_READ_BLOCK_SIZE,
        ),
        parse_options=csv.ParseOptions(newlines_in_values=True),
        convert_options=csv.ConvertOptions(
            column_types={name: pa.string() for name in columns},
            strings_can_be_null=False,
        ),
    ) as reader:
        for batch in reader:
            for start in range(0, len(batch), chunk_size):
                yield batch.slice(start, chunk_size)


def write_roi_csv_rows(
    source_path, output, *, locs, raw_locs, columns, mapped, coordinate_columns,
    roi_pixels, pixelsize, corrected, selected_indices, chunk_size, progress_callback,
):
    """Write data after the header, returning (row count, last saved frame).

    Both parsers stream bounded batches. Only retained coordinates are changed;
    all other CSV fields remain strings. Arrow handles parsing, row selection,
    and CSV formatting without a pandas object/string table for each batch.
    """
    use_arrow = localization_csv.arrow_csv is not None
    if use_arrow:
        import pyarrow.compute as pc
        pa = localization_csv.pa
        csv = localization_csv.arrow_csv
        missing = pa.array(csv.ConvertOptions().null_values + ["None", "<NA>"])
        write_options = csv.WriteOptions(include_header=False)

    # Avoid rebuilding a hash table of millions of selected indices per batch.
    # Loaded localization indices are integer row IDs, including cached tables.
    selected = None
    if selected_indices is not None:
        selected = selected_indices
        if not selected.is_monotonic_increasing:
            selected = selected.sort_values()
        selected = selected.to_numpy(copy=False)

    chunks = (_csv_batches(source_path, columns, chunk_size, use_arrow) if mapped else
              (locs.iloc[start:start + chunk_size] for start in range(0, len(locs), chunk_size)))
    count = offset = 0
    last_frame = -1
    x0, x1, y0, y1 = roi_pixels
    try:
        for chunk in chunks:
            if mapped:
                numeric = {}
                for axis in ("frame", "x", "y"):
                    name, is_nm = mapped[axis]
                    dtype = np.float64 if axis == "frame" else np.float32
                    if use_arrow:
                        text = pc.utf8_trim_whitespace(chunk.column(name))
                        text = pc.if_else(pc.is_in(text, value_set=missing), None, text)
                        try:
                            values = pc.cast(text, pa.from_numpy_dtype(dtype)).to_numpy(zero_copy_only=False)
                        except pa.ArrowInvalid as exc:
                            raise ValueError(SOURCE_CHANGED) from exc
                    else:
                        values = pd.to_numeric(chunk[name], errors="coerce").to_numpy(dtype=dtype)
                    if is_nm:
                        values = values / np.float32(pixelsize)
                    numeric[axis] = values
                valid = np.logical_and.reduce([np.isfinite(v) for v in numeric.values()])
                if not valid.all():
                    chunk = chunk.filter(pa.array(valid)) if use_arrow else chunk.loc[valid]
                raw = raw_locs.iloc[offset:offset + len(chunk)]
                for axis, values in numeric.items():
                    expected = values[valid]
                    if axis == "frame":
                        expected = expected.astype(np.uint32)
                    if not np.array_equal(raw[axis].to_numpy(), expected):
                        raise ValueError(SOURCE_CHANGED)

            current = locs.iloc[offset:offset + len(chunk)]
            x = current["x"].to_numpy(copy=False)
            y = current["y"].to_numpy(copy=False)
            mask = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
            if selected is not None:
                indices = current.index.to_numpy(copy=False)
                positions = np.searchsorted(selected, indices)
                included = positions < len(selected)
                included[included] = selected[positions[included]] == indices[included]
                mask &= included
            if mask.any():
                last_frame = max(last_frame, int(current["frame"].to_numpy(copy=False)[mask].max()))
                if mapped and use_arrow:
                    subset = chunk.filter(pa.array(mask))
                else:
                    subset = chunk.iloc[np.flatnonzero(mask)].copy()
                    if use_arrow:
                        subset = pa.RecordBatch.from_pandas(subset, preserve_index=False)
                if mapped and corrected:
                    for name, (axis, is_nm) in coordinate_columns.items():
                        if axis in current:
                            values = current[axis].to_numpy(copy=False)[mask].astype(float)
                            values *= pixelsize if is_nm else 1.0
                            if use_arrow:
                                subset = subset.set_column(subset.schema.get_field_index(name), name, pa.array(values))
                            else:
                                subset[name] = values
                if use_arrow:
                    csv.write_csv(subset, output, write_options=write_options)
                else:
                    subset.to_csv(output, index=False, header=False)
                count += int(mask.sum())
            offset += len(chunk)
            if progress_callback:
                progress_callback(f"Exporting ROI: {offset:,}/{len(locs):,} rows scanned, {count:,} saved")
        if offset != len(locs):
            raise ValueError(SOURCE_CHANGED)
    finally:
        chunks.close()
    return count, last_frame
