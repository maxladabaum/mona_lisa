import gc
import io
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest

from analysis_session import _copy_numeric_member
from tiled_aggregation import StreamingTileResults


def test_failed_output_waits_for_prefetch_before_closing_input():
    source = io.BytesIO()
    np.save(source, np.zeros(5 * 1024 * 1024, dtype=np.float64), allow_pickle=False)
    size = source.tell()
    source.seek(0)
    class FailedOutput:
        def write(self, block):
            raise OSError('output drive disconnected')
    with ThreadPoolExecutor(max_workers=1) as reader:
        with pytest.raises(OSError, match='output drive disconnected'):
            _copy_numeric_member(source, FailedOutput(), size, lambda n: None, reader)
        source.close()
        # The next task must see a closed stream only after the in-flight read
        # completed; the original disk error has not been masked by a race.
        assert reader.submit(lambda: source.closed).result()


def test_source_assembly_uses_fast_storage_preserves_rows_and_releases_views(tmp_path, monkeypatch):
    import tiled_aggregation
    fast = tmp_path / 'ssd'
    monkeypatch.setattr(tiled_aggregation, 'working_cache_parent', lambda *args: fast)
    count = 210_003
    table = pd.DataFrame(dict(x=np.arange(count, dtype=np.float32) / 3,
                              y=np.arange(count, dtype=np.float32) / 7,
                              frame=np.arange(count, dtype=np.uint32)),
                         index=pd.Index(np.arange(count) * 2, name='source_row'))
    chunks = [np.arange(150_000, count), np.arange(150_000)]
    updates = []
    with StreamingTileResults(tmp_path / 'external', multi=False) as writer:
        selected = writer.source_table(table, chunks)
        points = writer.source_points(selected, .97, lambda n, total: updates.append((n, total)))
        folder = points.filename.parent
        assert folder.parent == fast
        pd.testing.assert_frame_equal(selected, table.iloc[np.concatenate(chunks)])
        np.testing.assert_array_equal(points, selected[['x', 'y']].to_numpy(dtype=float) * .97)
    del writer
    gc.collect()
    assert folder.exists()
    assert updates[-1] == (count, count)
    view = np.asarray(points)[::2]
    del points, selected
    gc.collect()
    assert folder.exists()
    del view
    gc.collect()
    assert not list(fast.iterdir())
