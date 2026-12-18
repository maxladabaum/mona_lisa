from copy import deepcopy
from zipfile import ZipFile
import json

import numpy as np
import pytest

from analysis_session import ArchivePrefetchLimit, load_analysis_session, save_analysis_session
from tile_checkpoint import TileCheckpoint
from tiled_aggregation import (StreamingTileResults, compact_checkpoint_payload,
                               DISK_SEQUENCE_PARAMS, BOOL_SEQUENCE_PARAMS)
from test_tile_checkpoint import run_fixture


KEY = 'classification_template_probability_vectors'
RAW = 'classification_raw_template_probability_vectors'


def test_all_numeric_metadata_stays_mapped_after_legacy_resume_and_final_save(tmp_path):
    live, _, payload = run_fixture()
    expected = {}
    matrix_keys = {KEY, RAW, 'classification_observed_digital_states',
                   'classification_logical_bit_probabilities', 'digital_group_localization_evidence',
                   'digital_group_prominences', 'digital_pixel_probabilities'}
    for key in DISK_SEQUENCE_PARAMS:
        values = ((True, False) if key in BOOL_SEQUENCE_PARAMS else
                  (.12345678901234567, float('nan')))
        expected[key] = (values, values[::-1]) if key in matrix_keys else values
        for item in payload['templates']:
            item['params'][key] = deepcopy(expected[key])
    # Existing checkpoint files retain their old tuples, including nonfinite values.
    path = tmp_path / 'legacy.paintanalysis'
    save_analysis_session(path, dict(payload=payload))
    original = path.read_bytes()
    with StreamingTileResults(tmp_path / 'combined', True) as writer:
        for _ in range(3):
            record = load_analysis_session(path, live._analysis_record_types(),
                                           manifest_filter=writer.project_checkpoint)
            writer.append(record['payload'])
        combined = writer.finish()
        writer.release_metadata()
        del record
        assert not writer.templates and not writer.finished_rows
        for key, values in expected.items():
            array = combined['templates'][0]['params'][key]
            assert isinstance(array, np.memmap) and not array.flags.writeable
            assert array.dtype == (np.dtype(bool) if key in BOOL_SEQUENCE_PARAMS else np.dtype('float64'))
            assert array is combined['templates'][1]['params'][key]
            np.testing.assert_equal(array, values * 3)
        completed = tmp_path / 'completed.paintanalysis'
        save_analysis_session(completed, combined, stored=True)
    reopened = load_analysis_session(completed, live._analysis_record_types(), direct_mmap=True)
    for key, values in expected.items():
        np.testing.assert_equal(reopened['templates'][0]['params'][key], values * 3)
    assert path.read_bytes() == original


def test_numeric_field_deduplication_keeps_boolean_and_float_dtypes_distinct(tmp_path):
    _, _, payload = run_fixture()
    for item in payload['templates']:
        item['params']['classification_qc_eligible'] = (False, True)
        item['params']['classification_scores'] = (0., 1.)
    with StreamingTileResults(tmp_path, True) as writer:
        writer.append(payload)
        result = writer.finish()['templates'][0]['params']
        assert result['classification_qc_eligible'].dtype == np.dtype(bool)
        assert result['classification_scores'].dtype == np.dtype('float64')
        assert result['classification_qc_eligible'] is not result['classification_scores']


def test_legacy_probability_projection_keeps_values_and_unprojected_aliases(tmp_path):
    live, _, payload = run_fixture()
    values = ((.1, .9, float('nan')), (.2, .8, float('inf')))
    for item in payload['templates']:
        item['params'][KEY] = values
        item['params'][RAW] = values
    payload['unclassified_details'] = [{'original_params': payload['templates'][0]['params']}]
    path = tmp_path / 'legacy.paintanalysis'
    save_analysis_session(path, dict(payload=payload))
    with StreamingTileResults(tmp_path / 'combined', True) as writer:
        result = load_analysis_session(path, live._analysis_record_types(), manifest_filter=writer.project_checkpoint)
        items = result['payload']['templates']
        array = items[0]['params'][KEY]
        assert isinstance(array, np.ndarray) and array.dtype == np.float64
        assert array is items[1]['params'][RAW]
        np.testing.assert_equal(array, values)
        # Pruning/packing a template must not modify a separately retained alias.
        original = result['payload']['unclassified_details'][0]['original_params'][KEY]
        assert type(original) is tuple and type(original[0]) is tuple
        np.testing.assert_equal(original, values)
        writer.append(result['payload'])
        combined = writer.finish()
        np.testing.assert_equal(combined['templates'][0]['params'][KEY], values)


def test_projection_budget_includes_inline_probability_arrays_before_conversion(tmp_path, monkeypatch):
    import analysis_session
    live, _, payload = run_fixture()
    for item in payload['templates']:
        item['params'][KEY] = tuple(tuple(.2 for _ in range(200)) for _ in range(200))
    path = tmp_path / 'legacy.paintanalysis'
    save_analysis_session(path, dict(payload=payload))
    with ZipFile(path) as archive:
        numeric_bytes = sum(i.file_size for i in archive.infolist() if i.filename.endswith('.npy'))
    def fail(*args, **kwargs):
        raise AssertionError('Allocated probabilities before checking parallel budget')
    with StreamingTileResults(tmp_path / 'combined', True) as writer:
        monkeypatch.setattr(analysis_session.np, 'asarray', fail)
        with pytest.raises(ArchivePrefetchLimit):
            load_analysis_session(path, live._analysis_record_types(), manifest_filter=writer.project_checkpoint,
                                  prefetch_limits=(10**8, numeric_bytes + 100))


@pytest.mark.parametrize('values', [(), ((), ()), ((.1, .9), (.8, .2))])
def test_new_checkpoints_share_numeric_probabilities_without_mutating_live_payload(tmp_path, values):
    live, _, payload = run_fixture()
    for item in payload['templates']:
        item['params'][KEY] = deepcopy(values)
        item['params'][RAW] = deepcopy(values)
    payload['params'] = {'templates': payload['templates']}
    originals = [item['params'] for item in payload['templates']]
    checkpoint = TileCheckpoint(tmp_path, 'compact', live._analysis_record_types())
    checkpoint.save(0, (0, 1, 0, 1), 'multi', payload)
    restored = checkpoint.load(0, (0, 1, 0, 1), 'multi')
    array = restored['templates'][0]['params'][KEY]
    assert isinstance(array, np.ndarray)
    assert restored['params']['templates'] is restored['templates']
    for index, item in enumerate(restored['templates']):
        assert item['params'][KEY] is array and item['params'][RAW] is array
        assert payload['templates'][index]['params'] is originals[index]
        assert type(originals[index][KEY]) is tuple
        np.testing.assert_equal(array, np.asarray(values, dtype=float))
    with ZipFile(checkpoint.path(0)) as archive:
        manifest = json.loads(archive.read('manifest.json'))
        # Saved templates use the existing numeric-array schema, so ordinary
        # readers (without a projection) can still open every tile completely.
        assert all(node['kind'] != 'ProjectedNumericArray' for node in manifest['nodes'])


def test_projection_falls_back_for_referenced_array_rows(tmp_path):
    live, _, payload = run_fixture()
    values = (np.array([.1, .9]), np.array([.3, .7]))
    for item in payload['templates']:
        item['params'][KEY] = values
    path = tmp_path / 'referenced.paintanalysis'
    save_analysis_session(path, dict(payload=payload))
    with StreamingTileResults(tmp_path / 'combined', True) as writer:
        result = load_analysis_session(path, live._analysis_record_types(), manifest_filter=writer.project_checkpoint)
        np.testing.assert_equal(result['payload']['templates'][0]['params'][KEY], values)
        writer.append(result['payload'])
        np.testing.assert_equal(writer.finish()['templates'][0]['params'][KEY], values)


def test_parallel_legacy_tiles_preserve_numeric_results_and_order(tmp_path):
    live, _, payload = run_fixture()
    bounds = (0, 1, 0, 1)
    store = TileCheckpoint(tmp_path, 'legacy-parallel', live._analysis_record_types())
    values = []
    for index in range(4):
        rows = ((index / 10, 1 - index / 10), (.8, .2))
        values.extend(rows)
        for item in payload['templates']:
            item['params'][KEY] = rows
        # Write the old JSON representation intentionally.
        save_analysis_session(store.path(index), dict(run_id=store.run_id, index=index,
                              bounds=bounds, mode='multi', payload=payload))
    with StreamingTileResults(tmp_path / 'combined', True) as writer:
        store.manifest_filter = writer.project_checkpoint
        with store.parallel_read(range(4), writer.checkpoint_projection, processes=False):
            for index in range(4):
                writer.append(store.load(index, bounds, 'multi'))
        result = writer.finish()
        for item in result['templates']:
            np.testing.assert_equal(item['params'][KEY], values)
