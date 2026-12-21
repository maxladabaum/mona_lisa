from copy import deepcopy
from unittest.mock import patch

import pytest

from barcode_registry import BarcodeRegistry
from image_encoding import default_barcode_schema
from test_barcode_registry import entry


def test_eight_bit_capacity_distinguishes_storage_old_reservations_and_batch(tmp_path):
    registry = BarcodeRegistry(tmp_path / 'registry.json')
    schema = default_barcode_schema(8)
    records = [entry(format(n, '08b'), id=str(n), schema=schema) for n in range(256)]
    registry.reserve(records[:223])
    stored, pending = records[:46], records[223:]
    candidate = entry('00000000', id='candidate', schema=schema)
    assert registry.capacity(candidate, stored) == dict(total=256, storage=46, reservations=177, batch=0, available=33)
    # Duplicate copies of a stored record do not consume another barcode.
    assert registry.capacity(candidate, stored + stored, pending) == dict(total=256, storage=46, reservations=177, batch=33, available=0)
    before = deepcopy(registry.state)
    with pytest.raises(ValueError) as error:
        registry.unused_record(candidate, stored, pending, randomize=True)
    assert '46 blocked by Storage/clipboard' in str(error.value)
    assert '177 additional codes reserved' in str(error.value)
    assert '33 selected for this pending batch' in str(error.value)
    assert 'more bits' not in str(error.value)
    assert registry.state == before
    assert registry.release_unstored(stored, 'pool') == 177
    assert registry.capacity(candidate, stored)['available'] == 210
    reloaded = BarcodeRegistry(registry.path)
    assert len(reloaded.unstored_entries(stored, 'pool')) == 0
    assert reloaded.capacity(candidate, stored)['available'] == 210
    assert not any(r.get('released') for r in reloaded.entries[:46])


def test_bulk_release_preserves_storage_patterns_and_other_pools_and_rolls_back(tmp_path):
    registry = BarcodeRegistry(tmp_path / 'registry.json')
    schema = default_barcode_schema(4)
    stored = entry('0000', id='stored', schema=schema)
    duplicate = entry('0000', id='old-identity', schema=schema)
    old = entry('0001', id='old', schema=schema)
    other = entry('0010', id='other-pool', schema=schema, experiment='other')
    registry.reserve([duplicate, old, other])
    assert registry.unstored_entries([stored], 'pool') == [old]
    before = deepcopy(registry.state)
    with patch.object(registry, 'save', side_effect=OSError('disk full')):
        with pytest.raises(OSError):
            registry.release_unstored([stored], 'pool')
    assert registry.state == before
    assert registry.release_unstored([stored], 'pool') == 1
    assert [r['released'] for r in registry.entries] == [False, True, False]
    assert registry.state['events'][-1]['ids'] == ['old']


def test_parity_capacity_counts_only_valid_codes(tmp_path):
    registry = BarcodeRegistry(tmp_path / 'registry.json')
    template = entry('0000', id='template', schema=default_barcode_schema(4))
    assert registry.capacity(template, even_parity=True) == dict(total=8, storage=0, reservations=0, batch=0, available=8)
