"""Stage an in-place barcode reassignment without saving or touching live state."""
from collections import defaultdict
from copy import deepcopy
from uuid import uuid4

from barcode_registry import now, storage_records
from picklist_core import assign_transfer_destinations
from storage_copy import assign_fresh_barcodes, update_copy_barcode_destinations


def rerandomize_storage(items, selected_ids, registry, plate_state, progress=None):
    selected = [run for run in items if run['id'] in selected_ids]
    if not selected:
        raise ValueError('Select stored rows to re-randomize.')
    progress = progress or (lambda completed, message: None)
    progress(0, 'Checking barcode schemes and reservations…')
    old_records = storage_records(selected)
    if len(old_records) != len(selected) or any(record['bit_count'] != 8 for record in old_records):
        raise ValueError('The full 256-code pool requires stored runs with an 8-bit barcode scheme.')
    old_ids = {record['id'] for record in old_records}
    others = [run for run in items if run['id'] not in selected_ids]
    protected = storage_records(others)
    if old_ids & {record['id'] for record in protected}:
        raise ValueError('Some selected rows share a barcode reservation with unselected rows. Select those rows together.')
    staged_registry = deepcopy(registry)
    staged_registry.reconcile_storage(storage_records(items), save=False)
    previous = [record for record in staged_registry.entries if record['id'] in old_ids]
    staged_registry.state['entries'] = [record for record in staged_registry.entries if record['id'] not in old_ids]
    changed = []
    for original in selected:
        progress(len(changed), 'Re-randomizing {} of {}: {}'.format(len(changed) + 1, len(selected), original['run_name']))
        source = deepcopy(original)
        source['source_run_id'] = uuid4().hex
        size = int(source.get('destination_plate_size', 384))
        run = assign_fresh_barcodes([source], staged_registry, [*protected, *storage_records(changed)], size)[0]
        try:
            run['picklist'] = assign_transfer_destinations(run['picklist'], original['destination_wells'],
                original['destination_plate_name'], run['replacement_plan']['max_destination_volume_ul'])
        except ValueError as exc:
            raise ValueError("The new barcode for '{}' needs more space than its existing wells. "
                             "Try again, or use copy/paste to allocate new wells. Nothing was changed.".format(original['run_name'])) from exc
        run['destination_wells'] = list(dict.fromkeys(row['Destination Well'] for row in run['picklist']))
        run['source_picklist_path'] = run['source_recipe_path'] = ''
        run['barcode_rerandomized_utc'] = now()
        changed.append(run)
        progress(len(changed), '{} of {} barcodes prepared'.format(len(changed), len(selected)))
    progress(len(changed), 'Validating barcodes and updating plate totals…')
    update_copy_barcode_destinations(changed)
    for run in changed:
        staged_registry.check(run['barcode_record'])
        staged_registry.state['entries'].append(deepcopy(run['barcode_record']))
    staged_registry.state['events'].append(dict(action='rerandomize_storage', time=now(),
        previous_records=deepcopy(previous), ids=[run['barcode_record']['id'] for run in changed]))

    # Replace recorded contributions without double-counting transfers from other runs.
    state = deepcopy(plate_state)
    old_usage, new_usage = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    for old, new in zip(selected, changed):
        plate = old['destination_plate_name']
        if plate in state.get('deleted_plates', []) or old['id'] in state.get('released_storage_reservations', {}).get(plate, []):
            continue
        for run, totals in ((old, old_usage), (new, new_usage)):
            for row in run['picklist']:
                pair = (row['Destination Plate Name'], row['Destination Well'])
                totals[pair][0] += 1
                totals[pair][1] += row['Transfer Volume']
    for plate, well in old_usage.keys() | new_usage.keys():
        wells = state.setdefault('plates', {}).setdefault(plate, {}).setdefault('wells', {})
        usage = wells.setdefault(well, {})
        old_count, old_volume = old_usage[plate, well]
        new_count, new_volume = new_usage[plate, well]
        usage['transfer_count'] = max(0, usage.get('transfer_count', 0) - old_count) + new_count
        usage['volume_nL'] = max(0, usage.get('volume_nL', 0) - old_volume) + new_volume
        if not usage['transfer_count'] and not usage['volume_nL']:
            wells.pop(well)
    state['updated_utc'] = now()
    replacements = {run['id']: run for run in changed}
    return ([replacements[run['id']] if run['id'] in replacements else deepcopy(run) for run in items], state, staged_registry.state)
