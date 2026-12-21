"""Stage destination changes without changing synthesis designs or barcode identities."""
from collections import defaultdict
from copy import deepcopy

from app_state import destination_wells, occupied_destination_wells, record_transfers
from barcode_registry import now, storage_records
from destination_assignment import allocate_destination_plates, automatic_destination_wells
from storage_copy import update_copy_barcode_destinations


def reassign_storage(items, selected_ids, registry, plate_state, plate, size, start='A01'):
    plate = plate.strip()
    if not plate:
        raise ValueError('Enter a destination plate name.')
    column_major = int(size) == 96
    valid = destination_wells(size, column_major=column_major)
    start = automatic_destination_wells(1, (), start, size)[0]
    selected = [run for run in items if run['id'] in selected_ids]
    others = [run for run in items if run['id'] not in selected_ids]
    if not selected:
        raise ValueError('Select stored runs to reassign.')
    state = deepcopy(plate_state)
    old_usage = defaultdict(lambda: [0, 0.0])
    for run in selected:
        if not run.get('picklist') or not run.get('destination_wells'):
            raise ValueError('Each selected run needs saved transfers and destination wells.')
        name = run['destination_plate_name']
        if (name in state.get('deleted_plates', []) or
                run['id'] in state.get('released_storage_reservations', {}).get(name, [])):
            continue
        for row in run['picklist']:
            usage = old_usage[row['Destination Plate Name'], row['Destination Well']]
            usage[0] += 1
            usage[1] += float(row['Transfer Volume'])
    for (name, well), (count, volume) in old_usage.items():
        wells = state.get('plates', {}).get(name, {}).get('wells', {})
        entry = wells.get(well)
        if entry is None:
            continue
        # Retain any independently recorded contributions or manually occupied wells.
        recorded = entry.get('transfer_count', 0) > 0 or entry.get('volume_nL', 0) > 0
        entry['transfer_count'] = max(0, entry.get('transfer_count', 0) - count)
        entry['volume_nL'] = max(0, entry.get('volume_nL', 0) - volume)
        if recorded and not entry['transfer_count'] and not entry['volume_nL']:
            wells.pop(well)

    def occupied(name):
        used = occupied_destination_wells(state, name, others)
        released = set(state.get('released_storage_reservations', {}).get(name, []))
        sizes = {int(run.get('destination_plate_size', 384)) for run in others
                 if run.get('destination_plate_name') == name and run['id'] not in released}
        saved_size = state.get('plates', {}).get(name, {}).get('plate_size')
        if saved_size is not None and used:
            sizes.add(int(saved_size))
        if used - set(valid) or sizes - {int(size)}:
            raise ValueError("'{}' still has usage or stored runs with a different plate size. Choose a new plate name or select all its runs.".format(name))
        return used

    available = [well for well in valid[valid.index(start):] if well not in occupied(plate)]
    moved = allocate_destination_plates(selected, plate, size, available, occupied, column_major=column_major)
    update_copy_barcode_destinations(moved)
    for run in moved:
        run.update(source_picklist_path='', source_recipe_path='', destination_reassigned_utc=now())
        # A move explicitly reserves the new wells even if this plate was cleared earlier.
        released = state.get('released_storage_reservations', {}).get(run['destination_plate_name'], [])
        if run['id'] in released:
            released.remove(run['id'])
    record_transfers(state, [row for run in moved for row in run['picklist']])
    for run in moved:
        state['plates'][run['destination_plate_name']]['plate_size'] = int(size)
    replacements = {run['id']: run for run in moved}
    result = [replacements.get(run['id'], deepcopy(run)) for run in items]
    staged_registry = deepcopy(registry)
    staged_registry.reconcile_storage(storage_records(result), save=False)
    return result, state, staged_registry.state
