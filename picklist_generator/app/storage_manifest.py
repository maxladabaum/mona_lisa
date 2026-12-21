"""Export the saved barcode/run identities alongside combined picklists."""
from copy import deepcopy
from collections import defaultdict
from datetime import datetime, timezone
from math import fsum
from pathlib import Path

from app_state import save_json
from barcode_registry import from_rgb
from picklist_core import write_csv
from selection_snapshots import merged_selection_panels


MAP_COLUMNS = ('Run ID', 'Run name', 'Barcode', 'Barcode bits', 'Experiment / pool',
               'Destination plate', 'Destination well', 'Transfer volume (nL)', 'Transfer volume (uL)',
               'Picklist file', 'Mixing recipe file')


def well_volume_records(volumes):
    return [dict(destination_well=well, transfer_count=len(values),
                 transfer_volume_nl=fsum(values), transfer_volume_ul=fsum(values) / 1000)
            for well, values in volumes.items()]


def export_storage_manifest(output, runs, plate_exports, recipe_files, master_mix=None, rgb_batches=None):
    """Use exported filenames and stored metadata; never reconstruct from live settings."""
    if len(recipe_files) != len(runs):
        raise ValueError('Each exported run must have a mixing recipe filename.')
    plates = {entry['destination_plate_name']: entry for entry in plate_exports}
    manifest = dict(format='origami-storage-export-v1',
                    exported_utc=datetime.now(timezone.utc).isoformat(),
                    barcode_bit_order='Left to right: bit 1 through bit N; leading zeros are significant.',
                    volume_description='Sum of picklist transfers delivered into each destination well in this export; excludes separately added mixing reagents and prior well contents.',
                    barcode_run_map='barcode_run_map.csv', destination_plates=deepcopy(plate_exports), runs=[])
    rows = []
    if master_mix is not None:
        manifest['master_mix'] = deepcopy(master_mix)
    if rgb_batches:
        manifest['rgb_batches'] = deepcopy(rgb_batches)
    plate_volumes = defaultdict(lambda: defaultdict(list))
    for index, (run, recipe_file) in enumerate(zip(runs, recipe_files), 1):
        plate = run.get('destination_plate_name') or run['picklist'][0]['Destination Plate Name']
        wells = list(dict.fromkeys(row['Destination Well'] for row in run['picklist']))
        if run.get('source_exclusions'):
            wells = run['destination_wells']
        volumes = defaultdict(list)
        for well in wells:
            volumes[well]
            plate_volumes[plate][well]
        for transfer in run['picklist']:
            well = transfer['Destination Well']
            volume = float(transfer['Transfer Volume'])
            volumes[well].append(volume)
            plate_volumes[plate][well].append(volume)
        barcode = deepcopy(run.get('barcode_record'))
        if barcode is None and run.get('image_design'):
            barcode = from_rgb(run, run.get('barcode_experiment', 'Default'))
        name = str(run.get('run_name', '')).strip() or 'run_{}'.format(index)
        record = {field: deepcopy(run[field]) for field in (
            'id', 'source_run_id', 'created_utc', 'design_names', 'replacement_percentage',
            'image_design', 'd_biotin', 'barcode_rerandomized_utc', 'destination_reassigned_utc', 'source_exclusions') if field in run}
        record.update(run_name=name, barcode=barcode['bits'] if barcode else None,
                      barcode_record=barcode,
                      barcode_status='assigned' if barcode else 'not saved',
                      destination_plate_name=plate,
                      destination_plate_size=int(run.get('destination_plate_size', 384)),
                      destination_wells=wells, transfer_count=len(run['picklist']),
                      destination_well_volumes=well_volume_records(volumes),
                      total_transfer_volume_nl=fsum(v for values in volumes.values() for v in values),
                      total_transfer_volume_ul=fsum(v for values in volumes.values() for v in values) / 1000,
                      picklist=plates[plate]['picklist'], mixing_recipe=Path(recipe_file).as_posix(),
                      selection_panels=merged_selection_panels(run.get('selection_panels', []),
                          (run.get('barcode_assignment') or {}).get('panels', [])))
        plan = run.get('replacement_plan') or {}
        record['synthesis_settings'] = {key: deepcopy(plan[key]) for key in (
            'mixing', 'base_transfer_volume_nl', 'transfers_per_source', 'minimum_transfer_nl',
            'transfer_increment_nl', 'max_destination_volume_ul') if key in plan}
        manifest['runs'].append(record)
        for well in wells:
            rows.append(dict(zip(MAP_COLUMNS, (
                run.get('id', ''), name, record['barcode'] or '', barcode['bit_count'] if barcode else '',
                barcode['experiment'] if barcode else '', plate, well, fsum(volumes[well]), fsum(volumes[well]) / 1000,
                record['picklist'], record['mixing_recipe']))))
    for plate in manifest['destination_plates']:
        volumes = plate_volumes[plate['destination_plate_name']]
        plate['well_volumes'] = well_volume_records(volumes)
        plate['total_transfer_volume_nl'] = fsum(v for values in volumes.values() for v in values)
        plate['total_transfer_volume_ul'] = plate['total_transfer_volume_nl'] / 1000
    output = Path(output)
    save_json(output / 'storage_manifest.json', manifest)
    write_csv(output / 'barcode_run_map.csv', rows, MAP_COLUMNS)
    return manifest
