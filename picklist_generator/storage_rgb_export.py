"""Rebuild RGB image bundles from saved runs, including older Storage files."""
from copy import deepcopy
import json
from pathlib import Path

from barcode_registry import from_rgb
from gaussian_reconstruction import DEFAULT_EXPOSURE, DEFAULT_FWHM_NM
from image_encoding import geometry, reconstruct
from rgb_image_export import export_image_artifacts


def prepare_storage_image_batches(runs, saved_batches=None):
    """Group compatible designs without combining repeat syntheses into one image."""
    groups = []
    for run in runs:
        design = run.get('image_design')
        if not design:
            continue
        barcode = from_rgb(run, run.get('barcode_experiment', 'Default'))
        bits_text = ''.join(map(str, design['bits']))
        if (barcode['bits'] != bits_text or design['barcode_code'] != int(bits_text, 2)
                or (run.get('barcode_record') and run['barcode_record']['bits'] != bits_text)):
            raise ValueError("Stored barcode metadata disagrees with the design for '{}'. Re-randomize it before exporting.".format(run['run_name']))
        schema = barcode['schema']
        origin = run.get('image_batch_id') or run.get('copied_from_image_batch_id')
        key = json.dumps([
            origin or run.get('image_source'), bool(run.get('copied_from_run_id')),
            design['encoding_scheme'], design.get('active_image_columns'),
            design.get('origami_rotation_degrees_clockwise', 0), schema,
            run.get('color_processing'), run.get('gaussian_reconstruction'),
            run.get('alignment_simulation'), run.get('alignment_example_seed'),
        ], sort_keys=True)
        # Repeat copies and repeated barcodes each need an unambiguous PAINT mapping.
        placement = (design['channel'], design['x_shift'], design['y_shift'],
                     design.get('replica_index', 0))
        bits = tuple(design['bits'])
        group = next((g for g in groups if g['key'] == key
                      and placement not in g['placements'] and bits not in g['bits']
                      and run['run_name'] not in g['names']), None)
        if group is None:
            group = dict(key=key, origin=origin, schema=schema, runs=[],
                         placements=set(), bits=set(), names=set())
            groups.append(group)
        group['runs'].append(run)
        group['placements'].add(placement)
        group['bits'].add(bits)
        group['names'].add(run['run_name'])

    result = []
    for index, group in enumerate(groups, 1):
        first = group['runs'][0]
        designs = [deepcopy(run['image_design']) for run in group['runs']]
        for design, run in zip(designs, group['runs']):
            design['name'] = run['run_name']
        d = designs[0]
        scheme = d['encoding_scheme']
        rotation = d.get('origami_rotation_degrees_clockwise', 0)
        info = geometry(scheme, rotation, d.get('active_image_columns'), group['schema'])
        expected_count = info['design_count']
        fields = set().union(*(entry.keys() for entry in info['codebook']))
        info['codebook'] = [{**{k: deepcopy(design[k]) for k in fields if k in design},
                             'code': design['barcode_code'], 'color': design['channel']}
                            for design in designs]
        used = {design['barcode_code'] for design in designs}
        info['reserved_codes'] = (sorted(set(range(1 << info['bit_count'])) - used)
                                  if info['bit_count'] <= 16 else None)
        info['reserved_code_count'] = (1 << info['bit_count']) - len(used)
        info['code_formula'] = 'Use the saved codebook; Storage may reassign barcodes.'
        header = deepcopy((saved_batches or {}).get(group['origin'], {}))
        # Old Storage saves contain the source samples at each design's sites.
        binned = [[[0, 0, 0] for _ in range(info['columns'])] for _ in range(info['rows'])]
        for design in designs:
            for site in design['image_sites']:
                binned[site['pixel_y']][site['pixel_x']] = list(site['rgb'])
        light = deepcopy(first.get('color_processing') or {})
        rendering = deepcopy(first.get('gaussian_reconstruction') or {
            'fwhm_nm': DEFAULT_FWHM_NM, 'exposure': DEFAULT_EXPOSURE,
            **{key: light.get(key, False) for key in
               ('linear_light', 'normalize_designs', 'compensate_area')},
        })
        snapshot = {**header, 'format': 'origami-rgb-image-v2',
                    'batch_id': group['origin'] or 'stored_rgb_{}'.format(index),
                    'designs': designs, 'geometry': info, 'barcode_schema': group['schema'],
                    'encoding_scheme': scheme, 'color_processing': light,
                    'source_image': first.get('image_source', header.get('source_image', '')),
                    'fit_mode': first.get('image_fit_mode', header.get('fit_mode', '')),
                    'origami_rotation_degrees_clockwise': rotation,
                    'source_image_rotation_degrees': 0,
                    'png_coordinate_frame': 'upright image; JSON RGB arrays remain origami-local',
                    'binned_rgb': header.get('binned_rgb', binned),
                    'quantized_rgb': reconstruct(designs),
                    'quantized_rgb_encoding': ('linear intensity × 255' if light.get('linear_light')
                                               else 'legacy direct RGB'),
                    'quantized_rgb_role': 'Per-site intensity reference for exported designs',
                    'gaussian_reconstruction': rendering,
                    'alignment_simulation': deepcopy(first.get('alignment_simulation')),
                    'alignment_example_seed': first.get('alignment_example_seed'),
                    'optimization': deepcopy(first.get('image_optimization')),
                    'storage_export': {
                        'selected_design_count': len(designs),
                        'expected_design_count': expected_count,
                        'partial_batch': len(designs) != expected_count,
                        'preview_scope': 'Reconstruction includes only the exported designs; absent designs contribute zero.',
                        'source_preview': ('Original batch target' if 'binned_rgb' in header else
                                           'Recovered source samples; unsaved pixels are black'),
                        'rendering_settings_source': ('saved run' if first.get('gaussian_reconstruction')
                                                      else 'defaults (original preview settings unavailable)'),
                    }}
        result.append(dict(snapshot=snapshot, runs=group['runs']))
    return result


def refresh_storage_image_metadata(storage, changed_ids):
    """Refresh cached codebooks on staged state, including unchanged batch members."""
    def origin(run):
        return run.get('image_batch_id') or run.get('copied_from_image_batch_id')
    changed = [run for run in storage['items'] if run['id'] in changed_ids and run.get('image_design')]
    origins = {origin(run) for run in changed if origin(run)}
    affected = [run for run in storage['items'] if run.get('image_design')
                and (run['id'] in changed_ids or origin(run) in origins)]
    batches = prepare_storage_image_batches(affected, storage.get('rgb_batches'))
    for batch in batches:
        for run in batch['runs']:
            run['image_geometry'] = deepcopy(batch['snapshot']['geometry'])
    for batch_id in origins:
        matching = [batch for batch in batches if any(run.get('image_batch_id') == batch_id
                                                     for run in batch['runs'])]
        if not matching:
            continue
        header = storage.setdefault('rgb_batches', {}).setdefault(batch_id, {})
        # A split batch has no single codebook; exporters rebuild each group.
        header.pop('geometry', None)
        if len(matching) == 1:
            header['geometry'] = deepcopy(matching[0]['snapshot']['geometry'])
            header['barcode_schema'] = deepcopy(matching[0]['snapshot']['barcode_schema'])


def export_storage_image_batches(output, batches, plate_exports, recipe_files, runs):
    """A single RGB batch lives at the root; multiple batches get numbered folders."""
    output = Path(output)
    recipes = {id(run): recipe for run, recipe in zip(runs, recipe_files)}
    entries = []
    for index, batch in enumerate(batches, 1):
        relative = Path('.') if len(batches) == 1 else Path('rgb_batches') / 'batch_{:02d}'.format(index)
        prefix = '' if len(batches) == 1 else '../../'
        plates = deepcopy([plate for plate in plate_exports if plate['destination_plate_name'] in
                           {run['destination_plate_name'] for run in batch['runs']}])
        for plate in plates:
            plate['picklist'] = prefix + plate['picklist']
        snapshot = deepcopy(batch['snapshot'])
        snapshot['storage_export']['mixing_recipes'] = [
            dict(run_name=run['run_name'], file=prefix + recipes[id(run)]) for run in batch['runs']]
        snapshot['storage_export']['storage_manifest'] = prefix + 'storage_manifest.json'
        export_image_artifacts(output / relative, snapshot, batch['runs'], plates)
        entries.append(dict(batch_id=snapshot['batch_id'],
                            image_manifest=(relative / 'image_manifest.json').as_posix(),
                            alignment_template_directory=(relative / 'alignment_templates').as_posix(),
                            run_ids=[run.get('id') for run in batch['runs']],
                            run_names=[run['run_name'] for run in batch['runs']],
                            **{key: snapshot['storage_export'][key] for key in
                               ('selected_design_count', 'expected_design_count', 'partial_batch')}))
    if entries:
        (output / 'RGB_README.txt').write_text(
            'RGB image bundles exported from Storage\n\n'
            'Load image_manifest.json in PAINT Analysis for image reconstruction.\n'
            'Load the PNGs in the corresponding alignment_templates/barcodes folder for classification.\n'
            'Each bundle includes pixel_assignments.csv, target and reconstructed PNG previews,\n'
            'and Gaussian density arrays. Saved alignment simulations also include their previews.\n'
            'Reconstruction uses only the selected stored runs, with their current codes and positions.\n'
            'Partial batches contribute zero for omitted designs. Target previews show source samples.\n'
            'Picklists and mixing recipes are shared with the Storage export; follow storage_manifest.json\n'
            'for transfer exclusions and master mix additions. No separate Save image batch is needed.\n\n'
            + '\n'.join(entry['image_manifest'] for entry in entries) + '\n', encoding='utf-8')
    return entries
