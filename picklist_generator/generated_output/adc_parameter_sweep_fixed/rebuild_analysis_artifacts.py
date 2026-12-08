"""Recover ADC analysis artifacts from the original exported storage manifest.
Run with picklist_generator/.venv/bin/python from the repository root.
"""
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / 'picklist_generator'))
from alignment_template_export import export_alignment_templates
from image_encoding import sampling_axis

SOURCE = ROOT / 'picklist_generator/generated_output/adc_parameter_sweep'
DEST = SOURCE.with_name('adc_parameter_sweep_fixed')
assert not DEST.exists(), f'Refusing to overwrite {DEST}'

def hashes(folder):
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in folder.rglob('*') if p.is_file()}

def save(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')

before = hashes(SOURCE)
manifest = json.loads((SOURCE / 'storage_manifest.json').read_text())
runs = manifest['runs']
schema = runs[0]['barcode_record']['schema']
rows = [f'H{i:02d}' for i in range(1, 16, 2)]
columns = ['06', '05', '04', '03', '02']
assert len(runs) == len({r['barcode'] for r in runs}) == 256
assert len({r['run_name'] for r in runs}) == 256
assert all(r['barcode_record']['schema'] == schema for r in runs)
bit_groups = [b['sites'] for b in schema['bits_8']]
protected = set(schema['always_on_sites']) | {s for g in bit_groups for s in g}
# Cross-check saved site fractions against actual replacement transfers.
transfers = {}
for plate in manifest['destination_plates']:
    with (SOURCE / plate['picklist']).open() as f:
        for transfer in csv.DictReader(f):
            match = re.search(r'Staple: (U-Apt_H\d{2}-\d{2}_R1)\b', transfer['Sample Comments'])
            if match:
                key = (transfer['Destination Plate Name'], transfer['Destination Well'], match[1])
                transfers[key] = transfers.get(key, 0) + float(transfer['Transfer Volume'])

designs = []
for run in runs:
    barcode = run['barcode_record']
    assert run['barcode'] == barcode['bits']
    panel, = [p for p in run['selection_panels'] if p['label'] == 'U-Apt R1']
    fractions = panel['site_fractions']
    assert {(r, c) for r, c in panel['selected']} == {
        tuple(name.removeprefix('U-Apt_').removesuffix('_R1').split('-'))
        for name, fraction in fractions.items() if fraction > 0}
    for site, fraction in barcode['fractions'].items():
        assert fractions.get('U-Apt_' + site + '_R1', 0) == fraction
    for bit, group in zip(barcode['bits'], bit_groups):
        assert all(fractions['U-Apt_' + site + '_R1'] == int(bit) for site in group)
    assert all(fractions['U-Apt_' + site + '_R1'] == 1 for site in schema['always_on_sites'])
    assert all(name.removeprefix('U-Apt_').removesuffix('_R1') in protected
               or name.rsplit('-', 1)[1][:2] in columns for name in fractions)
    full_volumes = []
    for name, fraction in fractions.items():
        for well in run['destination_wells']:
            volume = transfers.get((run['destination_plate_name'], well, name), 0)
            assert (volume > 0) == (fraction > 0), (run['run_name'], name)
            if fraction:
                full_volumes.append(volume / fraction)
    assert max(full_volumes) - min(full_volumes) < 1e-8
    full_volume = full_volumes[0]
    sites = []
    for y, row in enumerate(rows):
        for x, column in enumerate(columns):
            name = f'U-Apt_{row}-{column}_R1'
            fraction = fractions.get(name, 0.0)
            for well in run['destination_wells']:
                assert abs(transfers.get((run['destination_plate_name'], well, name), 0) - full_volume * fraction) < 1e-8
            sites.append(dict(name=name, row=row, column=column, pixel_x=x, pixel_y=y,
                x_nm=x*9.9, y_nm=y*5.1, replacement_fraction=fraction,
                replacement_nl=full_volume*fraction))
    designs.append(dict(name=run['run_name'], run_id=run['id'], bits=list(map(int, barcode['bits'])),
        barcode_code=int(barcode['bits'], 2), barcode_sites=[[s.split('-') for s in g] for g in bit_groups],
        always_on_sites=[s.split('-') for s in schema['always_on_sites']],
        encoding_scheme='manual_adc_parameter_sweep', image_mode='single_channel', color='R1 R', channel=0,
        x_shift=0, y_shift=0, x_shift_nm=0.0, y_shift_nm=0.0, origami_rotation_degrees_clockwise=0,
        active_image_columns=columns, image_sites=sites, site_fractions=barcode['fractions']))

cx, ex, wx = sampling_axis([1], 5, 9.9)
cy, ey, wy = sampling_axis([1], 8, 5.1)
geometry = dict(encoding_scheme='manual_adc_parameter_sweep', encoding_mode='independent_manual_designs',
    bit_count=8, bit_order='bit 1 is the most significant bit; leading zeros are significant',
    code_formula='Use the saved codebook; barcodes identify independent sweep conditions, not XY positions.',
    design_count=len(designs), columns=5, rows=8, site_pitch_x_nm=9.9, site_pitch_y_nm=5.1,
    pixel_pitch_x_nm=9.9, pixel_pitch_y_nm=5.1, pixel_centers_x_nm=cx, pixel_centers_y_nm=cy,
    pixel_edges_x_nm=ex, pixel_edges_y_nm=ey, sampling_weights_x=wx, sampling_weights_y=wy,
    field_width_nm=49.5, field_height_nm=40.8, image_columns_left_to_right=columns,
    active_image_columns=columns, image_rows_top_to_bottom=rows, image_sites_per_origami=40,
    image_origin_from_C12_H01_nm=[69.4, 0], origami_rotation_degrees_clockwise=0,
    always_on_sites=[s.split('-') for s in schema['always_on_sites']],
    barcode_bits=[dict(bit=i+1, sites=[s.split('-') for s in g]) for i,g in enumerate(bit_groups)],
    codebook=[dict(code=d['barcode_code'], bits=d['bits'], name=d['name'], color='R1 R',
                   x_shift=0, y_shift=0, x_shift_nm=0, y_shift_nm=0) for d in designs])
recovery = dict(source_folder=SOURCE.name, source_manifest='storage_manifest.json',
    source_manifest_sha256=before['storage_manifest.json'],
    design_source='Saved U-Apt R1 selection panels and barcode records, verified against original picklist transfers.',
    placement='Independent conditions share the origami-local frame with zero XY shifts; no composite image layout was saved.',
    channel='R1 R / Red is the PAINT Analysis display channel for the single U-Apt R1 reporter; it is not an inferred RGB image channel.',
    absent_site_rule='Unselected image sites are OFF (0), verified against picklist transfers.',
    original_files='All original files are copied byte-for-byte, including existing metadata.',
    recipe_paths='Original storage_manifest.json and barcode_run_map.csv contain recipe basenames; actual recipes are in adc_mixing_recipes/. Correct paths are provided in this image manifest.')
snapshot = dict(format='origami-manual-image-v1', batch_id='adc_parameter_sweep',
    encoding_scheme='manual_adc_parameter_sweep', barcode_schema=schema, geometry=geometry,
    designs=designs, alignment_template_directory='alignment_templates',
    destination_plates=manifest['destination_plates'],
    runs=[{**{k:r[k] for k in ('id','run_name','barcode','destination_plate_name','destination_plate_size','destination_wells','picklist')},
           'mixing_recipe':'adc_mixing_recipes/'+r['mixing_recipe']} for r in runs],
    origami_rotation_degrees_clockwise=0, recovery=recovery)

staging = Path(tempfile.mkdtemp(prefix='.adc_parameter_sweep_fixed-', dir=DEST.parent))
try:
    shutil.copytree(SOURCE, staging, dirs_exist_ok=True)
    templates = export_alignment_templates(staging/'alignment_templates', snapshot, runs)
    save(staging/'image_manifest.json', snapshot)
    with (staging/'pixel_assignments.csv').open('w', newline='') as f:
        fields=['design','barcode_code','barcode_bits','color',*designs[0]['image_sites'][0]]
        writer=csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        for design in designs:
            for site in design['image_sites']:
                writer.writerow(dict(design=design['name'], barcode_code=design['barcode_code'],
                    barcode_bits=''.join(map(str,design['bits'])), color=design['color'], **site))
    (staging/'ADC_RECOVERY_README.txt').write_text(
        'ADC parameter sweep: recovered analysis files\n\n'
        'alignment_templates/barcodes/: 256 calibrated barcode PNGs and JSON sidecars.\n'
        'alignment_templates/fiducials/: shared six-site fiducial PNG and JSON sidecar.\n'
        'alignment_templates/manifest.json: barcode/template/run/well lookup.\n'
        'image_manifest.json: original barcode identities and 40 programmed image sites per run.\n'
        'pixel_assignments.csv: the same 10,240 image-site fractions in tabular form.\n\n'
        'Load barcode PNGs for classification, then image_manifest.json for site/condition mapping.\n'
        'These are 256 independent manual conditions, not tiles of one RGB image. All designs\n'
        'use a common local 5-column x 8-row frame with zero XY shifts. Analyze conditions\n'
        'separately; including them all in a composite overlays their different patterns.\n'
        'Red is the display channel used for the single U-Apt R1 reporter. No source image,\n'
        'composite placement, or original rendering settings have been invented.\n'
        'Original barcode order, physical geometry (including the 10 nm central gap),\n'
        'fiducials, site fractions and destination wells are preserved. Unselected image\n'
        'sites are OFF; all site fractions were checked against original Echo transfers.\n\n'
        'Every original file is copied unchanged. Existing recipe links in the original\n'
        'storage manifest/barcode map are basenames; recipes live in adc_mixing_recipes/.\n'
        'The new image manifest includes corrected relative recipe paths. Existing\n'
        'master_mix_with_biotin_fiducials/ instructions and picklists remain unchanged.\n'
    )
    shutil.copy2(__file__, staging/'rebuild_analysis_artifacts.py')
    assert hashes(SOURCE) == before
    copied = hashes(staging)
    assert all(copied[p] == digest for p,digest in before.items())
    assert templates['exported_count'] == 256 and templates['skipped_count'] == 0
    staging.rename(DEST)
    print(f'Created {DEST}: 256 barcode templates, 1 fiducial template, image manifest and pixel assignments.')
    print(f'All {len(before)} original files preserved byte-for-byte; source folder unchanged.')
except Exception:
    shutil.rmtree(staging)
    raise
