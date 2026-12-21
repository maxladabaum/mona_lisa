"""Restore manual synthesis inputs and stage replacements of stored runs."""
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

from app_state import destination_wells, occupied_destination_wells, record_transfers
from barcode_registry import storage_records, check_storage_unique
from picklist_core import parse_source1, parse_source2
from mk_fold_replacements import replacement_panels as mk_fold_panels


def editor_sources(app):
    """Keep source paths and panel defaults alongside the generated recipe."""
    return dict(base_path=app.base_path.get(), views={view.title: dict(
        path=view.path_var.get(), target=view.desired_concentration_nm.get(),
        site_concentrations_nm=deepcopy(view.site_concentrations_nm),
        book=view.book_var.get() if hasattr(view, 'book_var') else None,
        raw_selected=view.raw_selected()) for view in app.set_views})


def prepare_editor(app, run, base_plates, sheet_dir):
    """Validate all saved inputs before changing the replacement editor."""
    plan = run.get('replacement_plan') or {}
    if run.get('image_design'):
        raise ValueError('RGB image runs must be edited in RGB Image. Select a replacement run to edit here.')
    if not plan.get('mixing') or not run.get('selection_panels'):
        raise ValueError('This older run lacks the saved synthesis inputs needed for editing. Generate and store it again first.')
    if plan.get('transfers_per_source', 1) != 1:
        raise ValueError('This older run uses repeated transfers, which the replacement editor cannot restore.')
    mixing = plan['mixing']
    sources = run.get('editor_sources') or {}
    books = {panel['group'].split(' · ', 1)[1] for panel in run['selection_panels']
             if panel.get('group', '').startswith('MK_fold · Book ')}
    if len(books) > 1:
        raise ValueError('This run contains multiple MK-fold books, which cannot be edited together.')
    book = next(iter(books), sources.get('views', {}).get('MK_fold', {}).get('book'))
    book_names = {name for panel in mk_fold_panels(sheet_dir, book) for name in panel['sequence_names'].values()} if book else set()
    hinge = run.get('hinge_type', 'original')
    base_hinge = 'balanced_rigid' if hinge == 'mk_fold_mixture' else hinge
    # Older runs did not save paths. Match the physical plate, wells and
    # sequences, including the original source of fully replaced staples.
    originals = [site['original'] for site in plan['sites'] if site.get('original')]
    originals += [row for row in run['picklist'] if str(row.get('Sample Comments', '')).startswith('Tab: Base |')]
    candidates = [(label, Path(sources['base_path'])) for label, (filename, _stock) in base_plates.items()
                  if sources.get('base_path') and Path(sources['base_path']).name == filename]
    if sources.get('base_path') and not candidates:
        candidates = [(None, Path(sources['base_path']))]
    if not candidates:
        candidates = [(label, sheet_dir / filename) for label, (filename, stock) in base_plates.items()
                      if stock == mixing['staple'][0]]
    matches = []
    for label, path in candidates:
        rows, plate = parse_source1(path, base_hinge)
        sequences = {row['Well']: row['Sequence'] for row in rows}
        if originals and all(row['Source Plate Name'] == plate and
                sequences.get(row['Source Well']) == row['Sample Comments'].split('Sequence: ')[-1]
                for row in originals):
            matches.append((label, path))
    if len(matches) != 1:
        raise ValueError('Cannot uniquely match the saved base staples to a source sheet. Restore the original source CSV before editing.')
    selections = []
    overlaps = []
    panels = run['selection_panels']
    for site in plan['sites']:
        name = site['name']
        groups = {panel['group'].split(' · ')[0] for panel in panels if name in panel.get('selected_names', [])}
        candidates = [view for view in app.set_views if view.title in groups]
        if len(candidates) != 1:
            raise ValueError('Cannot restore the replacement panel for ' + name)
        view = candidates[0]
        path = Path(sources.get('views', {}).get(view.title, {}).get('path', view.path_var.get()))
        # Alternate biotin and edge sources are routed by the existing panel.
        paths = view.replacement_sources([name])
        source_path, plate, stock, _names = paths[0]
        if source_path == Path(view.path_var.get()):
            source_path = path
        rows, _ = parse_source2(source_path)
        source = next((row for row in rows if row['Name'] == name), None)
        saved = site['replacement']
        if source is None or plate != saved['Source Plate Name'] or source['Well'] != saved['Source Well'] or source['Sequence'] != saved['Sample Comments'].split('Sequence: ')[-1]:
            raise ValueError('The source sheet no longer matches the saved staple: ' + name)
        target = mixing['desired'][1] * site['original_full_volume_nl'] / plan['base_transfer_volume_nl']
        expected_stock = mixing['staple'][0] * site['original_full_volume_nl'] / site['replacement_full_volume_nl']
        if abs(stock - expected_stock) > 1e-6:
            raise ValueError('The saved stock concentration no longer matches the panel for ' + name)
        plain = next((raw for raw, variant in getattr(view, 'smart_variants', {}).items()
                      if variant['name'] == name), name)
        if plain not in view.variables and not (view.title == 'MK_fold' and plain in book_names):
            raise ValueError('The replacement editor no longer has a control for ' + name)
        selections.append((view, path, plain, site['fraction'], target))
        if plain != name:
            target_well = view.smart_variants[plain]['replace_well'].upper()
            options = []
            for r1 in app.set_views:
                if r1.title not in {'PAINT R1', 'LowConc PAINT R1'}:
                    continue
                saved = sources.get('views', {}).get(r1.title, {})
                r1_path = Path(saved.get('path', r1.path_var.get()))
                rows, _ = parse_source2(r1_path)
                for row in rows:
                    if row['Replace Well'].upper() == target_well and row['Name'].endswith('_R1'):
                        priority = 0 if row['Name'] in saved.get('raw_selected', []) else 1 if r1.title == 'LowConc PAINT R1' else 2
                        options.append((priority, r1, r1_path, row['Name']))
            if not options:
                raise ValueError('Cannot restore the R1 selection for combined lock ' + name)
            overlaps.append(min(options, key=lambda option: option[0])[1:])
    return dict(base=matches[0], selections=selections, overlaps=overlaps, book=book,
                mixing=mixing, plan=plan, sources=sources)


def restore_editor(app, run, prepared):
    """Apply a validated snapshot; the stored row remains untouched."""
    from picklist_app import MANUAL_HINGE_TYPES
    for view in app.set_views:
        view.clear()
        view.new_selection_concentration.set('')
        view.replacement_percentage.set('100%')
        if view.title == 'MK_fold' and prepared['book']:
            view.book_var.set(prepared['book'])
    label, path = prepared['base']
    if label:
        app.base_plate.set(label)
    app.base_path.set(str(path))
    app.hinge_type.set(MANUAL_HINGE_TYPES[run.get('hinge_type', 'original')])
    plan = prepared['plan']
    if plan.get('hinge_mixture'):
        app.hinge_mixture_stock_um.set(str(plan['hinge_mixture']['total_concentration_nm'] / 1000))
    app.manual_minimum_transfer.set(str(plan['minimum_transfer_nl']))
    app.manual_transfer_increment.set(str(plan['transfer_increment_nl']))
    for key, vector in prepared['mixing'].items():
        getattr(app, key).set(','.join(map(str, vector)))
    app.max_volume.set(str(plan['max_destination_volume_ul']))
    app.source_plate_type.set(run['picklist'][0]['Source Plate Type'])
    app.destination_plate_size.set(str(run.get('destination_plate_size', 384)))
    app.destination_plate.set(run['destination_plate_name'])
    app.starting_well.set('')
    app.destination_wells.set(','.join(run['destination_wells']))
    guard = app.barcode_guard
    guard.auto_assign.set(False)
    barcode = run.get('barcode_record')
    if barcode:
        guard.enabled.set(False)
        guard.apply_schema(barcode['schema'], barcode['bit_count'])
        guard.experiment.set(barcode['experiment'])
    else:
        guard.enabled.set(False)
    refreshed = set()
    for view, path, name, fraction, target in prepared['selections']:
        if view.title not in refreshed:
            view.path_var.set(str(path))
            view.refresh()
            saved = prepared['sources'].get('views', {}).get(view.title, {})
            view.desired_concentration_nm.set(str(saved.get('target', target)))
            refreshed.add(view.title)
        view.variables[name].set(True)
        view.site_fractions[name] = fraction
        saved = prepared['sources'].get('views', {}).get(view.title, {})
        if name in saved.get('site_concentrations_nm', {}) or abs(target - float(view.desired_concentration_nm.get())) > 1e-9:
            view.site_concentrations_nm[name] = target
    # A combined Smart lock is represented by a lock plus its absorbed R1
    # selection in the UI, so restore that explicit overlap too.
    for view, path, name in prepared['overlaps']:
        if view.title not in refreshed:
            view.path_var.set(str(path))
            view.refresh()
            refreshed.add(view.title)
        view.variables[name].set(True)
    app._selections_changed()
    for view in app.set_views:
        for name in view.variables:
            view._paint_square(name)
        view._update_selection_summary()


def stage_replacement(items, original, updated, plate_state, registry):
    """Replace one row and its recorded usage without double-counting transfers."""
    current = next((run for run in items if run['id'] == original['id']), None)
    if current != original:
        raise ValueError('This stored run changed or was removed during editing. Reopen it from Storage before updating.')
    state = deepcopy(plate_state)
    old_plate = original['destination_plate_name']
    released = original['id'] in state.get('released_storage_reservations', {}).get(old_plate, []) or old_plate in state.get('deleted_plates', [])
    if not released:
        usage = defaultdict(lambda: [0, 0.0])
        for row in original['picklist']:
            value = usage[row['Destination Plate Name'], row['Destination Well']]
            value[0] += 1
            value[1] += float(row['Transfer Volume'])
        for (plate, well), (count, volume) in usage.items():
            wells = state.get('plates', {}).get(plate, {}).get('wells', {})
            entry = wells.get(well)
            if entry:
                recorded = entry.get('transfer_count', 0) > 0 or entry.get('volume_nL', 0) > 0
                entry['transfer_count'] = max(0, entry.get('transfer_count', 0) - count)
                entry['volume_nL'] = max(0, entry.get('volume_nL', 0) - volume)
                if recorded and not entry['transfer_count'] and not entry['volume_nL']:
                    wells.pop(well)
    others = [run for run in items if run['id'] != original['id']]
    plate = updated['destination_plate_name']
    size = int(updated['destination_plate_size'])
    same_destination = plate == old_plate and updated['destination_wells'] == original['destination_wells'] and size == int(original.get('destination_plate_size', 384))
    if not (released and same_destination):
        used = occupied_destination_wells(state, plate, others)
        if used & set(updated['destination_wells']):
            raise ValueError('The updated destination wells are occupied by another run. Choose unused wells in Run & Mixing Settings.')
        sizes = {int(run.get('destination_plate_size', 384)) for run in others if run['destination_plate_name'] == plate}
        saved_size = state.get('plates', {}).get(plate, {}).get('plate_size')
        if saved_size is not None and used:
            sizes.add(int(saved_size))
        if sizes - {size} or set(updated['destination_wells']) - set(destination_wells(size)):
            raise ValueError('The updated destination plate size conflicts with its stored wells.')
        record_transfers(state, updated['picklist'])
        state['plates'][plate]['plate_size'] = size
        reservations = state.get('released_storage_reservations', {}).get(plate, [])
        if updated['id'] in reservations:
            reservations.remove(updated['id'])
    result = [deepcopy(updated if run['id'] == original['id'] else run) for run in items]
    records = storage_records(result)
    for record in storage_records([updated]):
        check_storage_unique(record, records)
    staged_registry = deepcopy(registry)
    staged_registry.reconcile_storage(records, save=False)
    for record in storage_records([updated]):
        staged_registry.check(record)
    return result, state, staged_registry.state
