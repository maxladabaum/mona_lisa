"""Create independent repeat syntheses from stored runs without changing originals."""
from copy import deepcopy
from datetime import datetime, timezone
from uuid import uuid4
import math
from selection_snapshots import merged_selection_panels


def parse_replacement_percentage(value):
    if value is None or str(value).strip() == '':
        return None
    try:
        percentage = float(value)
    except (TypeError, ValueError):
        raise ValueError('Replacement percentage must be a number from 0 to 100, or blank to keep the original.') from None
    if not math.isfinite(percentage) or not 0 <= percentage <= 100:
        raise ValueError('Replacement percentage must be between 0 and 100.')
    return percentage


def editable_replacement_sites(run):
    from barcode_registry import layout, location
    protected = set()
    barcode = run.get('barcode_record') or run.get('barcode_assignment')
    if barcode:
        protected = {site for group in layout(barcode['schema'], barcode['bit_count']) for site in group}
        protected.update(barcode['schema'].get('always_on_sites', []))
    return [site for site in run['replacement_plan']['sites'] if site['editable']
            and not site['name'].startswith('D-Biotin_')
            and (site.get('position') or location(site['name'])) not in protected]


def full_biotin_fractions(run):
    """Restore previously diluted biotin when making a new copy."""
    return {site['name']: 1.0 for site in run['replacement_plan']['sites']
            if site['name'].startswith('D-Biotin_') and site['fraction'] != 1.0}


def available_replacement_percentages(runs):
    """Intersect valid droplet splits for every editable site in the copied batch."""
    from picklist_core import replacement_fractions, valid_transfer
    constraints = set()
    for run in runs:
        plan = run.get('replacement_plan')
        if not plan or plan.get('version') != 1 or not plan.get('mixing'):
            return []
        for site in editable_replacement_sites(run):
            constraints.add((plan['base_transfer_volume_nl'], site['original_full_volume_nl'],
                             site['replacement_full_volume_nl'], plan['minimum_transfer_nl'],
                             plan['transfer_increment_nl'], site['original'] is not None))
    fractions = None
    for base, original, replacement, minimum, increment, has_original in sorted(constraints):
        try:
            options = replacement_fractions(base, original / base, 1, replacement / original, minimum, increment)
        except (ValueError, ZeroDivisionError):
            return []
        candidates = options if fractions is None else fractions
        fractions = [f for f in candidates if (has_original or math.isclose(f, 1, abs_tol=1e-9))
                     and any(math.isclose(f, option, rel_tol=0, abs_tol=1e-9) for option in options)
                     and valid_transfer(original * (1 - f), minimum, increment)
                     and valid_transfer(replacement * f, minimum, increment)]
        if not fractions:
            return []
    return [fraction * 100 for fraction in fractions or []]


def change_replacement_percentage(run, percentage, plate_size):
    """Rebuild a copy from its saved source volumes and mixing inputs, never live settings."""
    percentage = parse_replacement_percentage(percentage)
    result = deepcopy(run)
    if percentage is None:
        return result
    plan = result.get('replacement_plan')
    if not plan or plan.get('version') != 1 or not plan.get('mixing'):
        raise ValueError("'{}' lacks saved replacement/mixing inputs. Generate and store that run again before pasting with a changed percentage.".format(run['run_name']))
    sites = editable_replacement_sites(result)
    fractions = {site['name']: percentage / 100 for site in sites}
    fractions.update(full_biotin_fractions(result))
    if not fractions:
        return result
    result = apply_site_fractions(result, fractions, plate_size)
    result['replacement_percentage'] = percentage
    return result


def apply_site_fractions(run, fractions, plate_size, removed_sources=()):
    """Rebuild physical transfers and recipes for explicit per-site fractions."""
    from app_state import destination_wells
    from barcode_registry import location
    from picklist_core import assign_transfer_destinations, calculate_mixing_volumes, valid_transfer
    result = deepcopy(run)
    plan = result['replacement_plan']
    barcode = result.get('barcode_record')
    sites = [site for site in plan['sites'] if site['name'] in fractions]
    if {site['name'] for site in sites} != set(fractions):
        raise ValueError('Saved source details are missing for one or more barcode sites. Generate and store the run again.')
    minimum, increment = plan['minimum_transfer_nl'], plan['transfer_increment_nl']
    def key(source):
        return source['Source Plate Name'], source['Source Well']
    changed_sources = {key(source) for site in sites for source in (site['original'], site['replacement']) if source}
    changed_sources.update(removed_sources)
    transfers = [row for row in result['picklist'] if key(row) not in changed_sources]
    for site in sites:
        fraction = fractions[site['name']]
        for field, volume in (('original', site['original_full_volume_nl'] * (1 - fraction)),
                              ('replacement', site['replacement_full_volume_nl'] * fraction)):
            if not valid_transfer(volume, minimum, increment):
                raise ValueError("{}: {:g}% requires {:g} nL for {}. Transfers need a minimum of {:g} nL and increments of {:g} nL; choose a compatible percentage.".format(
                    run['run_name'], fraction * 100, volume, site['name'], minimum, increment))
            volume = round(volume / increment) * increment
            if not volume:
                continue
            if site[field] is None:
                raise ValueError('The original staple source is missing for {}.'.format(site['name']))
            for _ in range(plan['transfers_per_source']):
                transfers.append(dict(site[field], **{'Transfer Volume': volume}))
        site['fraction'] = fraction
    transfers = assign_transfer_destinations(transfers, destination_wells(plate_size), result['destination_plate_name'],
                                             plan['max_destination_volume_ul'])
    total = sum(row['Transfer Volume'] for row in transfers)
    recipe = calculate_mixing_volumes(number_of_staples=total / (plan['base_transfer_volume_nl'] * plan['transfers_per_source']),
                                     **plan['mixing'])
    if recipe[0]['Volume_uL'] > total / 1000 + 1e-9:
        raise ValueError('Requested staple mix exceeds the available picklist volume.')
    result.update(picklist=transfers, mixing_recipe=recipe, transfer_count=len(transfers),
                  destination_wells=list(dict.fromkeys(row['Destination Well'] for row in transfers)))
    changed = {site['name']: site for site in sites}
    for panel in result.get('selection_panels', []):
        for name in changed.keys() & panel.get('site_fractions', {}).keys():
            panel['site_fractions'][name] = fractions[name]
    if barcode:
        for name in changed:
            position = location(name)
            if position is not None:
                barcode['fractions'][position] = fractions[name]
    if result.get('image_design'):
        from image_encoding import selection_panel
        design = result['image_design']
        design['site_fractions'].update({name: value for name, value in fractions.items() if location(name) is not None})
        for image_site in design['image_sites']:
            name = image_site['name']
            if name in changed:
                site = changed[name]
                fraction = fractions[name]
                image_site.update(replacement_fraction=fraction,
                                  replacement_nl=round(site['replacement_full_volume_nl'] * fraction / increment) * increment,
                                  original_nl=round(site['original_full_volume_nl'] * (1 - fraction) / increment) * increment)
                design['site_fractions'][name] = fraction
        result['selection_panels'][0] = selection_panel(design)
        result['design_names'] = [name for name, value in design['site_fractions'].items() if value > 0]
        result['design_names'].extend(row['Name'] for row in result.get('d_biotin', {}).get('staples', []))
        # Barcode-only edits do not change the image or its rendering settings.
        if design['image_sites'] != run['image_design']['image_sites']:
            for field in ('gaussian_reconstruction', 'alignment_simulation', 'alignment_example_seed', 'image_optimization'):
                result.pop(field, None)
    return result


def assign_fresh_barcodes(runs, registry, stored, plate_size):
    """Assign a whole copied batch transactionally, rebuilding actual binary transfers."""
    from barcode_registry import record, layout, location, from_rgb
    from image_encoding import encoding_scheme, selection_panel, validate_supported_bit_count
    results, assigned = [], []
    for source in runs:
        run = deepcopy(source)
        plan = run.get('replacement_plan')
        context = run.get('barcode_assignment')
        if not plan or not plan.get('mixing'):
            raise ValueError("'{}' lacks saved synthesis inputs for new barcode transfers. Generate and store it again before pasting.".format(run['run_name']))
        if run.get('image_design'):
            template = from_rgb(run, run.get('barcode_experiment', 'Default'))
        elif run.get('barcode_record'):
            template = deepcopy(run['barcode_record'])
        elif context:
            fractions = {site: 1.0 for site in context['schema'].get('always_on_sites', [])}
            template = record(context['schema'], context['bit_count'], fractions, context['experiment'],
                              run['source_run_id'], run['run_name'], run['destination_plate_name'], run['destination_wells'])
        else:
            raise ValueError("'{}' lacks a saved barcode schema/source. Generate and store it again using the barcode assignment settings.".format(run['run_name']))
        template.update(id=run['source_run_id'], run_name=run['run_name'])
        validate_supported_bit_count(template['bit_count'])
        template.pop('replicate_of', None)
        controlled = {position for group in layout(template['schema'], template['bit_count']) for position in group}
        controlled.update(template['schema'].get('always_on_sites', []))
        name_positions = {site['name']: site.get('position') or location(site['name']) for site in plan['sites']}
        removed = set()
        if context and not run.get('image_design'):
            old_sites = [site for site in plan['sites'] if (site.get('position') or location(site['name'])) in controlled]
            removed = {(row['Source Plate Name'], row['Source Well']) for site in old_sites
                       for row in (site['original'], site['replacement']) if row}
            plan['sites'] = [site for site in plan['sites'] if site not in old_sites] + deepcopy(context['sites'])
        by_position = {site.get('position') or location(site['name']): site for site in plan['sites']}
        missing = controlled - set(by_position)
        if missing:
            raise ValueError("'{}' is missing saved ON/OFF sources for barcode sites {}. Generate and store it again before pasting.".format(
                run['run_name'], ', '.join(sorted(missing))))
        parity = bool(run.get('image_design') and encoding_scheme(run['image_design']['encoding_scheme']).parity)
        try:
            candidate = registry.unused_record(template, stored, assigned, even_parity=parity, randomize=True)
        except ValueError as exc:
            if 'All codes' in str(exc):
                raise ValueError('Cannot paste {} runs: codes were available for only {} copies in this attempt. '
                                 'No copies or reservations were saved.\n\n{}'.format(len(runs), len(assigned), exc)) from exc
            raise
        fractions = {by_position[position]['name']: candidate['fractions'][position] for position in controlled}
        fractions.update(full_biotin_fractions(run))
        for position in controlled:
            by_position[position]['editable'] = False
        run = apply_site_fractions(run, fractions, plate_size, removed)
        if run.get('image_design'):
            design = run['image_design']
            design['bits'] = list(map(int, candidate['bits']))
            design['barcode_code'] = int(candidate['bits'], 2)
            design['barcode_assignment'] = 'storage_auto'
            run['selection_panels'][0] = selection_panel(design)
        else:
            panels = []
            for panel in run.get('selection_panels', []):
                panel = deepcopy(panel)
                kept = [(name, position) for name, position in zip(panel.get('selected_names', []), panel.get('selected', []))
                        if (name_positions.get(name) or location(name)) not in controlled]
                if kept:
                    panel['selected_names'], panel['selected'] = map(list, zip(*kept))
                    for field in ('site_fractions', 'site_concentrations_nm'):
                        panel[field] = {name: value for name, value in panel.get(field, {}).items()
                                        if (name_positions.get(name) or location(name)) not in controlled}
                    panels.append(panel)
            barcode_panels = deepcopy(context['panels']) if context else deepcopy(run.get('selection_panels', []))
            for panel in barcode_panels:
                selected = [(name, position) for name, position in zip(panel.get('selected_names', []), panel.get('selected', []))
                            if location(name) in controlled and candidate['fractions'][location(name)] > 0]
                panel['selected_names'] = [name for name, _ in selected]
                panel['selected'] = [position for _, position in selected]
                panel['site_fractions'] = dict(fractions)
                if selected:
                    panels.append(panel)
            panels = merged_selection_panels(panels, (context or {}).get('panels', []))
            run['selection_panels'] = panels
            run['design_names'] = list(dict.fromkeys(name for panel in panels for name in panel.get('selected_names', [])))
        candidate.update(destination_plate_name=run['destination_plate_name'], destination_wells=list(run['destination_wells']))
        run.update(barcode_record=candidate, barcode_experiment=candidate['experiment'])
        from barcode_comments import annotate_run_comments
        annotate_run_comments(run)
        assigned.append(candidate)
        results.append(run)
    return results


def copied_run_names(original_names, existing_names=(), *, prefix='', suffix=''):
    """Apply literal affixes and keep copied names unique within Storage and the batch."""
    names = set(existing_names)
    prefix = prefix if prefix.strip() else ''
    suffix = suffix if suffix.strip() else ''
    result = []
    for original in original_names:
        base = str(original or 'Stored run')
        custom = bool(prefix or suffix)
        stem = (prefix + base + suffix).strip() if custom else base
        name, number = (stem, 1) if custom else (stem + ' (copy)', 2)
        while name in names:
            name = stem + (' (copy)' if number == 1 else ' (copy {})'.format(number))
            number += 1
        names.add(name)
        result.append(name)
    return result


def copy_storage_runs(runs, existing_names=(), *, prefix='', suffix=''):
    names = copied_run_names((run.get('run_name') for run in runs), existing_names, prefix=prefix, suffix=suffix)
    copies = deepcopy(runs)
    for source, run, name in zip(runs, copies, names):
        if not run.get('picklist') or not run.get('mixing_recipe'):
            raise ValueError('Each copied run needs a picklist and mixing recipe.')
        plate = run['picklist'][0]['Destination Plate Name']
        if any(row['Destination Plate Name'] != plate for row in run['picklist']):
            raise ValueError('Each copied run must use a single destination plate.')
        run['destination_plate_name'] = plate
        run['destination_wells'] = list(dict.fromkeys(row['Destination Well'] for row in run['picklist']))
        run.update(id=uuid4().hex, source_run_id=uuid4().hex, run_name=name,
                   copied_from_run_id=source.get('id'), created_utc=datetime.now(timezone.utc).isoformat(),
                   source_picklist_path='', source_recipe_path='', transfer_count=len(run['picklist']))
        # A copy is a repeat synthesis, not another member of the original image batch.
        if run.get('image_batch_id'):
            run['copied_from_image_batch_id'] = run.pop('image_batch_id')
        if not run.get('barcode_record') and run.get('image_design'):
            from barcode_registry import from_rgb
            run['barcode_record'] = from_rgb(source, source.get('barcode_experiment', 'Default'))
        if run.get('barcode_record'):
            entry = run['barcode_record']
            entry.pop('replicate_of', None)
            entry.update(id=run['source_run_id'], run_name=name, created_utc=run['created_utc'], released=False)
    return copies


def update_copy_barcode_destinations(runs):
    for run in runs:
        if run.get('barcode_record'):
            run['barcode_record'].update(destination_plate_name=run['destination_plate_name'],
                                         destination_wells=list(run['destination_wells']))
