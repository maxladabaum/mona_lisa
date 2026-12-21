"""Add barcode roles to Echo comments using saved logical-to-source mappings."""
import re


_ROLE = re.compile(r'Role: (?:Barcode bit \d+ \((?:ON|OFF; body staple)\)|Fiducial \((?:always ON|body staple)\)|Biotin)')


def annotate_picklist_comments(rows, plans, bit_groups, fiducials=()):
    from barcode_registry import location
    bits = {site: number for number, group in enumerate(bit_groups, 1) for site in group}
    fiducials = set(fiducials)

    def role(position, source_kind):
        if position in fiducials:
            return 'Fiducial ({})'.format('always ON' if source_kind == 'replacement' else 'body staple')
        if position in bits:
            return 'Barcode bit {} ({})'.format(bits[position], 'ON' if source_kind == 'replacement' else 'OFF; body staple')

    def key(source):
        return source.get('Source Plate Name'), source.get('Source Well')

    by_source, templates = {}, []
    for plan in plans:
        for site in (plan or {}).get('sites', []):
            position = site.get('position') or location(site['name'])
            for kind in ('original', 'replacement'):
                source = site.get(kind)
                label = ('Biotin' if kind == 'replacement' and site['name'].startswith('D-Biotin_')
                         else role(position, kind))
                if source is not None:
                    templates.append(source)
                    if label:
                        labels = by_source.setdefault(key(source), [])
                        if label not in labels:
                            labels.append(label)
    for row in [*rows, *templates]:
        labels = by_source.get(key(row), [])
        parts = [part for part in str(row.get('Sample Comments', '')).split(' | ') if part]
        if not labels and row.get('function') == 'biotin':
            labels = ['Biotin']
        if not labels:
            # Older RGB runs saved physical positions and source roles before
            # replacement plans were available. Never infer from well addresses.
            function = row.get('function', '')
            position = row.get('site_location')
            if isinstance(position, (list, tuple)) and len(position) == 2:
                kind = ('replacement' if function.startswith('PAINT extension (') else
                        'original' if function.startswith('body-PAINT competitor (') else None)
                label = role('-'.join(position), kind) if kind else None
                labels = [label] if label else []
        if not labels:
            staple = re.search(r'(?:^| \| )Staple: ([^|]+)', str(row.get('Sample Comments', '')))
            name = staple[1].strip() if staple else ''
            label = 'Biotin' if name.startswith('D-Biotin_') else role(location(name), 'replacement')
            labels = [label] if label else []
        if not labels:
            labels = list(dict.fromkeys(part.removeprefix('Role: ') for part in parts if _ROLE.fullmatch(part)))
        if labels:
            parts = [part for part in parts if not _ROLE.fullmatch(part)]
            row['Sample Comments'] = ' | '.join([*('Role: ' + label for label in labels), *parts])


def annotate_run_comments(run):
    """Annotate a run in place; callers inspecting/exporting Storage pass a copy."""
    from barcode_registry import layout
    barcode, design = run.get('barcode_record'), run.get('image_design')
    if barcode:
        groups = layout(barcode['schema'], barcode['bit_count'])
        fiducials = barcode['schema'].get('always_on_sites', [])
    elif design:
        groups = [['-'.join(site) for site in group] for group in design['barcode_sites']]
        fiducials = ['-'.join(site) for site in design.get('always_on_sites', [])]
    else:
        groups, fiducials = [], []
    annotate_picklist_comments(run.get('picklist', []),
                              [run.get('replacement_plan'), run.get('barcode_assignment')], groups, fiducials)
    return run
