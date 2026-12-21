"""Combine saved selections belonging to the same extension panel."""
from copy import deepcopy
import re


def merged_selection_panels(panels, barcode_panels=()):
    """Repair legacy split barcode panels without changing stored inputs.

    Barcode assignment snapshots preserve the original panel label. Older
    copies replaced that label with 'Barcode <bits>'; recover it before merging
    selections, using the source group and geometry to keep other faces apart.
    """
    def geometry(panel):
        return (panel.get('group'), tuple(panel.get('rows', [])), tuple(panel.get('columns', [])),
                panel.get('spacing_x_nm'), panel.get('spacing_y_nm'), bool(panel.get('mirror_columns', False)))

    def extension_label(panel):
        names = panel.get('selected_names', [])
        if names and all(name.startswith('U-Apt_') for name in names):
            return 'U-Apt R1' if all(name.endswith('_R1') for name in names) else 'U-Apt'
        if names and all(name.startswith('U-PAINT_') for name in names):
            return 'U-PAINT'

    result = []
    for source in panels:
        panel = deepcopy(source)
        if re.fullmatch(r'Barcode [01]+', str(panel.get('label', ''))):
            original = next((p for p in barcode_panels if geometry(p) == geometry(panel)
                             and not str(p.get('label', '')).startswith('Barcode ')), None)
            label = original.get('label') if original else extension_label(panel)
            if label:
                panel['label'] = label
        # Incomplete historical snapshots cannot safely be merged by geometry.
        target = next((p for p in result if panel.get('rows') and panel.get('columns')
                       and geometry(p) == geometry(panel) and p.get('label') == panel.get('label')), None)
        if target is None:
            result.append(panel)
            continue
        selections = dict(zip(target.get('selected_names', []), target.get('selected', [])))
        selections.update(zip(panel.get('selected_names', []), panel.get('selected', [])))
        target['selected_names'] = list(selections)
        target['selected'] = list(selections.values())
        target['active'] = [list(position) for position in dict.fromkeys(
            tuple(position) for p in (target, panel) for position in p.get('active', []))]
        for field in ('site_fractions', 'site_concentrations_nm'):
            target.setdefault(field, {}).update(panel.get(field, {}))
    return result
