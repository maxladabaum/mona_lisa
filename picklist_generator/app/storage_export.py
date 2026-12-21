"""Export-only source exclusions and their contributions to the mixing recipe."""
from collections import defaultdict
from copy import deepcopy
from math import fsum, isfinite
from pathlib import Path
import re

from barcode_comments import annotate_run_comments
from picklist_core import (calculate_mixing_volumes, combine_picklists, parse_source1,
                          parse_source2, separate_mixing_recipes, write_csv)


MASTER_STOCK_NM = 200000.0


def _sequence(comments):
    # Manual runs label the sequence; RGB runs append a bare sequence after
    # role annotations. Both may contain whitespace within the DNA itself.
    parts = [part.strip() for part in str(comments).split('|')]
    sequence = next((part.removeprefix('Sequence:').strip() for part in parts
                     if part.startswith('Sequence:')), parts[-1])
    return re.sub(r'\s+', '', sequence).upper()


def _stock_catalog():
    """Known 200 µM stock locations, matched by sequence rather than well address."""
    directory = Path(__file__).resolve().parents[1] / 'replacement_sheets'
    catalog = defaultdict(list)
    for filename, plate in [('PAINT_replace.csv', 'SourcePlate5[5]'),
                            ('PAINT_R1_replace.csv', 'SourcePlate6[6]')]:
        rows, _ = parse_source2(directory / filename)
        for row in rows:
            catalog[_sequence(row['Sequence'])].append((plate, source_key({'Source Well': row['Well']})[1], row['Name']))
    rows, plate = parse_source1(directory / 'book_base.csv')
    for row in rows:
        catalog[_sequence(row['Sequence'])].append((plate, source_key({'Source Well': row['Well']})[1], 'Base staple'))
    return catalog


def _source_details(run, key, rows, catalog):
    plan = run.get('replacement_plan') or {}
    mixing = plan.get('mixing')
    if not mixing:
        raise ValueError("'{}' lacks saved stock/mixing inputs. Regenerate and store the run before converting staples to 200 µM.".format(run.get('run_name', 'run')))
    base_stock = float(mixing['staple'][0])
    candidates = []
    name = ''
    for site in plan.get('sites', []):
        for kind in ('original', 'replacement'):
            source = site.get(kind)
            if source and source_key(source) == key:
                stock = base_stock
                if kind == 'replacement':
                    stock *= float(site['original_full_volume_nl']) / float(site['replacement_full_volume_nl'])
                    name = site['name']
                candidates.append(stock)
    if not candidates and all('Tab: Base |' in str(row.get('Sample Comments', '')) for row in rows):
        candidates.append(base_stock)
    if not candidates or any(not isfinite(value) or value <= 0 or abs(value - candidates[0]) > 1e-6 for value in candidates):
        raise ValueError('Missing or inconsistent saved stock concentration for {} / {}.'.format(*key))
    stock = candidates[0]
    sequences = {_sequence(row.get('Sample Comments', '')) for row in rows}
    if len(sequences) != 1:
        raise ValueError('Conflicting staple identities at {} / {}.'.format(*key))
    sequence = next(iter(sequences))
    locations = catalog.get(sequence, [])
    if name:
        locations = [location for location in locations if location[2] == name]
    if abs(stock - MASTER_STOCK_NM) < 1e-6:
        stock_plate, stock_well = key
        note = 'Use the saved 200 µM source stock.'
    elif len(locations) == 1:
        stock_plate, stock_well, catalog_name = locations[0]
        name = name or catalog_name
        note = '200 µM stock location from the standard source map; picklist source is a working stock.'
    else:
        stock_plate, stock_well = '', ''
        note = 'Use the corresponding 200 µM stock. Its physical location is not recorded; picklist source is a reference only.'
    note += ' Stock buffer: TE {:g}X; Mg {:g} mM; Na {:g} mM.'.format(*mixing['staple'][1:])
    return dict(staple_name=name or 'Staple {} / {}'.format(*key),
                original_stock_um=stock / 1000, stock_concentration_um=200.0,
                stock_plate_name=stock_plate, stock_well=stock_well, stock_note=note,
                sequence=sequence)


def source_key(row):
    well = str(row.get('Source Well', '')).strip().upper()
    match = re.fullmatch(r'([A-Z]+)0*(\d+)', well)
    if match:
        well = '{}{:02d}'.format(match[1], int(match[2]))
    return str(row.get('Source Plate Name', '')).strip(), well


def source_choices(runs):
    """Show saved roles and comments, with separate choices for each source plate."""
    choices = defaultdict(set)
    for run in runs:
        for row in annotate_run_comments(deepcopy(run))['picklist']:
            choices[source_key(row)].add(str(row.get('Sample Comments', '')))
    return [(key, ' | '.join(sorted(comments))) for key, comments in sorted(choices.items())]


def prepare_storage_export(runs, excluded_sources=()):
    """Copy runs, removing transfers and moving their recipe share to manual additions.

    Recipe volumes may describe an aliquot of a pooled picklist. Scale excluded
    stocks by the saved staple aliquot / full pool volume, not by reaction count.
    """
    combine_picklists([run['picklist'] for run in runs])
    recipes = separate_mixing_recipes([run['mixing_recipe'] for run in runs])
    result = deepcopy(runs)
    excluded = {source_key({'Source Plate Name': plate, 'Source Well': well})
                for plate, well in excluded_sources}
    catalog = _stock_catalog() if excluded else {}
    for run, recipe in zip(result, recipes):
        run['mixing_recipe'] = recipe
        original = run['picklist']
        removed = [row for row in original if source_key(row) in excluded]
        if not removed:
            continue
        kept = [row for row in original if source_key(row) not in excluded]
        if not kept:
            raise ValueError("Exclusions remove every transfer from '{}'. Keep at least one source well for each run.".format(run.get('run_name', 'run')))
        staples = [row for row in recipe if row['Reagent'] == 'Staple mix (from picklist)']
        if len(staples) != 1:
            raise ValueError("Cannot adjust '{}': expected one 'Staple mix (from picklist)' recipe row.".format(run.get('run_name', 'run')))
        volumes = [float(row['Transfer Volume']) for row in original]
        if any(not isfinite(volume) or volume < 0 for volume in volumes) or fsum(volumes) <= 0:
            raise ValueError('Picklist transfer volumes must be finite, nonnegative, and total more than zero.')
        staple_volume = staples[0]['Volume_uL']
        if not isfinite(staple_volume) or staple_volume < 0:
            raise ValueError('Staple mix recipe volume must be finite and nonnegative.')
        scale = staple_volume / fsum(volumes)
        by_source = defaultdict(list)
        for row in removed:
            by_source[source_key(row)].append(row)
        additions = []
        for (plate, well), rows in sorted(by_source.items()):
            details = _source_details(run, (plate, well), rows, catalog)
            volume = fsum(float(row['Transfer Volume']) for row in rows)
            additions.append(dict(source_plate_name=plate, source_well=well,
                                  omitted_transfer_volume_nl=volume,
                                  recipe_volume_ul=volume * scale * details['original_stock_um'] / 200,
                                  reagent='Master mix staple (200 uM): {} / {}'.format(plate, well),
                                  **details))
        remaining_volume = fsum(float(row['Transfer Volume']) for row in kept) * scale
        total_staple_volume = remaining_volume + fsum(entry['recipe_volume_ul'] for entry in additions)
        mixing = run['replacement_plan']['mixing']
        per_staple_volume = float(mixing['desired'][0]) * float(mixing['desired'][1]) / float(mixing['staple'][0])
        if per_staple_volume <= 0:
            raise ValueError('A positive saved staple target is required for master-mix conversion.')
        # All staple stocks use the saved staple buffer composition. Rebalance
        # buffer carryover as well as water after changing the stock volumes.
        recipe = calculate_mixing_volumes(number_of_staples=total_staple_volume / per_staple_volume, **mixing)
        recipe[0]['Volume_uL'] = remaining_volume
        recipe[1:1] = [{'Reagent': entry['reagent'], 'Volume_uL': entry['recipe_volume_ul']} for entry in additions]
        run['mixing_recipe'] = recipe
        run['source_exclusions'] = dict(
            note='Add omitted staples from 200 µM stocks in the saved staple buffer. Buffer and water additions are rebalanced to preserve the saved final composition.',
            sources=additions, omitted_transfers=removed)
        # Retain wells whose entire contribution is now supplied manually.
        run['destination_plate_name'] = run.get('destination_plate_name') or original[0]['Destination Plate Name']
        run['destination_wells'] = list(dict.fromkeys(row['Destination Well'] for row in original))
        run['picklist'] = kept
    return result


MASTER_COLUMNS = ('Reagent', 'Source plate', 'Source well', 'Stock concentration (uM)',
                  'Picklist source plate', 'Picklist source well', 'Stock details',
                  'Total required (uL)', 'Common mix per run (uL)', 'Common mix batch (uL)',
                  'Common mix batch 125% (uL)',
                  'Additional across runs (uL)')
RUN_COLUMNS = ('Run', 'Destination plate', 'Destination wells', 'Reagent',
               'Source plate', 'Source well', 'Stock concentration (uM)', 'Stock details',
               'Required (uL)', 'From common mix (uL)', 'Add separately (uL)')


def master_mix_tables(runs):
    """Sum one recipe per pooled run, keeping variable additions out of the common mix."""
    amounts, descriptions = [], {}
    echo_volumes = []
    for run in runs:
        volumes = defaultdict(list)
        additions = {entry['reagent']: entry for entry in (run.get('source_exclusions') or {}).get('sources', [])}
        mixing = (run.get('replacement_plan') or {}).get('mixing', {})
        buffer_keys = {'Scaffold': 'scaffold'}
        for row in run['mixing_recipe']:
            reagent, volume = row['Reagent'], float(row['Volume_uL'])
            if not isfinite(volume) or volume < 0:
                raise ValueError('Master-mix recipe volumes must be finite and nonnegative.')
            if reagent == 'Staple mix (from picklist)':
                echo_volumes.append(volume)
                continue
            source = additions.get(reagent)
            if source:
                label = source['staple_name']
                details = source['stock_note'] + ' Sequence: ' + source['sequence']
                description = (label, source['stock_plate_name'], source['stock_well'], 200,
                               source['source_plate_name'], source['source_well'], details)
            else:
                stock_key = (buffer_keys.get(reagent) or ('te_10x' if reagent.endswith('X TE') else
                             'magnesium' if reagent.startswith('Mg (') else
                             'sodium' if reagent.startswith('Na (') else None))
                stock = mixing.get(stock_key)
                details = ('DNA {:g} nM; TE {:g}X; Mg {:g} mM; Na {:g} mM'.format(*stock)
                           if stock else 'Water' if reagent == 'DI Water' else 'Use the stock from the saved recipe.')
                description = (reagent, '', '', '', '', '', details)
            # Include stock composition and source identity so incompatible stocks
            # never become a single ingredient just because their labels match.
            descriptions[description] = description
            volumes[description].append(volume)
        amounts.append({key: fsum(values) for key, values in volumes.items()})
    common = {key: min(values.get(key, 0.0) for values in amounts) for key in descriptions}
    totals = {key: fsum(values.get(key, 0.0) for values in amounts) for key in descriptions}
    rows = [dict(zip(MASTER_COLUMNS, (*description, totals[key], common[key], common[key] * len(runs),
                                     common[key] * len(runs) * 1.25,
                                     max(0.0, totals[key] - common[key] * len(runs)))))
            for key, description in descriptions.items()]
    per_run = []
    for run, values in zip(runs, amounts):
        for key, required in values.items():
            reagent, plate, well, concentration, _, _, details = descriptions[key]
            per_run.append(dict(zip(RUN_COLUMNS, (
                run.get('run_name', ''), run.get('destination_plate_name', ''),
                ', '.join(run.get('destination_wells') or dict.fromkeys(row['Destination Well'] for row in run['picklist'])),
                reagent, plate, well, concentration, details, required, common[key], max(0.0, required - common[key])))))
    summary = dict(recipe='master_mix_recipe.csv', per_run='master_mix_per_run.csv',
                   instructions='master_mix_README.txt', run_count=len(runs),
                   destination_well_count=len({(row['Destination Plate Name'], row['Destination Well'])
                       for run in runs for row in [*run['picklist'], *(run.get('source_exclusions') or {}).get('omitted_transfers', [])]}),
                   staple_stock_concentration_um=200,
                   common_mix_per_run_ul=fsum(common.values()),
                   common_mix_batch_ul=fsum(common.values()) * len(runs),
                   common_mix_batch_125_percent_ul=fsum(common.values()) * len(runs) * 1.25,
                   common_mix_optional_excess_percent=25,
                   total_manual_additions_ul=fsum(totals.values()),
                   total_echo_aliquot_ul=fsum(echo_volumes), excess_percent=0)
    return dict(rows=rows, per_run=per_run, summary=summary)


def write_master_mix_export(output, tables):
    summary = tables['summary']
    write_csv(output / summary['recipe'], tables['rows'], MASTER_COLUMNS)
    write_csv(output / summary['per_run'], tables['per_run'], RUN_COLUMNS)
    (output / summary['instructions']).write_text(
        'MASTER MIX: {run_count} stored-run recipes covering {destination_well_count} Echo destination wells.\n'
        'Each stored run is one synthesis recipe. Echo wells belonging to the same run are pooled; do not multiply its recipe by its well count.\n\n'
        'master_mix_recipe.csv: Total required sums all manual additions across the selected recipes. It excludes Staple mix (from picklist), which is supplied by Echo.\n'
        'Prepare the Common mix batch column, then dispense {common_mix_per_run_ul:.10g} uL to each run. Total common mix: {common_mix_batch_ul:.10g} uL.\n'
        'Alternatively, prepare the Common mix batch 125% column for 25% extra mix: {common_mix_batch_125_percent_ul:.10g} uL total. Choose one batch column; do not add them together. Dispense the same {common_mix_per_run_ul:.10g} uL per run.\n'
        'master_mix_per_run.csv: Add separately lists each run\'s top-ups after its common-mix aliquot. Add its remaining Echo staple pool as specified in the individual mixing recipe.\n'
        'Do not pool the Total required column when top-ups differ between runs: its purpose is to report batch reagent requirements.\n\n'
        'Omitted staples use 200 uM stocks in the saved staple buffer composition. Source plate/well identifies the 200 uM stock when known; Picklist source plate/well identifies the original working stock. Blank stock locations mean the 200 uM location is not recorded; consult Stock details and sequence.\n'
        'Individual recipes rebalance TE, Mg, Na and water to the saved final composition.\n'
        'Total manual additions: {total_manual_additions_ul:.10g} uL. Total remaining Echo aliquots: {total_echo_aliquot_ul:.10g} uL.\n'
        'Only the Common mix batch 125% column includes 25% pipetting excess. Standard totals, per-run aliquots, and separate top-ups include no excess.\n'.format(**summary), encoding='utf-8')


def choose_excluded_sources(parent, runs):
    """Return selected (plate, well) pairs, or None when the export is cancelled."""
    import tkinter as tk
    from tkinter import simpledialog, ttk

    choices = source_choices(runs)

    class SourceDialog(simpledialog.Dialog):
        def body(self, master):
            self.selected = set()
            ttk.Label(master, text='Select source wells to supply in the master mix. Click a row to toggle it.').pack(anchor='w')
            ttk.Label(master, text='Master-mix staples use 200 µM stocks in the saved staple buffer; recipes rebalance buffer and water.').pack(anchor='w')
            self.query = tk.StringVar()
            ttk.Label(master, text='Filter by plate, well, or comments (e.g. Fiducial or Biotin):').pack(anchor='w', pady=(10, 0))
            entry = ttk.Entry(master, textvariable=self.query)
            entry.pack(fill='x')
            frame = ttk.Frame(master)
            frame.pack(fill='both', expand=True, pady=8)
            self.tree = ttk.Treeview(frame, columns=('omit', 'plate', 'well', 'comments'), show='headings', height=18)
            for name, title, width in [('omit', 'Omit', 50), ('plate', 'Source plate', 160),
                                       ('well', 'Well', 60), ('comments', 'Comments', 620)]:
                self.tree.heading(name, text=title)
                self.tree.column(name, width=width)
            scrollbar = ttk.Scrollbar(frame, orient='vertical', command=self.tree.yview)
            self.tree.configure(yscrollcommand=scrollbar.set)
            scrollbar.pack(side='right', fill='y')
            self.tree.pack(fill='both', expand=True)
            self.tree.bind('<ButtonRelease-1>', self.toggle)
            self.tree.bind('<space>', lambda _event: self.toggle_id(self.tree.focus()))
            actions = ttk.Frame(master)
            actions.pack(fill='x')
            ttk.Button(actions, text='Omit all shown', command=self.select_shown).pack(side='left')
            ttk.Button(actions, text='Clear all omissions', command=self.clear).pack(side='left', padx=8)
            self.summary = tk.StringVar()
            ttk.Label(actions, textvariable=self.summary).pack(side='right')
            self.query.trace_add('write', lambda *_args: self.refresh())
            self.refresh()
            return entry

        def refresh(self):
            self.tree.delete(*self.tree.get_children())
            query = self.query.get().casefold().strip()
            for index, (key, comments) in enumerate(choices):
                if query in ' '.join((*key, comments)).casefold():
                    self.tree.insert('', 'end', iid=str(index), values=(
                        'Yes' if key in self.selected else '', *key, comments))
            self.summary.set('{} source well(s) omitted'.format(len(self.selected)))

        def toggle(self, event):
            self.toggle_id(self.tree.identify_row(event.y))

        def toggle_id(self, item):
            if item:
                key = choices[int(item)][0]
                self.selected.symmetric_difference_update({key})
                self.tree.set(item, 'omit', 'Yes' if key in self.selected else '')
                self.summary.set('{} source well(s) omitted'.format(len(self.selected)))

        def select_shown(self):
            self.selected.update(choices[int(item)][0] for item in self.tree.get_children())
            self.refresh()

        def clear(self):
            self.selected.clear()
            self.refresh()

        def apply(self):
            self.result = self.selected

    return SourceDialog(parent, title='Omit source wells from combined export').result
