"""Manual replacement barcode controls and shared reservation integration."""
from copy import deepcopy
import json
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from barcode_registry import (BarcodeRegistry, decode, from_rgb, layout, location, record,
                              storage_records, check_storage_unique)
from image_encoding import (default_barcode_schema, validate_barcode_schema, barcode_site_groups, SELECTABLE_SCHEMES,
                            BARCODE_SCHEMA_KEYS, SUPPORTED_BARCODE_BITS, validate_supported_bit_count)
from shared_barcodes import validate_shared_schema


class BarcodeGuard(ttk.LabelFrame):
    def __init__(self, parent, app, registry_path):
        super().__init__(parent, text='Barcode assignment & collision protection', padding=5)
        self.app = app
        self.registry = BarcodeRegistry(registry_path)
        self.enabled = tk.BooleanVar(value=app.config.get('manual_barcode_enabled', False))
        self.auto_assign = tk.BooleanVar(value=app.config.get('manual_barcode_auto_assign', False))
        self.schema = deepcopy(app.rgb_image_view.barcode_schema)
        self.experiment = app.rgb_image_view.barcode_experiment
        self.count = tk.StringVar(value=app.rgb_image_view.barcode_bit_count.get())
        self._schema_count = int(self.count.get())
        self._syncing_schema = False
        self.source = tk.StringVar(value=app.config.get('manual_barcode_source', 'LowConc PAINT R1'))
        self._last_experiment = self.experiment.get()
        self.status = tk.StringVar()
        self.schema_name = tk.StringVar(value=self.schema['name'])
        ttk.Checkbutton(self, text='Use barcodes for replacements',
                        variable=self.enabled).pack(anchor='w')
        ttk.Checkbutton(self, text='Assign a unique barcode automatically when preparing a run',
                        variable=self.auto_assign).pack(anchor='w')
        top = ttk.Frame(self); top.pack(fill='x')
        ttk.Label(top,text='Experiment / pool').pack(side='left')
        ttk.Entry(top,textvariable=self.experiment,width=18).pack(side='left',padx=4)
        ttk.Label(top,text='Bits').pack(side='left')
        self.bit_count_picker = ttk.Combobox(top,textvariable=self.count,values=SUPPORTED_BARCODE_BITS,state='readonly',width=3)
        self.bit_count_picker.pack(side='left',padx=4)
        ttk.Label(top,textvariable=self.schema_name,wraplength=180).pack(side='left',padx=4)
        for label, callback in [('Load shared schema…',self.load_schema),
                                ('Import used codes…',self.import_log),('Registry…',self.show_registry)]:
            ttk.Button(top,text=label,command=callback).pack(side='left',padx=3)
        actions = ttk.Frame(self); actions.pack(fill='x',pady=3)
        ttk.Label(actions,text='Apply unused code to').pack(side='left')
        ttk.Combobox(actions,textvariable=self.source,values=[v.title for v in app.set_views],state='readonly',width=20).pack(side='left',padx=4)
        ttk.Button(actions,text='Assign unique barcode',command=self.select_unused).pack(side='left',padx=4)
        ttk.Label(actions,textvariable=self.status,wraplength=500).pack(side='left',padx=4)
        ttk.Label(self, text='Click Assign unique barcode again to try another random unused code. Previewing codes does not reserve them.').pack(anchor='w')
        ttk.Label(self,text='Barcode bits, sites, and fiducials are shared with RGB Image. New assignments avoid all barcodes in Storage. Pasted runs receive fresh codes.').pack(anchor='w')
        ttk.Label(self, text='Amber outlines mark barcode bits; purple outlines mark permanent fiducials. Reserve these sites when choosing your design.').pack(anchor='w')
        self.sync_storage()
        legacy_count=sum(not item.get('barcode_record') and not item.get('image_design') for item in app._storage_items())
        if legacy_count:
            ttk.Label(self,text=f'{legacy_count} older manual runs lack barcode metadata; import their used-code log before treating codes as available.',
                      foreground='#a40000',wraplength=1000).pack(anchor='w')
        self.experiment.trace_add('write',self.changed)
        self.count.trace_add('write',self.changed)
        self.enabled.trace_add('write',self.changed)
        self.auto_assign.trace_add('write', self._auto_changed)
        self.source.trace_add('write', self.changed)
        self.refresh()

    def changed(self,*_args):
        if self._syncing_schema:
            return
        rgb = self.app.rgb_image_view
        if self.count.get() != rgb.barcode_bit_count.get():
            rgb.barcode_bit_count.set(self.count.get())
            rgb._bit_count_changed()
            if self.count.get() != rgb.barcode_bit_count.get():
                self._syncing_schema = True
                self.count.set(rgb.barcode_bit_count.get())
                self._syncing_schema = False
                return
        self.app.config.update(barcode_experiment=self.experiment.get(),manual_barcode_bits=int(self.count.get()),manual_barcode_schema=deepcopy(self.schema),
                               manual_barcode_enabled=self.enabled.get(), manual_barcode_auto_assign=self.auto_assign.get(),
                               manual_barcode_source=self.source.get())
        self.app._schedule_config_save()
        self.app._invalidate_preview()
        if self.experiment.get() != self._last_experiment:
            self._last_experiment = self.experiment.get()
            self.app.rgb_image_view._invalidate()
        self.refresh()

    def sync_from_rgb(self):
        rgb = self.app.rgb_image_view
        def controlled(schema, count):
            groups = barcode_site_groups(count, schema, validate_overlaps=False)
            return {'-'.join(site) for group in groups for site in group} | set(schema.get('always_on_sites', []))
        previous = controlled(self.schema, self._schema_count)
        # An enabled barcode owns these selections. Remove its old physical sites
        # before a different layout can be assigned, including former fiducials.
        cleared = self.enabled.get() and previous != controlled(rgb.barcode_schema, int(rgb.barcode_bit_count.get()))
        if cleared:
            self._clear_barcode_sites(previous)
        self._syncing_schema = True
        try:
            self.schema = deepcopy(rgb.barcode_schema)
            self.schema_name.set(self.schema['name'])
            self.count.set(rgb.barcode_bit_count.get())
            self._schema_count = int(self.count.get())
        finally:
            self._syncing_schema = False
        if cleared:
            self.app._selections_changed()
        else:
            self.app._invalidate_preview()
            self.refresh()

    def _auto_changed(self, *_args):
        if self.auto_assign.get():
            self.enabled.set(True)
        self.changed()

    def sync_storage(self):
        entries=[]
        for item in self.app._storage_items():
            if item.get('barcode_record'):
                entries.append(item['barcode_record'])
            elif item.get('image_design'):
                entries.append(from_rgb(item,item.get('barcode_experiment','Default')))
        self.registry.reserve(entries,check=False)

    def fractions(self):
        fractions={}
        for view in self.app.set_views:
            for name in view.selected():
                site=location(name) or getattr(view, 'r1_locations', {}).get(name)
                if site:
                    value=view.site_fractions.get(name,1.0)
                    if site in fractions and fractions[site] != value:
                        raise ValueError('Conflicting PAINT selections at '+site)
                    fractions[site]=value
        return fractions

    def manual_record(self, run_id='preview', run_name='Manual run', plate='', wells=()):
        validate_supported_bit_count(int(self.count.get()))
        return record(self.schema,int(self.count.get()),self.fractions(),self.experiment.get(),run_id,run_name,plate,wells)

    def check_manual(self):
        if not self.enabled.get():
            return None
        entry=self.manual_record()
        self.registry.check(entry)
        check_storage_unique(entry, storage_records(self.app._storage_items()))
        return entry

    def refresh(self):
        self._update_site_outlines()
        if not self.enabled.get():
            self.status.set('No barcode — replacements are unrestricted')
            return
        try:
            entry=self.check_manual()
            self.status.set('Available · '+entry['bits'])
        except ValueError as exc:
            self.status.set(str(exc))

    def _update_site_outlines(self):
        roles = {}
        if self.enabled.get():
            groups = barcode_site_groups(self._schema_count, self.schema, validate_overlaps=False)
            roles.update({'-'.join(site): 'bit' for group in groups for site in group})
            roles.update({site: 'fiducial' for site in self.schema.get('always_on_sites', [])})
        for view in self.app.set_views:
            marked = {}
            for name in view.variables:
                position = location(name) or getattr(view, 'r1_locations', {}).get(name)
                if position in roles:
                    marked[name] = roles[position]
            if marked != view.barcode_site_roles:
                changed = marked.keys() | view.barcode_site_roles.keys()
                view.barcode_site_roles = marked
                for name in changed:
                    view._paint_square(name)

    def use_rgb(self):
        view=self.app.rgb_image_view
        self.apply_schema(view.barcode_schema, SELECTABLE_SCHEMES[view._scheme_id()].bit_count)

    def apply_schema(self,payload,count=None):
        if 'logical_model' in payload or 'physical_rows' in payload:
            from barcode_template_schema import from_template
            payload,count=from_template(payload,self.schema)
        if count is None:
            present = [n for n in SUPPORTED_BARCODE_BITS if BARCODE_SCHEMA_KEYS[n] in payload]
            count = present[0] if len(present) == 1 else int(self.count.get())
        validate_supported_bit_count(count)
        validate_shared_schema(payload)
        value=validate_barcode_schema(payload,count)
        rgb = self.app.rgb_image_view
        rgb.barcode_bit_count.set(str(count))
        rgb._bit_count_changed()
        rgb._apply_barcode_schema(value)
        self.enabled.set(True)
        self.changed()

    def load_schema(self):
        path=filedialog.askopenfilename(parent=self,title='Load barcode + fiducial schema',filetypes=[('JSON','*.json')])
        if path:
            try:self.apply_schema(json.loads(Path(path).read_text()))
            except (ValueError,KeyError,OSError,TypeError) as exc:messagebox.showerror('Cannot load schema',str(exc),parent=self)

    def import_log(self):
        path=filedialog.askopenfilename(parent=self,title='Import RGB manifest or barcode registry',filetypes=[('JSON','*.json')])
        if path:
            try:
                count=self.registry.import_payload(json.loads(Path(path).read_text()),self.experiment.get().strip())
                self.refresh()
                messagebox.showinfo('Codes imported','{} reservations imported into {}.'.format(count,self.experiment.get()),parent=self)
            except (ValueError,KeyError,OSError,TypeError) as exc:messagebox.showerror('Cannot import codes',str(exc),parent=self)

    def select_unused(self):
        try:
            self.assign_unique(randomize=True)
        except (ValueError,StopIteration) as exc:messagebox.showerror('Cannot choose code',str(exc),parent=self)

    def assignment_source(self):
        validate_supported_bit_count(int(self.count.get()))
        groups = layout(self.schema, int(self.count.get()))
        controlled = {site for group in groups for site in group} | set(self.schema.get('always_on_sites', []))
        view = next(v for v in self.app.set_views if v.title == self.source.get())
        names = {location(name): name for name in view.variables if location(name)}
        if any(site not in names or not view.selectable.get(names[site]) for site in controlled):
            raise ValueError('The selected source sheet lacks one or more barcode/fiducial sites.')
        return view, names, controlled

    def assign_unique(self, *, randomize=False):
        # The flag requests a fresh preview; every new assignment is random.
        view, names, controlled = self.assignment_source()
        current = None
        try:
            current = self.manual_record()
        except ValueError:
            pass  # Partial selections still need a valid barcode assigned.
        preview = getattr(self, '_random_preview', None)
        if not randomize and current and preview and all(current[key] == preview[key] for key in ('bits', 'schema')):
            try:
                if self.check_manual() is not None:
                    return current
            except ValueError:
                pass  # A saved or newly reserved preview needs a fresh code.
        initial = {site: float(site in self.schema.get('always_on_sites', [])) for site in controlled}
        template = record(self.schema, int(self.count.get()), initial, self.experiment.get(), 'unused-candidate')
        candidate = self.registry.unused_record(template, storage_records(self.app._storage_items()),
            randomize=True, exclude_bits=(current['bits'],) if randomize and current and self.enabled.get() else ())
        self._clear_barcode_sites(controlled)
        for site in controlled:
            name, value = names[site], candidate['fractions'][site]
            view.variables[name].set(bool(value))
            if value:
                view.site_fractions[name] = 1.0
            view._paint_square(name)
        view._update_selection_summary()
        self.enabled.set(True)
        self._random_preview = candidate
        self.app._selections_changed()
        return candidate

    def _clear_barcode_sites(self, controlled):
        for other in self.app.set_views:
            for name, var in other.variables.items():
                if (location(name) or getattr(other, 'r1_locations', {}).get(name)) in controlled:
                    var.set(False); other.site_fractions.pop(name, None); other.site_concentrations_nm.pop(name, None)
                    other._paint_square(name)
            other._update_selection_summary()

    def manual_assignment_context(self, replacement_plan):
        """Snapshot ON and OFF source details so future copies can acquire new bits."""
        from picklist_core import ReplacementSelection, generate_picklist
        view, names, controlled = self.assignment_source()
        selected = [names[position] for position in sorted(controlled)]
        panels = [panel for panel in self.app._replacement_selection_panels(set(selected)) if panel['group'] == view.title]
        panel_names = {name: panel['label'] for panel in panels for name in panel['selected_names']}
        selection = ReplacementSelection(Path(view.path_var.get()), selected, view.plate_name,
            concentration_nm=view.concentration_nm, desired_concentration_nm=float(view.desired_concentration_nm.get()),
            site_concentrations_nm={name: view.site_target(name) for name in selected},
            replacement_tab=view.title, panel_names=panel_names)
        captured = {}
        generate_picklist(Path(self.app.base_path.get()), [selection], ['A01'],
            source_plate_type=self.app.source_plate_type.get(), transfer_volume_nl=replacement_plan['base_transfer_volume_nl'],
            max_destination_volume_ul=1e12, hinge_type=self.app._selected_hinge_type(),
            base_concentration_nm=replacement_plan['mixing']['staple'][0],
            base_desired_concentration_nm=replacement_plan['mixing']['desired'][1],
            minimum_transfer_nl=replacement_plan['minimum_transfer_nl'],
            transfer_increment_nl=replacement_plan['transfer_increment_nl'], replacement_plan=captured)
        for site in captured['sites']:
            site['position'] = location(site['name'])
            site['editable'] = False
            # Unselected manual barcode sites use an ordinary body staple.
            site['original_full_volume_nl'] = replacement_plan['base_transfer_volume_nl']
        return dict(schema=deepcopy(self.schema), bit_count=int(self.count.get()), experiment=self.experiment.get(),
                    sites=captured['sites'], panels=panels)

    def assign_storage_codes(self, runs, plate_size):
        from storage_copy import assign_fresh_barcodes
        stored = storage_records([*self.app._storage_items(), *self.app.storage_clipboard])
        return assign_fresh_barcodes(runs, self.registry, stored, plate_size)

    def check_storage_codes(self, entries):
        stored = storage_records(self.app._storage_items())
        for index, entry in enumerate(entries):
            check_storage_unique(entry, [*stored, *entries[:index]])
            self.registry.check(entry, entries[:index])

    def attach_rgb(self,runs,experiment=None):
        experiment=experiment or self.experiment.get()
        entries=[from_rgb(run,experiment) for run in runs]
        for index,entry in enumerate(entries):self.registry.check(entry,entries[:index])
        for run,entry in zip(runs,entries):
            run['barcode_record']=entry;run['barcode_experiment']=experiment
        return entries

    def reserve_runs(self,runs):
        entries=[run['barcode_record'] for run in runs]
        self.registry.reserve(entries)
        self.refresh()

    def check_preview(self):
        entry=getattr(self.app,'last_barcode_record',None)
        if entry:
            self.registry.check(entry)
            check_storage_unique(entry, storage_records(self.app._storage_items()))

    def reserve_manual(self,run_name=None):
        entry=getattr(self.app,'last_barcode_record',None)
        if entry:
            if run_name:entry['run_name']=run_name
            self.registry.reserve([entry]);self.refresh()

    def show_registry(self):
        experiment = self.experiment.get().strip()
        window=tk.Toplevel(self);window.title('Barcode reservations — '+experiment)
        summary = tk.StringVar()
        ttk.Label(window, textvariable=summary, padding=8).pack(fill='x')
        unstored_only = tk.BooleanVar(value=False)
        ttk.Checkbutton(window, text='Show only active reservations absent from Storage', variable=unstored_only,
                        command=lambda: redraw()).pack(anchor='w', padx=8)
        columns=('Run','Code','Plate','Wells','Origin','State')
        tree=ttk.Treeview(window,columns=columns,show='headings',selectmode='browse')
        for col in columns:tree.heading(col,text=col);tree.column(col,width=130)
        tree.pack(fill='both',expand=True)
        entries=[]
        def redraw():
            stored = storage_records(self.app._storage_items())
            old = self.registry.unstored_entries(stored, experiment)
            pool = [r for r in self.registry.entries if r['experiment'] == experiment]
            entries[:] = old if unstored_only.get() else pool
            summary.set('{} active reservations in {} · {} absent from Storage. Removed rows keep their reservations until released.'.format(
                sum(not r.get('released') for r in pool), experiment, len(old)))
            tree.delete(*tree.get_children())
            for i,r in enumerate(entries):tree.insert('', 'end',iid=str(i),values=(r['run_name'],r['bits'],r['destination_plate_name'],','.join(r['destination_wells']),r['origin'],'Released' if r.get('released') else 'Reserved'))
        def release():
            if not tree.selection():return
            entry=entries[int(tree.selection()[0])]
            if entry.get('released'):return
            if messagebox.askyesno('Release barcode reservation?', 'Release {} ({})? Automatic assignment will still avoid this code while it is present in Storage.'.format(entry['bits'],entry['run_name']),parent=window):
                self.registry.release(entry);redraw();self.refresh()
        def export():
            path=filedialog.asksaveasfilename(parent=window,defaultextension='.json',initialfile='barcode_registry.json')
            if path:
                try:Path(path).write_text(json.dumps(self.registry.state,indent=2)+'\n')
                except OSError as exc:messagebox.showerror('Cannot export registry',str(exc),parent=window)
        def release_unstored():
            stored = storage_records(self.app._storage_items())
            count = len(self.registry.unstored_entries(stored, experiment))
            if not count:
                messagebox.showinfo('No older reservations', 'No active reservations absent from Storage were found in this pool.', parent=window)
                return
            if not messagebox.askyesno('Release older barcode reservations?',
                    'Release {} reservations in {!r} that are absent from Storage?\n\n'
                    'Their barcodes may be reused. Only do this if those older samples no longer need protection in this pool. '
                    'Codes still present in Storage remain protected.'.format(count, experiment), parent=window):
                return
            try:
                self.registry.release_unstored(storage_records(self.app._storage_items()), experiment)
            except OSError as exc:
                messagebox.showerror('Could not release reservations', str(exc), parent=window)
                return
            redraw();self.refresh()
        actions=ttk.Frame(window);actions.pack(fill='x')
        ttk.Button(actions,text='Release selected reservation…',command=release).pack(side='left')
        ttk.Button(actions,text='Release reservations absent from Storage…',command=release_unstored).pack(side='left')
        ttk.Button(actions,text='Export registry…',command=export).pack(side='left')
        ttk.Label(window,text='Reservations survive removal from storage. Released records remain in this audit log.').pack()
        redraw()
