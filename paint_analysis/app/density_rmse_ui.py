"""Background evaluation and ranked inspection of aligned-density errors."""
import csv
import queue
import threading
import tkinter as tk
from workspace_tab import WorkspaceTab
from tkinter import filedialog, ttk

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from workspace_toolbar import WorkspaceToolbar as NavigationToolbar2Tk

from classification_design import design_fwhm_nm, simulated_design_density
from density_rmse import compare_aligned_densities
from origami_composite import image_region_defaults
from reconstruction_inspector import measured_density, template_layout


def evaluate_density_design(name, entry, grid, overlay, manifest, mapping, fwhm, region, cancelled=lambda: False):
    if not np.any(entry['picks'].accepted_mask):
        raise ValueError('No accepted origami.')
    density = measured_density(entry, grid, overlay, cancelled)
    if density is None:
        raise ValueError('Aligned density unavailable; open the full analysis or a session with density previews.')
    layout = template_layout(manifest, name, grid, entry.get('params', {}), mapping,
                             bool(density.get('symmetrized')))
    simulation = simulated_design_density(layout, extent=density['extent'], shape=density['image'].shape,
                                           fwhm_nm=fwhm)
    comparison = compare_aligned_densities(density['image'], simulation, density['extent'], region)
    comparison['symmetrized_180'] = bool(density.get('symmetrized'))
    return comparison


def open_density_rmse(parent, owner, grid_function, manifest=None, mappings=None, image_region=None, fwhm=None):
    results = dict(owner.origami_multi_template_results)
    configuration = getattr(owner, 'origami_composite_configuration', None) or {}
    manifest = manifest or getattr(owner, 'origami_image_manifest', None) or configuration.get('rgb_batch_manifest')
    mappings = mappings if mappings is not None else configuration.get('mappings', {})
    grids = {name: grid_function(entry.get('params', {})) for name, entry in results.items()}
    if image_region is None:
        image_region = configuration.get('settings')
    if image_region is None and manifest and results:
        first = next(iter(results))
        try:
            image_region = image_region_defaults(manifest['geometry'], grids[first], results[first].get('params', {}))
        except (ValueError, KeyError, TypeError):
            pass
    return DensityRMSEWindow(parent, results, grids,
        dict(getattr(owner, 'origami_multi_template_overlay_results', {})), manifest, mappings, image_region, fwhm)


class DensityRMSEWindow(WorkspaceTab):
    def __init__(self, parent, results, grids, overlays, manifest, mappings, image_region, fwhm=None):
        super().__init__(parent)
        self.title('Aligned density · RMSE ranking')
        self.geometry('1250x850')
        self.results, self.grids, self.overlays = results, grids, overlays
        self.manifest, self.mappings = manifest, mappings
        self.image_region = ({key: float(image_region[key]) for key in
                              ('left_nm', 'top_nm', 'width_nm', 'height_nm')} if image_region is not None else None)
        self.jobs, self.events = queue.Queue(), queue.Queue()
        self.generation, self.detail_id = 0, 0
        self.closed = False
        self.records = {}
        self.run_settings = None
        controls = ttk.Frame(self, padding=8)
        controls.pack(fill='x')
        self.scope = tk.StringVar(self, value='Image region')
        ttk.Label(controls, text='Score area').pack(side='left')
        ttk.Combobox(controls, textvariable=self.scope, values=('Image region', 'Full aligned template'),
                     state='readonly', width=23).pack(side='left', padx=6)
        self.fwhm = tk.StringVar(self, value=str(fwhm if fwhm is not None else 'manifest'))
        ttk.Label(controls, text='Simulation FWHM (nm)').pack(side='left', padx=(10, 4))
        ttk.Entry(controls, textvariable=self.fwhm, width=10).pack(side='left')
        ttk.Button(controls, text='Evaluate all designs', command=self.start).pack(side='left', padx=10)
        ttk.Button(controls, text='Cancel', command=self.cancel).pack(side='left')
        ttk.Button(controls, text='Export CSV…', command=self.export).pack(side='right')
        ttk.Label(self, text='Both signals are normalized to equal total signal within the scored area. '
            'NRMSE = RMSE / RMS(simulation), shown as %. Higher means more pattern mismatch; '
            'overall brightness is removed. No alignment or width fitting is performed.',
            wraplength=1180, padding=(8, 2)).pack(fill='x')
        self.status = tk.StringVar(self)
        ttk.Label(self, textvariable=self.status, wraplength=1180, padding=8).pack(fill='x')
        table_frame = ttk.Frame(self)
        table_frame.pack(fill='x', padx=8)
        self.table = ttk.Treeview(table_frame, columns=('design', 'accepted', 'nrmse', 'rmse', 'status'),
                                  show='headings', height=9, selectmode='browse')
        for key, label, width in [('design', 'Design', 310), ('accepted', 'Accepted', 85),
                                  ('nrmse', 'NRMSE (%) ↓', 110), ('rmse', 'RMSE (1/nm²)', 120), ('status', 'Status', 480)]:
            self.table.heading(key, text=label)
            self.table.column(key, width=width, stretch=key in ('design', 'status'))
        self.table.pack(side='left', fill='x', expand=True)
        scroll = ttk.Scrollbar(table_frame, orient='vertical', command=self.table.yview)
        scroll.pack(side='right', fill='y')
        self.table.configure(yscrollcommand=scroll.set)
        self.table.bind('<<TreeviewSelect>>', self.select)
        self.figure = Figure(figsize=(12, 5), layout='constrained')
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        NavigationToolbar2Tk(self.canvas, self).pack(side='bottom', fill='x')
        self.canvas.get_tk_widget().pack(fill='both', expand=True)
        self.protocol('WM_DELETE_WINDOW', self.close)
        self.bind('<Destroy>', self.on_destroy, add='+')
        threading.Thread(target=self.work, daemon=True).start()
        self.poll_id = self.after(75, self.poll)
        self.start()

    def start(self):
        if not self.results:
            self.status.set('No classified designs are loaded.')
            return
        if not self.manifest:
            self.status.set('Load a compatible image manifest before evaluating density error.')
            return
        if self.scope.get() == 'Image region' and self.image_region is None:
            self.status.set('Define the image region in Reconstruction, then reopen this ranking.')
            return
        try:
            width = design_fwhm_nm(self.manifest, self.fwhm.get())
        except ValueError as exc:
            self.status.set(str(exc))
            return
        self.generation += 1
        self.records = {}
        self.table.delete(*self.table.get_children())
        self.figure.clear(); self.canvas.draw_idle()
        self.run_settings = (self.scope.get(), width, self.image_region if self.scope.get() == 'Image region' else None)
        self.status.set(f'Evaluating 0/{len(self.results)} designs · {self.run_settings[0]}…')
        self.jobs.put(('rank', self.generation, self.run_settings))

    def cancel(self):
        self.generation += 1
        self.status.set(f'Evaluation cancelled; {len(self.records)} completed designs retained.')

    def work(self):
        while True:
            job = self.jobs.get()
            if job is None:
                return
            kind, generation, settings = job[:3]
            if self.closed or generation != self.generation:
                continue
            scope, width, region = settings
            names = self.results if kind == 'rank' else [job[3]]
            for name in names:
                if self.closed or generation != self.generation:
                    break
                if kind == 'detail' and job[4] != self.detail_id:
                    break
                record = dict(design=name, accepted=int(np.count_nonzero(self.results[name]['picks'].accepted_mask)),
                              scope=scope, fwhm_nm=width, nrmse_percent=None, rmse=None,
                              normalization='unit integral within score area; NRMSE relative to simulation RMS')
                if region is not None:
                    record.update(region)
                comparison = None
                try:
                    comparison = evaluate_density_design(name, self.results[name], self.grids[name],
                        self.overlays.get(name), self.manifest, self.mappings.get(name, {}), width, region,
                        lambda: self.closed or generation != self.generation)
                    record.update({key: comparison[key] for key in
                                   ('nrmse_percent', 'rmse', 'scored_bins', 'pixel_x_nm', 'pixel_y_nm', 'symmetrized_180')})
                    record.update(dict(zip(('aligned_left_nm', 'aligned_right_nm', 'aligned_bottom_nm', 'aligned_top_nm'),
                                           comparison['extent'])))
                    record['status'] = 'OK'
                except Exception as exc:
                    record['status'] = str(exc)
                if not self.closed and generation == self.generation:
                    self.events.put((kind, generation, record,
                        (job[4], comparison) if kind == 'detail' else None))
            if kind == 'rank' and not self.closed and generation == self.generation:
                self.events.put(('done', generation, None, None))

    def ordered_records(self):
        return sorted(self.records.values(), key=lambda r:
            (r['nrmse_percent'] is None, -(r['nrmse_percent'] or 0), r['design']))

    def poll(self):
        changed = False
        try:
            while True:
                kind, generation, record, detail = self.events.get_nowait()
                if generation != self.generation:
                    continue
                if kind == 'rank':
                    self.records[record['design']] = record
                    changed = True
                    self.status.set(f'Evaluated {len(self.records)}/{len(self.results)} designs · {self.run_settings[0]}…')
                elif kind == 'done':
                    scored = sum(r['nrmse_percent'] is not None for r in self.records.values())
                    self.status.set(f'{scored}/{len(self.records)} designs scored · {self.run_settings[0]} · highest NRMSE first. '
                                    'Select a design to inspect its residual. Counts affect sampling noise.')
                elif detail[0] == self.detail_id:
                    self.draw(record, detail[1])
        except queue.Empty:
            pass
        if changed:
            selected = self.table.selection()
            self.table.delete(*self.table.get_children())
            for record in self.ordered_records():
                self.table.insert('', 'end', iid=record['design'], values=(record['design'], record['accepted'],
                    f"{record['nrmse_percent']:.3f}" if record['nrmse_percent'] is not None else '—',
                    f"{record['rmse']:.6g}" if record['rmse'] is not None else '—', record['status']))
            if selected and self.table.exists(selected[0]):
                self.table.selection_set(selected[0])
        self.poll_id = self.after(75, self.poll)

    def select(self, _event=None):
        selected = self.table.selection()
        if selected and self.run_settings is not None:
            self.detail_id += 1
            self.jobs.put(('detail', self.generation, self.run_settings, selected[0], self.detail_id))

    def draw(self, record, comparison):
        self.figure.clear()
        if comparison is None:
            self.status.set(record['design'] + ': ' + record['status'])
            self.canvas.draw_idle()
            return
        axes = self.figure.subplots(1, 3, sharex=True, sharey=True)
        peak = max(np.nanmax(comparison['measured']), np.nanmax(comparison['simulated']))
        residual_peak = max(float(np.nanmax(np.abs(comparison['residual']))), 1e-15)
        for axis, key, title in zip(axes, ('measured', 'simulated', 'residual'),
                                    ('Normalized measured', 'Normalized simulation', 'Residual: measured − simulation')):
            residual = key == 'residual'
            image = axis.imshow(comparison[key], extent=comparison['extent'], origin='lower', interpolation='none',
                cmap='coolwarm' if residual else 'magma', vmin=-residual_peak if residual else 0,
                vmax=residual_peak if residual else peak)
            axis.set(title=title, xlabel='aligned x (nm)', ylabel='aligned y (nm)')
            self.figure.colorbar(image, ax=axis, shrink=.65).set_label('Normalized signal / nm²')
            if record['scope'] == 'Image region':
                axis.set_xlim(record['left_nm'], record['left_nm']+record['width_nm'])
                axis.set_ylim(record['top_nm']-record['height_nm'], record['top_nm'])
        self.figure.suptitle(f"{record['design']} · NRMSE {record['nrmse_percent']:.3f}% · {record['accepted']:,} accepted · {record['scope']}")
        self.canvas.draw_idle()

    def export(self):
        if not self.records:
            self.status.set('Evaluate designs before exporting.')
            return
        path = filedialog.asksaveasfilename(parent=self, title='Export density error ranking',
                                           defaultextension='.csv', filetypes=[('CSV', '*.csv')])
        if not path:
            return
        rows = self.ordered_records()
        fields = list(dict.fromkeys(key for row in rows for key in row))
        try:
            with open(path, 'w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader(); writer.writerows(rows)
            self.status.set(f'Exported {len(rows)} design scores and scoring settings to {path}')
        except OSError as exc:
            self.status.set(f'Cannot export ranking: {exc}')

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.generation += 1
        self.jobs.put(None)
        self.after_cancel(self.poll_id)
        self.destroy()

    def on_destroy(self, event):
        if event.widget is self and not self.closed:
            self.closed = True
            self.generation += 1
            self.jobs.put(None)
            self.after_cancel(self.poll_id)
