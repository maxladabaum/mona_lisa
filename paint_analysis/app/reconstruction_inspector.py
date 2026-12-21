"""Inspect reconstruction footprints and saved aligned crops without source scans."""
import queue
import threading
import textwrap
import tkinter as tk
from workspace_tab import WorkspaceTab
from tkinter import ttk

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib import patheffects
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from workspace_toolbar import WorkspaceToolbar as NavigationToolbar2Tk

from classification_design import DesignManifest, design_fwhm_nm, simulated_design_density
from origami_composite import CompositeSettings, orient_section
from density_rmse import compare_aligned_densities, compare_aligned_rgb, density_region_mask
from bootstrap_sampling import bootstrap_weights
from origami_signal_counts import aligned_signal_counts, weighted_summary


def canonical_pixel(result, row, column, shape, gaussian=False):
    """Undo display rotation/mirrors and return the clicked raster bin center."""
    height, width = shape[:2]
    if not (0 <= row < height and 0 <= column < width):
        return None
    settings = result['report']['settings']
    if settings.get('mirror_x'):
        column = width - 1 - column
    if settings.get('mirror_y'):
        row = height - 1 - row
    rotation = int(settings.get('rotation_deg', 0))
    if rotation == 90:
        row, column = width - 1 - column, row
    elif rotation == 180:
        row, column = height - 1 - row, width - 1 - column
    elif rotation == 270:
        row, column = column, height - 1 - row
    report = result['report']
    metadata = report.get('gaussian_rendering', {}) if gaussian else {}
    origin = metadata.get('canonical_origin_nm', report['pre_rotation_origin_nm'])
    pixel = metadata.get('canonical_pixel_nm', [report['output_pixel_nm']] * 2)
    return np.asarray(origin) + (np.array([column, row]) + .5) * pixel


def contributing_templates(result, point, channel=None, gaussian=False, *, geometry=None, include_support=False):
    """Select nominal design tiles; optionally include extraction and blur support.

    A wider extraction region can overlap several design rows. It must not
    redefine which tile a click selects when the saved design geometry is known.
    """
    point = np.asarray(point)
    settings = CompositeSettings(**result['report']['settings'])
    configuration = result['report'].get('mapping_configuration', {})
    geometry = (geometry or (configuration.get('rgb_batch_manifest') or {}).get('geometry')
                or configuration.get('geometry'))
    width, height = settings.width_nm, settings.height_nm
    if geometry and not include_support:
        width = len(geometry.get('image_columns_left_to_right', range(6))) * float(geometry['site_pitch_x_nm'])
        height = 8 * float(geometry['site_pitch_y_nm'])
    hits = []
    if 'populations' in result:
        sigma = result['report'].get('gaussian_rendering', {}).get('sigma_nm', 0)
        for population in result['populations'].values():
            color = ('Red', 'Green', 'Blue')[population['channel']]
            if channel is not None and color != channel:
                continue
            cells = np.asarray(population['cells'])
            inside = np.any(np.all((point >= cells[:, 0]) & (point < cells[:, 1]), axis=1))
            inside_section = bool(inside)
            if gaussian and include_support:
                centers = np.asarray(population['gaussian_centers'])
                inside = np.any(np.linalg.norm(centers - point, axis=1) <= 4 * sigma)
            if inside:
                count = len(population['states'])
                mapping = population.get('mapping', {})
                offset = [mapping.get('x_shift_nm', cells[:, 0, 0].min()),
                          mapping.get('y_shift_nm', cells[:, 0, 1].min())]
                hits.append(dict(template=population['template'] or population['design_name'], color=color,
                                 section_offset_nm=offset, inside_section=inside_section,
                                 accepted_origami=count, kind='Measured' if count else 'Missing observations'))
        return hits

    replacements = []
    for replacement in result['report'].get('synthetic_replacements', []):
        lo = np.array([replacement['x_shift_nm'], replacement['y_shift_nm']])
        hi = lo + [replacement['width_nm'], replacement['height_nm']]
        if np.all((point >= lo) & (point < hi)):
            replacements.append(replacement)
    replaced_colors = {r['color'] for r in replacements}
    for species in result['report']['species']:
        color = species['color']
        if (species.get('missing') or not species['accepted_origami'] or float(species.get('brightness', 1)) == 0
                or color in replaced_colors or (channel is not None and color != channel)):
            continue
        _, size = orient_section(np.empty((0, 2)), width, height, species)
        lo = np.array([float(species['x_shift_nm']), float(species['y_shift_nm'])])
        hi = lo + size
        margin = settings.blend_margin
        if int(float(species.get('rotation_deg', 0))) in (90, 270):
            margin = margin[::-1]
        support = margin + 4 * (settings.sigma_nm + settings.global_sigma_nm) if include_support else 0
        if np.all((point >= lo - support) & (point < hi + support)):
            kind = 'Measured' if np.all((point >= lo) & (point < hi)) else 'Overlap / smoothing support'
            hits.append(dict(template=species['template'], color=color,
                             section_offset_nm=lo.tolist(), inside_section=kind == 'Measured',
                             accepted_origami=species['accepted_origami'], kind=kind))
    for replacement in replacements:
        if channel is None or replacement['color'] == channel:
            hits.append(dict(template=replacement['template'], color=replacement['color'], accepted_origami=0,
                             section_offset_nm=[replacement['x_shift_nm'], replacement['y_shift_nm']], inside_section=True,
                             kind=f"Synthetic fill ({replacement['fill_percent']:g}%)"))
    return hits


def inspection_section_offsets(hits):
    """Identify the nominal clicked section before considering nearby blur tails."""
    containing = [hit for hit in hits if hit.get('inside_section')]
    return sorted({tuple(round(float(value), 8) for value in hit['section_offset_nm'])
                   for hit in (containing or hits) if 'section_offset_nm' in hit})


def measured_density(entry, grid, overlay=None, cancelled=lambda: False, sample_weights=None):
    """Use the classification overlay or accumulate accepted saved crops only."""
    if overlay is not None and sample_weights is None:
        cached = overlay.get('aligned_density_render')
        if cached is not None:
            return dict(cached, symmetrized=overlay['result'].symmetrized_180)
        from origami_analysis import render_aligned_origami_density
        result = overlay['result']
        if len(result.aligned_points):
            density = render_aligned_origami_density(result.aligned_points, **overlay['render_settings'],
                                                    symmetrize_180=result.symmetrized_180)
            return dict(density, symmetrized=result.symmetrized_180)
    if entry.get('inspection_density') is not None and sample_weights is None:
        return entry['inspection_density']
    picks = entry['picks']
    crops = getattr(picks, 'aligned_regions', None)
    if crops is None or len(crops) != len(picks.accepted_mask):
        if sample_weights is not None:
            raise ValueError('Bootstrap aligned inspection needs individual saved crops; this session only retains '
                             'an average preview. Open the full analysis for this view. Reconstruction sampling still applies.')
        return None
    indices = np.flatnonzero(picks.accepted_mask)
    if not len(indices):
        return None
    lo, hi = np.min(grid, axis=0) - 15, np.max(grid, axis=0) + 15
    pixel = max(1., float(np.sqrt(np.prod(hi - lo) / 1_000_000)))
    nx, ny = np.ceil((hi - lo) / pixel).astype(int)
    blur, symmetrized = 1., False
    if sample_weights is not None:
        reference = (overlay or {}).get('aligned_density_render') or entry.get('inspection_density')
        if reference is not None:
            left, right, bottom, top = reference['extent']
            lo, hi = np.array([left, bottom]), np.array([right, top])
            ny, nx = reference['image'].shape
            blur = float(reference.get('blur_nm', 1.))
            symmetrized = bool(reference.get('symmetrized', False))
            if overlay is not None and 'result' in overlay:
                symmetrized = overlay['result'].symmetrized_180
    weights = np.ones(len(indices)) if sample_weights is None else np.asarray(sample_weights)
    if weights.shape != (len(indices),) or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError('Invalid origami bootstrap weights.')
    density = np.zeros((ny, nx))
    # One saved crop at a time: do not concatenate all origami or touch source coordinates.
    for index, weight in zip(indices, weights):
        if cancelled():
            return None
        if weight == 0:
            continue
        points = np.asarray(crops[int(index)])
        for oriented in ((points, -points) if symmetrized else (points,)):
            counts, _, _ = np.histogram2d(oriented[:, 1], oriented[:, 0], bins=(ny, nx),
                                         range=((lo[1], hi[1]), (lo[0], hi[0])))
            density += weight * counts
    density /= weights.sum() * (2 if symmetrized else 1)
    density = gaussian_filter(density, (blur * ny / (hi[1] - lo[1]), blur * nx / (hi[0] - lo[0])), mode='constant')
    return dict(image=density, extent=(lo[0], hi[0], lo[1], hi[1]), symmetrized=symmetrized)


def template_layout(manifest, name, grid, params, mapping, symmetrized=False):
    """Resolve manually mapped names with the same geometry checks as classification."""
    index = DesignManifest(manifest)
    return index.mapped_layout(name, grid, params, mapping, symmetrized=symmetrized)


def stack_aligned_templates(hits, densities, layouts, grids, mappings, fwhm_nm, cancelled=lambda: False, normalization=None):
    """Sum full aligned templates in RGB, using one scale across channels per panel.

    Align by physical coordinates, not array indices. Measured histogram bins
    are converted to signal per nm² before resampling so differing bin sizes do
    not change the relative color balance. Decoded image-placement shifts and
    section rotations do not apply to this aligned-template comparison.
    """
    names = list(dict.fromkeys(hit['template'] for hit in hits))
    colors = {hit['template']: hit['color'] for hit in hits}
    bounds, pixels = [], [1., fwhm_nm / 4]
    for name in names:
        density = densities.get(name)
        if density is not None:
            left, right, bottom, top = density['extent']
            ny, nx = density['image'].shape
            pixels.extend(((right-left)/nx, (top-bottom)/ny))
            bounds.append((left, right, bottom, top))
        grid = grids.get(name)
        if grid is not None and len(grid):
            bounds.append((grid[:, 0].min()-15, grid[:, 0].max()+15,
                           grid[:, 1].min()-15, grid[:, 1].max()+15))
    if not bounds:
        raise ValueError('No aligned template geometry is available for this RGB stack.')
    bounds = np.asarray(bounds)
    extent = (bounds[:, 0].min(), bounds[:, 1].max(), bounds[:, 2].min(), bounds[:, 3].max())
    width, height = extent[1]-extent[0], extent[3]-extent[2]
    pixel_budget = min(900_000, 8_000_000 / (2*len(names)+12))
    pixel = max(min(pixels), np.sqrt(width * height / pixel_budget), width/1500, height/1500)
    nx, ny = int(np.ceil(width/pixel)), int(np.ceil(height/pixel))
    xs = extent[0] + (np.arange(nx)+.5)*width/nx
    ys = extent[2] + (np.arange(ny)+.5)*height/ny
    measured, simulated = np.zeros((ny, nx, 3)), np.zeros((ny, nx, 3))
    components = {}
    for name in names:
        if cancelled():
            return None
        channel = ('Red', 'Green', 'Blue').index(colors[name])
        brightness = float(mappings.get(name, {}).get('brightness', 1))
        component = dict(color=colors[name], measured=None, simulated=None)
        density = densities.get(name)
        if density is not None:
            source = np.asarray(density['image'], dtype=float)
            left, right, bottom, top = density['extent']
            dx, dy = (right-left)/source.shape[1], (top-bottom)/source.shape[0]
            coordinates = np.broadcast_arrays(((ys-bottom)/dy-.5)[:, None], ((xs-left)/dx-.5)[None, :])
            sampled = map_coordinates(source, coordinates, order=1, mode='constant', cval=0, prefilter=False)
            sampled *= brightness * (normalization or {}).get(name, {}).get('measured', 1.) / (dx*dy)
            component['measured'] = sampled
            measured[:, :, channel] += sampled
        if layouts.get(name) is not None:
            component['simulated'] = brightness * (normalization or {}).get(name, {}).get('simulated', 1.) * simulated_design_density(
                layouts[name], extent=extent, shape=(ny, nx), fwhm_nm=fwhm_nm)
            simulated[:, :, channel] += component['simulated']
        components[name] = component
    def rgb(signal):
        peak = float(np.max(signal))
        return np.clip(signal / peak, 0, 1) if peak > 0 else signal.copy()
    return dict(measured=measured, simulated=simulated, measured_rgb=rgb(measured),
                simulated_rgb=rgb(simulated), extent=extent, names=names, components=components,
                missing_measured=[name for name in names if densities.get(name) is None],
                missing_simulated=[name for name in names if layouts.get(name) is None])


def score_aligned_rgb_stack(stack, densities, region):
    """Score complete aligned stacks; padding must not conceal absent ROI data."""
    if region is None:
        raise ValueError('Load an image region to evaluate RGB error.')
    missing = list(dict.fromkeys(stack['missing_measured'] + stack['missing_simulated']))
    if missing:
        raise ValueError('Missing measured density or simulation: ' + ', '.join(missing))
    for name in stack['names']:
        density = densities[name]
        density_region_mask(density['image'].shape, density['extent'], region)
    return compare_aligned_rgb(stack['measured'], stack['simulated'], stack['extent'], region)


class ReconstructionInspector(WorkspaceTab):
    def __init__(self, parent, hits, point, results, overlays, grids, manifest, fwhm=None, mappings=None,
                 image_region=None, fiducial_references=None):
        super().__init__(parent)
        self.section_offsets = inspection_section_offsets(hits)
        if self.section_offsets:
            x, y = self.section_offsets[0]
            suffix = f' +{len(self.section_offsets)-1}' if len(self.section_offsets) > 1 else ''
            self.title(f'Designs · {x:g}, {y:g} nm{suffix}')
        else:
            self.title('Designs · offset unavailable' if hits else 'Designs · no section')
        self.geometry('1250x850')
        self.results, self.overlays, self.grids = results, overlays, grids
        self.manifest, self.fwhm = manifest, fwhm
        self.bootstrap_count = int((image_region or {}).get('bootstrap_count', 0))
        self.bootstrap_seed = int((image_region or {}).get('bootstrap_seed', 0))
        self.fiducial_normalization = bool((image_region or {}).get('fiducial_normalization', False))
        self.fiducial_radius = float((image_region or {}).get('fiducial_radius_nm', 3.))
        self.fiducial_references = fiducial_references or {}
        self.mappings = mappings or {}
        self.image_region = ({key: float(image_region[key]) for key in
                              ('left_nm', 'top_nm', 'width_nm', 'height_nm')}
                             if image_region is not None else None)
        self.density_cache = {}
        self.signal_count_cache = {}
        self.stack_cache = None
        self.events = queue.Queue()
        self.jobs = queue.Queue()
        self.generation = 0
        self.closed = False
        self.hits = hits
        navigation = ttk.Frame(self)
        navigation.pack(fill='x', padx=8, pady=4)
        names = list(dict.fromkeys(hit['template'] for hit in hits))
        self.classification_design = tk.StringVar(self, value=names[0] if names else '')
        ttk.Label(navigation, text='Investigate design:').pack(side='left')
        ttk.Combobox(navigation, textvariable=self.classification_design, values=names,
                     state='readonly', width=35).pack(side='left', padx=5)
        sources = getattr(getattr(parent, 'data_owner', None), 'reconstruction_analysis_sources', [])
        self.classification_source = tk.StringVar(self, value=sources[0]['path'] if sources else '')
        if sources:
            ttk.Label(navigation, text='Analysis file:').pack(side='left')
            ttk.Combobox(navigation, textvariable=self.classification_source,
                         values=[source['path'] for source in sources], state='readonly', width=55).pack(side='left', padx=5)
        ttk.Button(navigation, text='Open in Classification',
                   command=lambda: parent.open_design_classification(self.classification_design.get(),
                       self.classification_source.get(), results)).pack(side='left', padx=5)
        threading.Thread(target=self.work, daemon=True).start()
        offsets = '; '.join(f'X {x:g}, Y {y:g} nm' for x, y in self.section_offsets) or 'unavailable'
        ttk.Label(self, text=f'Section offset(s): {offsets} · {len(hits)} template(s)\n'
                  f'Clicked coordinates: X {point[0]:.1f}, Y {point[1]:.1f} nm',
                  padding=8, wraplength=1150).pack(anchor='w')
        ttk.Label(self, text='Designs assigned to the clicked tile are shown together, using the manifest tile size when available. '
                  'Neighboring extraction overlap and smoothing tails are excluded; these are not per-pixel intensity fractions.',
                  wraplength=1150).pack(anchor='w', padx=8)
        view_bar = ttk.Frame(self)
        view_bar.pack(fill='x', padx=8, pady=4)
        ttk.Label(view_bar, text='Measured densities above · simulations below · combined RGB at right · cyan rectangle = image region').pack(side='left')
        ttk.Button(view_bar, text='Original-data RMSE…' if self.bootstrap_count else 'Density RMSE…',
                   command=self.open_density_rmse).pack(side='left', padx=8)
        width_bar = ttk.Frame(self)
        width_bar.pack(fill='x', padx=8, pady=(0, 4))
        ttk.Label(width_bar, text='Simulated FWHM (nm)').pack(side='left')
        self.fwhm_input = tk.StringVar(self, value=str(fwhm if fwhm is not None else 'manifest'))
        width_entry = ttk.Entry(width_bar, textvariable=self.fwhm_input, width=10)
        width_entry.pack(side='left', padx=6)
        width_entry.bind('<Return>', self.apply_fwhm)
        width_entry.bind('<FocusOut>', self.apply_fwhm)
        ttk.Button(width_bar, text='Apply', command=self.apply_fwhm).pack(side='left')
        ttk.Button(width_bar, text='Use manifest', command=self.reset_fwhm).pack(side='left', padx=6)
        ttk.Label(width_bar, text='Positive width in nm, or “manifest”. Updates simulations and image-region RMSE.').pack(side='left')
        histogram_controls = ttk.Frame(self)
        histogram_controls.pack(fill='x', padx=8, pady=4)
        ttk.Label(histogram_controls, text='Histogram counts:').pack(side='left')
        self.histogram_scope = tk.StringVar(self, value='Full aligned template')
        scope = ttk.Combobox(histogram_controls, textvariable=self.histogram_scope,
                             values=('Full aligned template', 'Image region'), state='readonly', width=24)
        scope.pack(side='left', padx=6)
        scope.bind('<<ComboboxSelected>>', lambda _event: self.refresh_histograms())
        ttk.Label(histogram_controls, text='Raw counts per origami, before smoothing, normalization, or 180° symmetrization.').pack(side='left')
        self.status = tk.StringVar(self, value='Loading aligned densities…')
        ttk.Label(self, textvariable=self.status, wraplength=1150).pack(fill='x', padx=8)
        diagnostics = ttk.Frame(self)
        diagnostics.pack(fill='x', padx=8)
        self.details_button = ttk.Button(diagnostics, text='Diagnostic details…', command=self.show_diagnostics, state='disabled')
        self.details_button.pack(side='left')
        if callable(getattr(parent, 'restore_manifest_region', None)):
            ttk.Button(diagnostics, text='Use manifest image region + rebuild',
                       command=self.restore_manifest_region).pack(side='left', padx=6)
        self.diagnostic_details = ''
        self.rgb_summary = tk.StringVar(self)
        ttk.Label(self, textvariable=self.rgb_summary, wraplength=1150, padding=(8, 4)).pack(fill='x')
        self.figure = Figure(figsize=(12, 9), layout='constrained')
        plot_frame = ttk.Frame(self)
        self.plot_viewport = tk.Canvas(plot_frame, highlightthickness=0)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.plot_viewport)
        NavigationToolbar2Tk(self.canvas, self).pack(side='bottom', fill='x')
        horizontal = ttk.Scrollbar(self, orient='horizontal', command=self.plot_viewport.xview)
        horizontal.pack(side='bottom', fill='x')
        vertical = ttk.Scrollbar(plot_frame, orient='vertical', command=self.plot_viewport.yview)
        vertical.pack(side='right', fill='y')
        self.plot_viewport.configure(xscrollcommand=horizontal.set, yscrollcommand=vertical.set)
        plot_frame.pack(fill='both', expand=True)
        self.plot_viewport.pack(side='left', fill='both', expand=True)
        self.plot_window = self.plot_viewport.create_window((0, 0), window=self.canvas.get_tk_widget(), anchor='nw')
        self.plot_viewport.bind('<Configure>', self.resize_plot)
        self.protocol('WM_DELETE_WINDOW', self.close)
        self.bind('<Destroy>', self.on_destroy, add='+')
        self.poll_id = self.after(75, self.poll)
        if hits:
            self.load()
        else:
            self.status.set('No template footprint covers this area. Try clicking within an image section.')

    def resize_plot(self, event):
        width = max(event.width, (len(self.hits)+1)*270)
        height = max(event.height, 950)
        self.plot_viewport.itemconfigure(self.plot_window, width=width, height=height)
        self.plot_viewport.configure(scrollregion=(0, 0, width, height))

    def apply_fwhm(self, _event=None):
        try:
            text = self.fwhm_input.get().strip() or 'manifest'
            width = design_fwhm_nm(self.manifest or {}, text)
        except ValueError as exc:
            self.status.set(str(exc))
            return
        self.fwhm = text
        if width == self.__dict__.get('_requested_fwhm_nm'):
            return
        self.stack_cache = None
        self.load(width)

    def reset_fwhm(self):
        self.fwhm_input.set('manifest')
        self.apply_fwhm()

    def load(self, width=None):
        if not self.hits:
            self.status.set('No template footprint covers this area.')
            return
        try:
            width = design_fwhm_nm(self.manifest or {}, self.fwhm) if width is None else width
        except ValueError as exc:
            self.status.set(str(exc))
            return
        self.generation += 1
        self._requested_fwhm_nm = width
        self.status.set(f'Updating {len(self.hits)} aligned templates · simulated FWHM {width:g} nm…')
        self.rgb_summary.set('Updating image-region RGB comparison…')
        self.figure.clear()
        self.canvas.draw_idle()
        self.jobs.put((self.generation, width))

    def work(self):
        while True:
            job = self.jobs.get()
            if job is None:
                return
            generation, width = job
            if self.closed or generation != self.generation:
                continue
            try:
                cancelled = lambda: self.closed or generation != self.generation
                stack = self.build_stack(cancelled, width)
                payload = (generation, stack, None)
            except Exception as exc:
                payload = (generation, None, str(exc))
            if not self.closed:
                self.events.put(payload)

    def get_density(self, name, cancelled):
        if name not in self.density_cache:
            entry, grid = self.results.get(name), self.grids.get(name)
            sampling = {}
            if self.bootstrap_count and entry is not None:
                picks = entry['picks']
                indices = np.flatnonzero(picks.accepted_mask)
                ids = np.asarray(getattr(picks, 'candidate_indices', np.arange(len(picks.accepted_mask))))[indices]
                sampling['sample_weights'] = bootstrap_weights(name, ids, self.bootstrap_count, self.bootstrap_seed)
            density = measured_density(entry, grid, self.overlays.get(name), cancelled, **sampling) if entry is not None and grid is not None else None
            if not cancelled():
                self.density_cache[name] = density
            return density
        return self.density_cache[name]

    def build_stack(self, cancelled, width=None):
        width = design_fwhm_nm(self.manifest or {}, self.fwhm) if width is None else width
        if self.stack_cache is not None and self.stack_cache.get('fwhm_nm') == width:
            return self.stack_cache
        densities, layouts, errors, signal_counts = {}, {}, [], {}
        for hit in self.hits:
            if cancelled():
                return None
            name = hit['template']
            try:
                densities[name] = self.get_density(name, cancelled)
            except Exception as exc:
                densities[name] = None
                errors.append(f'{name}: {exc}')
            signal_counts[name] = self.get_signal_counts(name, densities.get(name), cancelled)
            if self.manifest is not None and name in self.grids:
                try:
                    layouts[name] = template_layout(self.manifest, name, self.grids[name],
                        self.results.get(name, {}).get('params', {}), self.mappings.get(name, {}),
                        bool(densities[name] and densities[name].get('symmetrized')))
                except (ValueError, KeyError, TypeError) as exc:
                    errors.append(f'{name}: {exc}')
        normalization = {}
        if self.fiducial_normalization:
            from fiducial_normalization import fiducial_definition, pooled_reference, simulated_reference, validate_reference
            for name in dict.fromkeys(hit['template'] for hit in self.hits):
                if cancelled():
                    return None
                try:
                    entry = self.results[name]
                    definition = fiducial_definition(name, entry, self.grids[name], self.manifest, self.mappings.get(name, {}))
                    normalization[name] = dict(simulated=1 / simulated_reference(definition, self.fiducial_radius, width))
                except (ValueError, KeyError, TypeError) as exc:
                    densities[name], layouts[name] = None, None
                    errors.append(f'{name}: fiducial normalization unavailable: {exc}')
                    continue
                try:
                    picks = entry['picks']
                    indices = np.flatnonzero(picks.accepted_mask)
                    ids = np.asarray(getattr(picks, 'candidate_indices', np.arange(len(picks.accepted_mask))))[indices]
                    weights = bootstrap_weights(name, ids, self.bootstrap_count, self.bootstrap_seed)
                    reference = self.fiducial_references.get(name, entry.get('fiducial_reference'))
                    if reference is None:
                        raise ValueError('No per-origami fiducial reference measurements are available.')
                    validate_reference(reference, definition, ids, self.fiducial_radius)
                    measured = pooled_reference(reference, ids, weights)
                    normalization[name].update(measured=1 / measured['reference_per_origami'],
                                               reference_per_origami=measured['reference_per_origami'])
                except (ValueError, KeyError, TypeError) as exc:
                    densities[name] = None
                    errors.append(f'{name}: measured fiducial normalization unavailable: {exc}')
        stack = stack_aligned_templates(self.hits, densities, layouts, self.grids, self.mappings,
                                       width, cancelled, normalization)
        if stack is not None:
            stack['fwhm_nm'] = width
            stack['normalization'] = normalization
            stack['signal_counts'] = signal_counts
            stack['errors'] = errors
            stack['scores'] = {}
            stack['rgb_score'] = None
            stack['rgb_error'] = None
            try:
                stack['rgb_score'] = score_aligned_rgb_stack(stack, densities, self.image_region)
            except ValueError as exc:
                stack['rgb_error'] = str(exc)
            if self.image_region is not None:
                for name in stack['names']:
                    if cancelled():
                        return None
                    if densities.get(name) is None or layouts.get(name) is None:
                        continue
                    try:
                        density = densities[name]
                        simulation = simulated_design_density(layouts[name], extent=density['extent'],
                            shape=density['image'].shape, fwhm_nm=width)
                        score = compare_aligned_densities(density['image'], simulation, density['extent'], self.image_region)
                        stack['scores'][name] = score['nrmse_percent']
                    except ValueError as exc:
                        errors.append(f'{name}: image-region NRMSE unavailable: {exc}')
            if not cancelled():
                self.stack_cache = stack
        return stack

    def get_signal_counts(self, name, density, cancelled):
        if name not in self.signal_count_cache:
            entry = self.results.get(name)
            if density is None and entry is not None:
                density = entry.get('inspection_density')
            try:
                counts = aligned_signal_counts(entry, density, self.overlays.get(name), self.image_region,
                    template=name, bootstrap_count=self.bootstrap_count, bootstrap_seed=self.bootstrap_seed,
                    cancelled=cancelled)
            except (ValueError, KeyError, TypeError) as exc:
                counts = dict(error=str(exc))
            if not cancelled():
                self.signal_count_cache[name] = counts
            return counts
        return self.signal_count_cache[name]

    def poll(self):
        try:
            while True:
                generation, stack, error = self.events.get_nowait()
                if generation == self.generation:
                    try:
                        self.draw_all(stack, error)
                    except Exception as exc:
                        self.status.set(f'Cannot draw template inspection: {exc}')
        except queue.Empty:
            pass
        self.poll_id = self.after(75, self.poll)

    def draw_all(self, stack, error=None):
        self.figure.clear()
        self.diagnostic_details = error or ''
        self.details_button.configure(state='normal' if error else 'disabled')
        if stack is None:
            self.status.set(textwrap.shorten(error or 'Aligned density comparison unavailable.',
                                            width=240, placeholder='… See Diagnostic details.'))
            self.rgb_summary.set('Image-region RGB NRMSE unavailable.')
            self.canvas.draw_idle()
            return
        names = stack['names']
        grid = self.figure.add_gridspec(3, len(names)+1, height_ratios=(1, 1, .8))
        axes = np.empty((2, len(names)+1), dtype=object)
        for row, column in np.ndindex(axes.shape):
            shared = axes[0, 0] if row or column else None
            axes[row, column] = self.figure.add_subplot(grid[row, column], sharex=shared, sharey=shared)
        self.comparison_axes = axes
        self.histogram_axes = {name: self.figure.add_subplot(grid[2, column]) for column, name in enumerate(names)}
        peaks = {field: max(float(np.max(stack[field])), 1e-30) for field in ('measured', 'simulated')}
        hits = {hit['template']: hit for hit in self.hits}
        rgb_colors = {'Red': (1, 0, 0), 'Green': (0, 1, 0), 'Blue': (0, 0, 1)}
        rgb_score = stack.get('rgb_score')
        if stack['missing_measured'] or stack['missing_simulated']:
            rgb_score = None
        if rgb_score is not None:
            def shares(key, signed=False):
                return '  ·  '.join(f'{color} {value:+.1f} pp' if signed else f'{color} {value:.1f}%'
                    for color, value in zip(('R', 'G', 'B'), rgb_score[key]))
            self.rgb_summary.set(
                f"Image-region RGB NRMSE: {rgb_score['nrmse_percent']:.2f}% — preserves color balance; removes overall brightness.\n"
                f"Signal shares — Measured: {shares('measured_share_percent')}    |    Simulated: {shares('simulated_share_percent')}\n"
                f"Measured − simulated: {shares('share_difference_pp', signed=True)} (percentage points)")
        else:
            self.rgb_summary.set('Image-region RGB NRMSE unavailable. ' +
                                 textwrap.shorten(stack.get('rgb_error') or 'Incomplete aligned density comparison.',
                                                  width=180, placeholder='… See Diagnostic details.'))
        for column, name in enumerate(names):
            component = stack['components'][name]
            color = component['color']
            cmap = LinearSegmentedColormap.from_list(color, [(0, 0, 0), rgb_colors[color]])
            hit = hits[name]
            score = stack.get('scores', {}).get(name)
            score_label = f'Image pattern NRMSE {score:.2f}%' if score is not None else 'Image pattern NRMSE unavailable'
            for row, field in enumerate(('measured', 'simulated')):
                axis = axes[row, column]
                plane = component[field]
                missing = name in stack['missing_' + field]
                if plane is not None and not missing:
                    axis.imshow(plane, extent=stack['extent'], origin='lower', interpolation='none',
                                cmap=cmap, vmin=0, vmax=peaks[field])
                else:
                    axis.text(.5, .5, 'Measured density unavailable' if row == 0 else 'Simulation unavailable',
                              ha='center', va='center', wrap=True, transform=axis.transAxes, fontsize=9)
                if row == 0:
                    title = (textwrap.fill(name, 30) + f"\n{color} · {hit['accepted_origami']:,} accepted\n" + score_label)
                    if self.bootstrap_count:
                        title += f"\n{self.bootstrap_count if hit['accepted_origami'] else 0:,} bootstrap draws"
                    reference = stack.get('normalization', {}).get(name, {}).get('reference_per_origami')
                    if reference is not None:
                        title += f'\nMean fiducial/site: {reference:.1f} loc/origami'
                    if hit['kind'] != 'Measured':
                        title += '\n' + hit['kind']
                else:
                    title = 'Simulated · ' + color
                axis.set_title(title, fontsize=9)
                self.format_axis(axis, stack['extent'])
        for row, field in enumerate(('measured', 'simulated')):
            axis = axes[row, -1]
            missing = stack['missing_' + field]
            if len(missing) < len(names):
                axis.imshow(stack[field + '_rgb'], extent=stack['extent'], origin='lower', interpolation='none')
            else:
                axis.text(.5, .5, 'No densities available', ha='center', va='center', transform=axis.transAxes)
            title = ('Measured' if row == 0 else 'Simulated') + ' RGB overlay' + (' · incomplete' if missing else '')
            if rgb_score is not None:
                title += ('\nImage RGB NRMSE ' + f"{rgb_score['nrmse_percent']:.2f}%" if row == 0
                          else '\nImage-region signal shares')
                title += '\n' + shares(field + '_share_percent')
            elif row == 0:
                title += '\nImage RGB NRMSE unavailable'
            axis.set_title(title, fontsize=9)
            self.format_axis(axis, stack['extent'])
        self.figure.suptitle(f"Full aligned designs and combined RGB overlay · simulated FWHM {stack['fwhm_nm']:g} nm")
        if self.bootstrap_count:
            self.figure.suptitle(self.figure._suptitle.get_text() +
                                f'\nBootstrap: {self.bootstrap_count:,} draws/template · seed {self.bootstrap_seed}')
        if self.fiducial_normalization:
            self.figure.suptitle(self.figure._suptitle.get_text() + ' · fiducial normalized')
        messages = ['Each row uses one shared brightness scale for the individual designs and their overlay. '
                    'Measured and simulated rows use separate overall scales because their intensity units differ. '
                    'Pattern NRMSE removes each design’s brightness; RGB NRMSE preserves relative channel strengths. '
                    'Scores use only the cyan image region of these aligned templates.']
        if self.fiducial_normalization:
            messages.append(f'Fiducial normalization uses pooled permanent-site signal within {self.fiducial_radius:g} nm. '
                            'Simulation uses the same apertures; per-design pattern NRMSE still removes overall signal.')
        details = list(stack.get('errors', []))
        if stack['missing_measured']:
            messages.append(f"Missing measured data for {len(stack['missing_measured'])} design(s).")
            details.append('Missing measured data: ' + ', '.join(stack['missing_measured']))
        if stack['missing_simulated']:
            messages.append(f"Missing simulation for {len(stack['missing_simulated'])} design(s).")
            details.append('Missing simulation: ' + ', '.join(stack['missing_simulated']))
        if stack.get('rgb_error'):
            details.append('RGB comparison: ' + stack['rgb_error'])
        if details:
            messages.append('Some comparisons are unavailable. See Diagnostic details.')
        self.diagnostic_details = '\n\n'.join(details)
        self.details_button.configure(state='normal' if details else 'disabled')
        self.status.set(' '.join(messages))
        self.draw_histograms(stack)
        self.canvas.draw_idle()

    def refresh_histograms(self):
        if self.stack_cache is not None and getattr(self, 'histogram_axes', None):
            self.draw_histograms(self.stack_cache)
            self.canvas.draw_idle()

    def draw_histograms(self, stack):
        scope = self.histogram_scope.get()
        key = 'image_counts' if scope == 'Image region' else 'full_counts'
        records = stack.get('signal_counts', {})
        available = [record[key][record['weights'] > 0] for record in records.values()
                     if record is not None and not record.get('error') and record.get(key) is not None]
        maximum = max((float(values.max()) for values in available if len(values)), default=0.)
        count = sum(len(values) for values in available)
        bins = np.linspace(-.5, maximum+.5, min(40, max(1, int(np.ceil(np.sqrt(count)))), int(maximum)+1)+1)
        colors = {'Red': '#d62728', 'Green': '#229933', 'Blue': '#2466dd'}
        largest = 1
        for name, axis in self.histogram_axes.items():
            axis.clear()
            axis.set(xlabel='Localizations per origami', ylabel='Bootstrap draws' if self.bootstrap_count else 'Origami')
            axis.tick_params(labelsize=8)
            record = records.get(name) or {}
            values = record.get(key)
            if record.get('error') or values is None:
                message = record.get('error') or record.get('image_error') or 'Individual localization counts unavailable.'
                axis.text(.5, .5, textwrap.fill(message, 36), ha='center', va='center', transform=axis.transAxes, fontsize=8)
                axis.set_title(f'{scope} counts unavailable', fontsize=9)
                continue
            weights = np.asarray(record['weights'])
            summary = weighted_summary(values, weights)
            if summary is None:
                axis.text(.5, .5, 'No contributing origami', ha='center', va='center', transform=axis.transAxes)
                continue
            color = colors[stack['components'][name]['color']]
            heights, _, _ = axis.hist(values, bins=bins, weights=weights, color=color, edgecolor='white', linewidth=.5)
            largest = max(largest, float(heights.max()))
            axis.axvline(summary['mean'], color='black', linestyle='--', linewidth=1, label='Mean')
            samples = (f"{summary['count']:,} draws · {summary['unique']:,} unique origami" if self.bootstrap_count
                       else f"{summary['count']:,} origami")
            axis.set_title(f"{scope} · {samples}\nMean {summary['mean']:.1f} · Median {summary['median']:.1f}", fontsize=9)
            axis.set_xlim(bins[0], bins[-1])
            axis.legend(fontsize=7, loc='upper right')
        for axis in self.histogram_axes.values():
            axis.set_ylim(0, largest * 1.15)

    def format_axis(self, axis, extent):
        axis.set(xlabel='aligned x (nm)', ylabel='aligned y (nm)', aspect='equal')
        axis.grid(False, which='both')
        axis.tick_params(labelsize=8)
        axis.set_xlim(extent[:2])
        axis.set_ylim(extent[2:])
        if self.image_region is not None:
            region = self.image_region
            left, bottom = region['left_nm'], region['top_nm'] - region['height_nm']
            rectangle = Rectangle((left, bottom), region['width_nm'], region['height_nm'],
                                  fill=False, edgecolor='cyan', linewidth=1.5, label='Image region', zorder=5)
            rectangle.set_path_effects([patheffects.Stroke(linewidth=3, foreground='black'), patheffects.Normal()])
            axis.add_patch(rectangle)
            # Keep malformed or unavailable regions from stretching every plot.
            # The requested rectangle remains clipped to the measured viewport;
            # do not clamp the scoring region or fabricate signal outside it.
            if (left < extent[0] - 1e-8 or left + region['width_nm'] > extent[1] + 1e-8
                    or bottom < extent[2] - 1e-8 or region['top_nm'] > extent[3] + 1e-8):
                axis.text(.02, .02, 'Image region exceeds saved data', transform=axis.transAxes,
                          fontsize=7, color='white', bbox=dict(facecolor='black', alpha=.7, edgecolor='none'))

    def show_diagnostics(self):
        from error_dialog import show_analysis_error
        if self.diagnostic_details:
            show_analysis_error(self, 'Some aligned-density comparisons could not be evaluated.',
                                self.diagnostic_details, title='Density comparison details')

    def restore_manifest_region(self):
        if self.workspace_parent.restore_manifest_region(manifest=self.manifest, rebuild=True):
            self.close()

    def open_density_rmse(self):
        self.workspace_parent.open_density_rmse(fwhm=self.fwhm)

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.jobs.put(None)
        self.after_cancel(self.poll_id)
        self.density_cache.clear()
        self.signal_count_cache.clear()
        self.stack_cache = None
        self.figure.clear()
        self.destroy()

    def on_destroy(self, event):
        if event.widget is self and not self.closed:
            self.closed = True
            self.jobs.put(None)
            self.after_cancel(self.poll_id)
