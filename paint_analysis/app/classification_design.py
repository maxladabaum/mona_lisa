"""Expected per-origami designs in the saved classification alignment frame."""
import re
import math

import numpy as np
from origami_composite import manifest_column_positions


DEFAULT_DESIGN_FWHM_NM = 7.5  # RGB Image Gaussian preview default.
BARCODE_SORT_OPTIONS = (
    'Manual / export order',
    'ON-bit distance (closest first)',
    'ON-bit count, then distance',
)


def barcode_spacing(name, grid, params, manifest=None):
    """Return (ON-bit count, mean pairwise bit-centroid distance in nm).

    Each logical bit counts once, irrespective of how many sites encode it.
    Canvas and always-on alignment sites are excluded. Fewer than two ON bits
    have no pairwise distance, represented by None rather than zero.
    """
    model = params.get('logical_model') or params.get('digital_pixel_model') or {}
    active = model.get('active_bits')
    groups = model.get('bit_physical_cells', model.get('bit_cells'))
    if active is not None and groups is not None:
        grid = np.asarray(grid, dtype=float)
        if (grid.ndim != 2 or grid.shape[1] != 2
                or int(np.prod(model.get('physical_shape', (0, 0)))) != len(grid)):
            raise ValueError('Missing full physical lattice for barcode sorting.')
        centers = []
        for group in groups:
            indices = np.asarray(group)
            if (indices.ndim != 1 or not len(indices)
                    or indices.dtype.kind not in 'iu'
                    or np.any(indices < 0) or np.any(indices >= len(grid))):
                raise ValueError('Invalid physical barcode sites.')
            centers.append(grid[indices].mean(axis=0))
    elif manifest is not None:
        design = manifest.find(name, params)
        active = design['bits']
        geometry = manifest.document['geometry']
        xs = manifest_column_positions(geometry)
        sy = float(geometry['site_pitch_y_nm'])
        centers = []
        for group in design.get('barcode_sites', ()):
            points = []
            for row, column in group:
                row, column = int(str(row).removeprefix('H')), int(column)
                if row not in range(1, 16, 2) or column not in range(1, 13):
                    raise ValueError('Invalid manifest barcode sites.')
                points.append((xs[12-column], -(row-1)/2 * sy))
            if not points:
                raise ValueError('Empty physical barcode group.')
            centers.append(np.mean(points, axis=0))
    else:
        raise ValueError('No physical barcode metadata available.')
    if (active is None or not len(active) or len(active) != len(centers)
            or any(bit not in (0, 1) for bit in active)
            or not np.all(np.isfinite(centers))):
        raise ValueError('Invalid barcode bits or physical positions.')
    points = np.asarray(centers)[np.asarray(active, dtype=bool)]
    count = len(points)
    if count < 2:
        return count, None
    pairs = np.triu_indices(count, k=1)
    distances = np.linalg.norm(points[:, None] - points[None, :], axis=-1)
    return count, float(np.mean(distances[pairs]))


def order_barcodes(names, metrics, mode, manual_order=()):
    """Stable presentation order; unknown geometry and Unclassified sort last."""
    names = list(names)
    base = list(dict.fromkeys([n for n in manual_order if n in names] + names))
    if mode not in BARCODE_SORT_OPTIONS[1:]:
        return base
    def key(name):
        if name == 'Unclassified':
            return (3, 0, 0)
        metric = metrics.get(name)
        if metric is None:
            return (2, 0, 0)
        count, distance = metric
        if mode == BARCODE_SORT_OPTIONS[2]:
            return (0, count, round(distance or 0., 8))
        # Zero/single-bit patterns have no pairwise distance. Keep them after
        # patterns with measurable spacing, before unavailable metadata.
        return (1, count, 0) if distance is None else (0, round(distance, 8), count)
    return sorted(base, key=key)


def barcode_spacing_label(metric):
    if metric is None:
        return 'Bit spacing unavailable'
    count, distance = metric
    return f'{count} ON · ' + (f'{distance:.1f} nm mean' if distance is not None else 'spacing N/A')


def design_fwhm_nm(document, override=None):
    if override is None or str(override).strip().lower() in ('', 'manifest'):
        override = (document.get('gaussian_reconstruction') or {}).get('fwhm_nm', DEFAULT_DESIGN_FWHM_NM)
    try:
        width = float(override)
    except (TypeError, ValueError):
        raise ValueError('Simulated FWHM must be positive nm, or “manifest”.') from None
    if not np.isfinite(width) or width <= 0:
        raise ValueError('Simulated FWHM must be finite and greater than zero.')
    return width


class DesignManifest:
    def __init__(self, document):
        if not isinstance(document, dict) or not document.get('designs') or not document.get('geometry'):
            raise ValueError('Choose an image_manifest.json containing RGB designs and geometry.')
        self.document = document
        self.by_code, self.by_name = {}, {}
        for design in document['designs']:
            bits = design.get('bits', [])
            if not bits or any(bit not in (0, 1) for bit in bits):
                raise ValueError('Manifest contains invalid barcode bits.')
            code = ''.join(str(int(bit)) for bit in bits)
            if code in self.by_code or design['name'] in self.by_name:
                raise ValueError('Manifest contains duplicate barcode codes or design names.')
            if not design.get('image_sites'):
                raise ValueError(f'{design["name"]}: missing programmed canvas sites.')
            self.by_code[code] = design
            self.by_name[design['name']] = design
        manifest_column_positions(document['geometry'])

    def find(self, name, params):
        design = self.by_name.get(name)
        match = re.fullmatch(r'design_[0-9]+_code_([0-9]+)', name)
        if design is None and match:
            candidates = [d for code, d in self.by_code.items() if int(code, 2) == int(match[1])]
            design = candidates[0] if len(candidates) == 1 else None
        if design is None:
            raise ValueError('No manifest design matches this classification.')
        model = params.get('logical_model') or params.get('digital_pixel_model') or {}
        active = model.get('active_bits')
        if active is not None and tuple(map(int, active)) != tuple(design['bits']):
            raise ValueError('Manifest barcode differs from the saved classification bits.')
        return design

    def layout(self, name, grid, params, *, symmetrized=False):
        design = self.find(name, params)
        geometry = self.document['geometry']
        signs = np.array([-1 if params.get('mirror_all_templates') else 1,
                          -1 if params.get('mirror_template_y') else 1])
        canonical = np.asarray(grid, dtype=float) * signs
        xs, ys = np.unique(canonical[:, 0]), np.unique(canonical[:, 1])[::-1]
        sy = float(geometry['site_pitch_y_nm'])
        if (len(xs) != 12 or len(ys) != 8
                or not np.allclose(xs - xs[0], manifest_column_positions(geometry), atol=.05)
                or not np.allclose(ys[0] - ys, np.arange(8) * sy, atol=.05)):
            raise ValueError('Manifest spacing or central gap does not match this alignment.')
        sites = {}
        def add(row, column, fraction, role):
            row, column = int(str(row).removeprefix('H')), int(column)
            if row not in range(1, 16, 2) or column not in range(1, 13):
                raise ValueError('Manifest contains an invalid physical site.')
            fraction = float(fraction)
            if not np.isfinite(fraction) or not 0 <= fraction <= 1:
                raise ValueError('Programmed site fractions must be between 0 and 1.')
            key = (row, column)
            if key in sites:
                raise ValueError('Manifest assigns the same physical site more than once.')
            sites[key] = (np.array([xs[12-column], ys[(row-1)//2]]) * signs, fraction, role)
        for site in design['image_sites']:
            add(site['row'], site['column'], site['replacement_fraction'], 'canvas')
        groups = design.get('barcode_sites')
        if not groups or len(groups) != len(design['bits']):
            raise ValueError('Manifest is missing the barcode site layout.')
        for bit, group in zip(design['bits'], groups):
            for row, column in group:
                add(row, column, bit, 'barcode')
        for row, column in design.get('always_on_sites', geometry.get('always_on_sites', [])):
            add(row, column, 1, 'fiducial')
        points = np.array([v[0] for v in sites.values()])
        fractions = np.array([v[1] for v in sites.values()])
        roles = np.array([v[2] for v in sites.values()])
        if symmetrized:
            # The measured overlay averages both orientations; compare with
            # the same operation on the programmed design, including overlaps.
            merged = {}
            for point, fraction in zip(np.vstack([points, -points]), np.tile(fractions / 2, 2)):
                key = tuple(np.round(point, 8))
                merged[key] = merged.get(key, 0.) + fraction
            points = np.array(list(merged))
            fractions = np.array(list(merged.values()))
            roles = np.full(len(points), 'averaged')
        return dict(points=points, fractions=fractions, roles=roles,
                    code=''.join(map(str, design['bits'])), name=design['name'],
                    color=design['color'], diameter=.65 * min(float(geometry['site_pitch_x_nm']), sy))

    def mapped_layout(self, name, grid, params, mapping, *, symmetrized=False):
        """An explicit reconstruction code selects the intended manifest design.

        Keep physical alignment metadata, but do not treat a manually remapped
        template's original digital bits as the bits of the target design.
        Classification's strict name/bit validation remains in layout().
        """
        code = mapping.get('code')
        if code:
            if code not in self.by_code:
                raise ValueError(f'{name}: mapped barcode code is absent from the image manifest.')
            design = self.by_code[code]
            model = params.get('logical_model') or params.get('digital_pixel_model') or {}
            params = dict(params, logical_model=dict(model, active_bits=tuple(design['bits'])))
            name = design['name']
        return self.layout(name, grid, params, symmetrized=symmetrized)


def simulated_design_density(layout, *, extent, fwhm_nm=DEFAULT_DESIGN_FWHM_NM, shape=None):
    """The RGB preview's unit-integral Gaussian model, in aligned coordinates.

    Sample at bin centers, with additive signal weighted by programmed fraction.
    Include barcode/fiducial sites for the single-origami comparison; crop tails
    at the viewport without wrapping or renormalizing them.
    """
    fwhm_nm = design_fwhm_nm({}, fwhm_nm)
    extent = np.asarray(extent, dtype=float)
    if extent.shape != (4,) or not np.isfinite(extent).all() or extent[1] <= extent[0] or extent[3] <= extent[2]:
        raise ValueError('Simulated density needs finite, increasing plot bounds.')
    width, height = extent[1] - extent[0], extent[3] - extent[2]
    if shape is None:
        pixel = max(min(.15, fwhm_nm / 4), math.sqrt(width * height / 1_900_000))
        shape = (math.ceil(height / pixel), math.ceil(width / pixel))
    if len(shape) != 2 or any(int(size) != size or size < 1 for size in shape) or math.prod(shape) > 4_000_000:
        raise ValueError('Simulated density exceeds the four-million-pixel display limit.')
    ny, nx = map(int, shape)
    points = np.asarray(layout['points'], dtype=float).reshape(-1, 2)
    fractions = np.asarray(layout['fractions'], dtype=float)
    if (fractions.shape != (len(points),) or not np.isfinite(points).all()
            or not np.isfinite(fractions).all() or np.any(fractions < 0)):
        raise ValueError('Simulated design sites and weights must be finite and nonnegative.')
    xs = extent[0] + (np.arange(nx) + .5) * width / nx
    ys = extent[2] + (np.arange(ny) + .5) * height / ny
    sigma = fwhm_nm / math.sqrt(8 * math.log(2))
    source_x, ix = np.unique(points[:, 0], return_inverse=True)
    source_y, iy = np.unique(points[:, 1], return_inverse=True)
    weights = np.zeros((len(source_y), len(source_x)))
    np.add.at(weights, (iy, ix), fractions)
    kx = np.exp(-.5 * ((xs[:, None] - source_x) / sigma)**2)
    ky = np.exp(-.5 * ((ys[:, None] - source_y) / sigma)**2)
    return (ky @ weights @ kx.T) / (2 * math.pi * sigma**2)


def draw_design(axis, layout, *, extent, cmap='magma', symmetrized=False,
                fwhm_nm=DEFAULT_DESIGN_FWHM_NM, shape=None):
    axis.grid(False, which='both', axis='both')
    density = simulated_design_density(layout, extent=extent, fwhm_nm=fwhm_nm, shape=shape)
    marks = axis.imshow(density, extent=extent, origin='lower', cmap=cmap,
                        interpolation='none', aspect='equal', vmin=0,
                        vmax=float(density.max()) if np.any(density) else 1.)
    axis.set_xlim(extent[:2]); axis.set_ylim(extent[2:])
    axis.set_aspect('equal')
    axis.set_xlabel('aligned x (nm)'); axis.set_ylabel('aligned y (nm)')
    axis.set_title(f"Simulated aligned density · {layout['color']}\nBarcode {layout['code']} · FWHM {fwhm_nm:g} nm"
                   + (' · 0°/180° mean' if symmetrized else ''), fontsize=10)
    return marks
