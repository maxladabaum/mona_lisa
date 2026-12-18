"""Pooled, per-template reference measurements at manifest always-ON sites."""
import numpy as np
from scipy.spatial import cKDTree

from bootstrap_sampling import accepted_sampling


def fiducial_definition(name, entry, grid, manifest, mapping):
    from classification_design import DesignManifest
    index = DesignManifest(manifest)
    layout = index.mapped_layout(name, grid, entry.get('params', {}), mapping)
    sites = layout['points'][layout['roles'] == 'fiducial']
    if not len(sites):
        raise ValueError(f'{name}: the manifest has no permanent always-ON fiducial sites.')
    grid = np.asarray(grid, float)
    distance, indices = cKDTree(grid).query(sites)
    if np.any(distance > 1e-6):
        raise ValueError(f'{name}: fiducials do not match the aligned template grid.')
    return dict(sites_nm=sites, grid_nm=grid, grid_indices=indices, layout=layout)


def reference_counts(points, definition, radius):
    """Assign each localization once to its nearest grid site, within radius."""
    distance, nearest = cKDTree(definition['grid_nm']).query(points)
    keep = (distance <= radius) & np.isin(nearest, definition['grid_indices'])
    counts = np.bincount(nearest[keep], minlength=len(definition['grid_nm']))
    return counts[definition['grid_indices']], keep


def validate_reference(reference, definition, candidate_ids, radius):
    ids = np.asarray(reference['candidate_ids'])
    counts = np.asarray(reference['counts'])
    sites = np.asarray(reference['sites_nm'])
    if (float(reference['radius_nm']) != radius or sites.shape != definition['sites_nm'].shape
            or not np.allclose(sites, definition['sites_nm'], atol=1e-8, rtol=0)
            or not np.array_equal(ids, candidate_ids)):
        raise ValueError('Saved fiducial measurements use different sites, radius, or accepted candidates. '
                         'Open the original analysis and rebuild/resave to change the reference.')
    if counts.shape != (len(ids), len(sites)) or not np.isfinite(counts).all() or np.any(counts < 0):
        raise ValueError('Invalid saved fiducial counts.')
    return reference


def prepare_fiducial_references(source, results, mappings, settings, manifest, grids, progress=None, *, source_index=None, neighborhood_cache=None):
    """Reuse saved per-origami counts or measure full-source neighborhoods once.

    Shared reference localizations are excluded before bootstrap weighting.
    Old fixed-region sessions cannot establish missing fiducial observations.
    """
    from origami_composite import _reconstruction_source, pose_basis
    names = [name for name in results if mappings.get(name, {}).get('include', True)
             and np.any(results[name]['picks'].accepted_mask)]
    definitions, references, samples = {}, {}, {}
    for name in names:
        definitions[name] = fiducial_definition(name, results[name], grids[name], manifest, mappings.get(name, {}))
        samples[name] = accepted_sampling(name, results[name]['picks'], settings)
        saved = results[name].get('fiducial_reference')
        if saved is not None:
            references[name] = validate_reference(saved, definitions[name], samples[name][1], settings.fiducial_radius_nm)
        elif results[name].get('fiducial_source_unavailable', False):
            raise ValueError(f'{name}: this older reconstruction session has no fiducial measurements. '
                             'Open the original analysis in Reconstruction and save a new session with fiducial normalization enabled.')
    pending = [name for name in names if name not in references]
    if not pending:
        return references
    if references:
        raise ValueError('Mixed saved/missing fiducial measurements. Rebuild from the original analysis for a consistent reference.')
    if progress:
        progress('Preparing permanent-fiducial reference neighborhoods…')
    if source_index is None:
        source = _reconstruction_source(source, results, names, settings, progress,
                                        reference_sites={name: definitions[name]['sites_nm'] for name in names})
        tree = cKDTree(source)
    else:
        if source_index.data is not source:
            raise ValueError('The cached source index does not describe these coordinates.')
        tree = source_index
    if neighborhood_cache is not None:
        neighborhood_cache.validate(tree, settings)
    ownership = np.zeros(len(source), np.uint8)

    def measure(corners, definition):
        center, basis = pose_basis(corners)
        world = definition['sites_nm'] @ basis.T + center
        groups = tree.query_ball_point(world, settings.fiducial_radius_nm)
        ids = np.unique(np.concatenate([np.asarray(group, dtype=int) for group in groups]))
        local = (source[ids] - center) @ basis
        distance, nearest = cKDTree(definition['grid_nm']).query(local)
        keep = (distance <= settings.fiducial_radius_nm) & np.isin(nearest, definition['grid_indices'])
        return ids[keep], nearest[keep]

    def observations(name):
        definition = definitions[name]
        for index in samples[name][0]:
            corners = results[name]['picks'].rectangle_corners_nm[index]
            if neighborhood_cache is None:
                yield measure(corners, definition)
            else:
                yield neighborhood_cache.get('fiducial', corners,
                    (definition['sites_nm'], definition['grid_nm'], definition['grid_indices']),
                    lambda: measure(corners, definition))

    for name in names:
        for ids, _ in observations(name):
            ownership[ids] = np.minimum(ownership[ids] + 1, 2)
    for number, name in enumerate(names, 1):
        if progress:
            progress(f'Measuring fiducials: {name} ({number}/{len(names)} templates)')
        counts = []
        for ids, site_indices in observations(name):
            values = np.bincount(site_indices[ownership[ids] == 1], minlength=len(definitions[name]['grid_nm']))[definitions[name]['grid_indices']]
            counts.append(values)
        references[name] = dict(candidate_ids=samples[name][1], counts=np.asarray(counts),
            sites_nm=definitions[name]['sites_nm'], radius_nm=settings.fiducial_radius_nm,
            method='nearest-physical-site circular aperture; no background subtraction; shared reference localizations excluded')
    return references


def pooled_reference(reference, candidate_ids, multiplicities):
    if reference is None or not np.array_equal(reference['candidate_ids'], candidate_ids):
        raise ValueError('Fiducial normalization requires matching saved measurements for every sampled origami.')
    counts = np.asarray(reference['counts'], float)
    if (counts.ndim != 2 or counts.shape[0] != len(candidate_ids) or not counts.shape[1]
            or not np.isfinite(counts).all() or np.any(counts < 0)):
        raise ValueError('Invalid fiducial reference counts.')
    per_site = np.asarray(multiplicities) @ counts
    divisor = float(per_site.mean())
    if not np.isfinite(divisor) or divisor <= 0:
        raise ValueError('No positive fiducial reference signal in this draw. Check sites/radius or use another normalization.')
    return dict(divisor=divisor, pooled_per_site_counts=per_site.tolist(),
                site_count=counts.shape[1], reference_per_origami=divisor / np.sum(multiplicities),
                radius_nm=float(reference['radius_nm']), sites_nm=np.asarray(reference['sites_nm']).tolist())


def reference_record(reference):
    return dict(candidate_ids=np.asarray(reference['candidate_ids']).tolist(),
                counts=np.asarray(reference['counts']).tolist(), sites_nm=np.asarray(reference['sites_nm']).tolist(),
                radius_nm=float(reference['radius_nm']), method=reference.get('method', 'saved fiducial counts'))


def simulated_reference(definition, radius, fwhm):
    """Integrate the same fiducial apertures in the simulated density."""
    from classification_design import simulated_design_density
    sites = definition['sites_nm']
    low, high = sites.min(axis=0) - radius, sites.max(axis=0) + radius
    extent = (low[0], high[0], low[1], high[1])
    size = high - low
    pixel = max(.2, np.sqrt(np.prod(size) / 500_000))
    nx, ny = np.ceil(size / pixel).astype(int)
    dx, dy = size / [nx, ny]
    image = simulated_design_density(definition['layout'], extent=extent, shape=(ny, nx), fwhm_nm=fwhm)
    x, y = np.meshgrid(low[0] + (np.arange(nx)+.5)*dx, low[1] + (np.arange(ny)+.5)*dy)
    _, keep = reference_counts(np.column_stack((x.ravel(), y.ravel())), definition, radius)
    value = float(image.ravel()[keep].sum() * dx * dy / len(sites))
    if not np.isfinite(value) or value <= 0:
        raise ValueError('No simulated fiducial reference signal.')
    return value
