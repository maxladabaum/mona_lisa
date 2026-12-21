"""Recheck corner support on saved poses without refitting or changing barcodes."""
import numpy as np
from origami_analysis import alignment_corner_counts, alignment_corner_sites


def filter_results(results, radius_nm, minimum, enabled=True, progress=lambda text: None):
    from paint_analysis_gui import alignment_template_overlay_points
    if (not np.isfinite(radius_nm) or radius_nm <= 0 or not np.isfinite(minimum)
            or minimum < 1 or minimum != int(minimum)):
        raise ValueError('Corner radius must be positive; minimum localizations must be a positive integer.')
    output, cache, point_cache = {}, {}, {}
    for name, entry in results.items():
        p = dict(entry['params'])
        picks = entry['picks']
        n = len(picks.accepted_mask)
        base = np.asarray(p.get('boundary_base_qc', p.get('classification_qc_eligible')), bool)
        if base.shape != (n,):
            raise ValueError('Load a full completed analysis with saved QC eligibility.')
        counts, sites = np.zeros((n, 0), int), np.empty((0, 2))
        passed = np.ones(n, bool)
        if enabled:
            from crop_expansion import inspection_regions
            regions = inspection_regions(picks)
            if regions is None or len(regions) != n:
                raise ValueError('Load the full completed analysis to measure corner support.')
            geometry = alignment_template_overlay_points(picks.template_points_nm, p)
            sites = alignment_corner_sites(geometry)
            if not len(sites) or not np.isfinite(sites).all():
                raise ValueError(f'{name}: saved alignment corner geometry is unavailable.')
            key = (id(regions), sites.tobytes(), float(radius_nm))
            if key not in cache:
                counts = np.zeros((n, len(sites)), int)
                valid = np.zeros(n, bool)
                for i, region in enumerate(regions):
                    points = np.asarray(region)
                    point_key = (id(region), key[1], key[2])
                    if point_key not in point_cache:
                        finite = bool(len(points) and np.isfinite(points).all())
                        support = (alignment_corner_counts([points], sites, radius_nm)[0]
                                   if finite else np.zeros(len(sites), int))
                        point_cache[point_key] = support, finite
                    counts[i], valid[i] = point_cache[point_key]
                    if i % 500 == 0:
                        progress(f'Checking corner support: {i:,}/{n:,} candidates ({name})')
                cache[key] = counts, valid
            counts, valid = cache[key]
            passed = valid & np.all(counts >= minimum, axis=1)
        boundary_pass = np.asarray(p.get('boundary_passed', np.ones(n)), bool)
        p.update(boundary_base_qc=base,
                 corner_filter_settings=dict(enabled=enabled, radius_nm=float(radius_nm), minimum=int(minimum)),
                 corner_filter_counts=counts, corner_filter_sites=sites, corner_filter_passed=passed,
                 classification_qc_eligible=base & boundary_pass & passed)
        output[name] = dict(entry, params=p)
    return output
