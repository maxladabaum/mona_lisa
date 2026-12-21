"""Reversible candidate QC using saved, unsmoothed aligned localizations."""
import numpy as np


def filter_results(results, bounds, padding, maximum_percent=10, enabled=True, progress=lambda text: None, use_grid_bounds=False, limit_mode="percentage", maximum_count=10):
    bounds = np.asarray(bounds, float)
    if (bounds.shape != (4,) or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]
            or bounds[2] >= bounds[3] or not np.isfinite(padding) or padding < 0):
        raise ValueError('Use left < right, bottom < top, and nonnegative padding.')
    if limit_mode not in ('percentage', 'count'):
        raise ValueError('Choose percentage or count for the outside limit.')
    if limit_mode == 'percentage' and (not np.isfinite(maximum_percent) or not 0 <= maximum_percent <= 100):
        raise ValueError('Maximum outside percentage must be between 0 and 100.')
    if limit_mode == 'count' and (not np.isfinite(maximum_count) or maximum_count < 0 or maximum_count != int(maximum_count)):
        raise ValueError('Maximum outside count must be a nonnegative integer.')
    left, right, bottom, top = bounds + np.array([-padding, padding, -padding, padding])
    output, cache, point_cache = {}, {}, {}
    for name, entry in results.items():
        params = dict(entry['params'])
        base = np.asarray(params.get('boundary_base_qc', params.get('classification_qc_eligible')), bool)
        n = len(entry['picks'].accepted_mask)
        if base.shape != (n,):
            raise ValueError('Saved QC eligibility is missing. Load a full completed analysis.')
        from crop_expansion import inspection_regions
        regions = inspection_regions(entry['picks'])
        if enabled and (regions is None or len(regions) != n):
            raise ValueError('Load the full completed analysis to inspect localizations outside the boundary.')
        if enabled:
            key = id(regions)
            if key not in cache:
                fractions, counts = np.ones(n), np.ones(n)
                for i, region in enumerate(regions):
                    if id(region) not in point_cache:
                        points = np.asarray(region)
                        fraction = outside_count = np.inf
                        if len(points) and np.isfinite(points[:, :2]).all():
                            outside = ((points[:, 0] < left) | (points[:, 0] > right)
                                       | (points[:, 1] < bottom) | (points[:, 1] > top))
                            fraction = float(outside.mean())
                            outside_count = int(outside.sum())
                        point_cache[id(region)] = fraction, outside_count
                    fractions[i], counts[i] = point_cache[id(region)]
                    if i % 500 == 0:
                        progress(f'Checking aligned boundary: {i:,}/{n:,} candidates ({name})')
                cache[key] = fractions, counts
            fractions, counts = cache[key]
            passed = (counts <= maximum_count if limit_mode == 'count' else fractions <= maximum_percent / 100)
        else:
            fractions, counts, passed = np.zeros(n), np.zeros(n), np.ones(n, bool)
        params.update(boundary_base_qc=base, boundary_settings=dict(enabled=enabled, use_grid_bounds=bool(use_grid_bounds),
            bounds=bounds.tolist(), padding=padding, maximum_percent=maximum_percent,
            limit_mode=limit_mode, maximum_count=maximum_count),
            boundary_outside_fraction=fractions, boundary_outside_count=counts, boundary_passed=passed,
            classification_qc_eligible=base & passed & np.asarray(params.get('corner_filter_passed', np.ones(n)), bool))
        output[name] = dict(entry, params=params)
    return output


def gallery_mask(results, name):
    """Display the design cohort before boundary QC, without changing acceptance."""
    entry = results[name]
    accepted = np.asarray(entry['picks'].accepted_mask, bool)
    params = entry['params']
    if not (params.get('boundary_settings', {}).get('enabled') or params.get('corner_filter_settings', {}).get('enabled')):
        return accepted
    count = len(accepted)
    matches = np.zeros(count, int)
    selected = np.zeros(count, bool)
    for other_name, other in results.items():
        p = other['params']
        exact = np.asarray(p.get('classification_exact_digital_match', ()), bool)
        base = np.asarray(p.get('boundary_base_qc', p.get('classification_qc_eligible', ())), bool)
        if exact.shape != (count,) or base.shape != (count,):
            return accepted
        eligible = exact & base
        matches += eligible
        if other_name == name:
            selected = eligible
    dispositions = params.get('classification_dispositions', [''] * count)
    excluded = np.array(['suppressed duplicate' in str(d) or 'tile halo' in str(d) for d in dispositions])
    failed = ~(np.asarray(params.get('boundary_passed', np.ones(count)), bool)
               & np.asarray(params.get('corner_filter_passed', np.ones(count)), bool))
    return accepted | (selected & (matches == 1) & failed & ~excluded)
