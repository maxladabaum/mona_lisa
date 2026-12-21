"""Wider inspection crops in locked fitted coordinates, from saved candidate points."""
from dataclasses import replace
import numpy as np
from hashlib import blake2b
from threshold_sweep import check_cancel


def inspection_regions(picks):
    """Use expanded crops only when every candidate has a matching entry.

    Older tiled aggregates can contain only the first tile's expanded crops.
    Keep their complete original crops usable without truncating the gallery.
    """
    expanded = getattr(picks, 'expanded_aligned_regions', None)
    original = getattr(picks, 'aligned_regions', None)
    return (expanded if expanded is not None and original is not None
            and len(expanded) == len(original) else original)


def _expand_region(region, corners, original, extra_nm):
    edges = np.array([corners[1]-corners[0], corners[3]-corners[0]])
    lengths = np.linalg.norm(edges, axis=1)
    if not np.isfinite(corners).all() or np.any(lengths <= 0):
        return original
    basis = edges / lengths[:, None]
    points = (np.asarray(region) - corners.mean(axis=0)) @ basis.T
    keep = np.isfinite(points).all(axis=1) & np.all(np.abs(points) <= lengths/2 + extra_nm, axis=1)
    return points[keep]


def expand_picks(picks, extra_nm=40., cache=None, progress=lambda text: None, cancelled=lambda: False):
    if not np.isfinite(extra_nm) or extra_nm < 0:
        raise ValueError('Extra crop margin must be finite and nonnegative.')
    if (len(picks.regions) != len(picks.aligned_regions)
            or np.shape(picks.rectangle_corners_nm) != (len(picks.regions), 4, 2)):
        raise ValueError('Load a full completed analysis with saved candidate points and fitted rectangles.')
    check_cancel(cancelled)
    if extra_nm == 0:
        return replace(picks, expanded_aligned_regions=picks.aligned_regions, crop_extra_margin_nm=0.)
    if (getattr(picks, 'crop_extra_margin_nm', 0) == extra_nm
            and getattr(picks, 'expanded_aligned_regions', None) is not None
            and inspection_regions(picks) is picks.expanded_aligned_regions):
        return picks
    cache = {} if cache is None else cache
    identities = cache.setdefault('identities', {})
    fingerprints = cache.setdefault('fingerprints', {})
    crops = cache.setdefault('crops', {})
    collections = cache.setdefault('collections', {})
    key = (id(picks.regions), id(picks.rectangle_corners_nm), float(extra_nm))
    if key not in identities:
        expanded = []
        for i, (region, corners) in enumerate(zip(picks.regions, picks.rectangle_corners_nm)):
            check_cancel(cancelled)
            corners = np.asarray(corners, float)
            points = np.asarray(region)
            # Reuse equal saved arrays even when the archive rebuilt separate objects.
            if id(region) not in fingerprints:
                fingerprints[id(region)] = blake2b(np.ascontiguousarray(points).tobytes(), digest_size=16).digest()
            candidate_key = (fingerprints[id(region)], points.shape, points.dtype.str, corners.tobytes(), float(extra_nm))
            bucket = crops.setdefault(candidate_key, [])
            cached = next((item for item in bucket if item[0] is region or np.array_equal(item[0], points)), None)
            if cached is None:
                crop = _expand_region(points, corners, picks.aligned_regions[i], extra_nm)
                bucket.append((region, crop))
                cache['expanded_count'] = cache.get('expanded_count', 0)+1
            else:
                crop = cached[1]
            expanded.append(crop)
            if (i+1) % 500 == 0 or i+1 == len(picks.regions):
                progress(f"Candidates {i+1:,}/{len(picks.regions):,}; {cache.get('expanded_count', 0):,} unique crops expanded")
        collection_key = tuple(map(id, expanded))
        identities[key] = collections.setdefault(collection_key, expanded)
    else:
        progress('Reusing already expanded candidate crops')
    return replace(picks, expanded_aligned_regions=identities[key], crop_extra_margin_nm=float(extra_nm))


def expand_results(results, extra_nm=40., progress=lambda text: None, cancelled=lambda: False):
    output, cache = {}, {}
    for number, (name, entry) in enumerate(results.items(), start=1):
        check_cancel(cancelled)
        prefix = f'Crop expansion — design {number}/{len(results)} ({name}): '
        progress(prefix + 'checking shared candidates')
        picks = expand_picks(entry['picks'], extra_nm, cache, lambda text: progress(prefix + text), cancelled)
        params = dict(entry['params'], crop_extra_margin_nm=float(extra_nm))
        output[name] = dict(entry, picks=picks, params=params)
    # Group identical settings so shared candidate points are measured only once.
    for setting, module in (('boundary_settings', 'boundary_filter'), ('corner_filter_settings', 'corner_filter')):
        groups = {}
        for name, entry in output.items():
            options = entry['params'].get(setting)
            if options and options.get('enabled'):
                groups.setdefault(repr(options), (options, {}))[1][name] = entry
        for options, group in groups.values():
            from importlib import import_module
            check_cancel(cancelled)
            progress(f'Crop expansion complete; updating {module.replace("_", " ")} for {len(group)} designs')
            def filter_progress(text):
                check_cancel(cancelled)
                progress(text)
            output.update(import_module(module).filter_results(group, **options, progress=filter_progress))
    return output
