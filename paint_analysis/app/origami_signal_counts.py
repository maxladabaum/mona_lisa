"""Per-origami localization counts from the same inputs as aligned density."""
import numpy as np

from bootstrap_sampling import bootstrap_weights

REGION_FIELDS = ('left_nm', 'top_nm', 'width_nm', 'height_nm')


def count_region(region):
    return {key: float(region[key]) for key in REGION_FIELDS} if region is not None else None


def aligned_signal_counts(entry, density, overlay=None, region=None, *, template='',
                          bootstrap_count=0, bootstrap_seed=0, cancelled=lambda: False):
    """Count original events before blur, brightness scaling, or symmetrization.

    Never scan acquisition coordinates or infer a distribution from an average.
    Use overlay contributors when that overlay supplies the displayed density.
    """
    if entry is None or density is None:
        raise ValueError('Individual aligned-localization counts are unavailable.')
    extent = tuple(map(float, density['extent']))
    left, right, bottom, top = extent
    region = count_region(region)
    image_error = None
    if region is not None:
        x0, x1 = region['left_nm'], region['left_nm'] + region['width_nm']
        y0, y1 = region['top_nm'] - region['height_nm'], region['top_nm']
        if x0 < left or x1 > right or y0 < bottom or y1 > top:
            image_error = 'Image region extends outside the aligned-density bounds.'
    else:
        image_error = 'No image region is loaded.'

    picks = entry['picks']
    accepted = np.flatnonzero(picks.accepted_mask)
    ids = np.asarray(getattr(picks, 'candidate_indices', np.arange(len(picks.accepted_mask))))[accepted]
    saved = entry.get('inspection_counts')
    uses_overlay = overlay is not None and not bootstrap_count
    if uses_overlay:
        points = getattr(overlay.get('result'), 'aligned_points', None)
        if points is None:
            raise ValueError('This overlay has no individual aligned points for a count distribution.')
        rows = range(len(points))
        ids = None  # Overlay filtering can differ from the accepted classification list.
        source = 'classification overlay contributors'
    elif entry.get('inspection_density') is not None and saved is not None:
        if not np.array_equal(saved['candidate_ids'], ids) or not np.allclose(saved['extent'], extent):
            raise ValueError('Saved per-origami counts do not match this aligned density.')
        full = np.asarray(saved['full_counts'])
        image_counts = saved.get('image_counts')
        if saved.get('region') != region:
            image_counts = None
            image_error = 'Saved per-origami counts use a different image region. Open the full analysis for these counts.'
        for values in (full, image_counts):
            if values is not None and (np.asarray(values).shape != ids.shape or
                    not np.isfinite(values).all() or np.any(np.asarray(values) < 0)):
                raise ValueError('Invalid saved per-origami localization counts.')
        weights = bootstrap_weights(template, ids, bootstrap_count, bootstrap_seed)
        return dict(full_counts=full, image_counts=None if image_counts is None else np.asarray(image_counts),
                    weights=weights, candidate_ids=ids, extent=extent, region=region,
                    image_error=image_error or saved.get('image_error'), source='saved per-origami counts')
    else:
        points = getattr(picks, 'aligned_regions', None)
        if points is None or len(points) != len(picks.accepted_mask):
            raise ValueError('Individual aligned counts were not saved. Open the full analysis or resave a session with per-origami counts.')
        rows = accepted
        source = 'accepted aligned crops'

    full = np.empty(len(rows), dtype=np.int64)
    image_counts = None if image_error else np.empty(len(rows), dtype=np.int64)
    for number, index in enumerate(rows):
        if cancelled():
            return None
        crop = np.asarray(points[int(index)])
        if crop.ndim != 2 or crop.shape[1] != 2:
            raise ValueError('Invalid individual aligned localization coordinates.')
        inside = ((crop[:, 0] >= left) & (crop[:, 0] <= right)
                  & (crop[:, 1] >= bottom) & (crop[:, 1] <= top))
        full[number] = np.count_nonzero(inside)
        if image_counts is not None:
            image_counts[number] = np.count_nonzero(inside & (crop[:, 0] >= x0) & (crop[:, 0] < x1)
                                                    & (crop[:, 1] >= y0) & (crop[:, 1] < y1))
    weights = np.ones(len(rows), dtype=np.int64) if ids is None else bootstrap_weights(template, ids, bootstrap_count, bootstrap_seed)
    return dict(full_counts=full, image_counts=image_counts, weights=weights, candidate_ids=ids,
                extent=extent, region=region, image_error=image_error, source=source)


def counts_record(counts):
    """Compact session metadata; retain observations, not a particular draw."""
    return {key: value.tolist() if isinstance(value, np.ndarray) else value
            for key, value in counts.items() if key != 'weights'}


def weighted_summary(values, weights):
    values, weights = np.asarray(values), np.asarray(weights)
    selected = weights > 0
    values, weights = values[selected], weights[selected]
    count = int(weights.sum())
    if not count:
        return None
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    middle = (count - 1) / 2
    median = np.mean(values[order][np.searchsorted(cumulative, [np.floor(middle), np.ceil(middle)], side='right')])
    return dict(count=count, unique=int(selected.sum()), mean=float(np.average(values, weights=weights)), median=float(median))
