"""Adapt existing rigid poses, barcode evidence and occupancy rules to ADC sweeps."""
from dataclasses import asdict
import re

import numpy as np

from adc_analysis import ADCStudy, SITE_IDS, parse_manifest, site_rows, error_metrics
from binary_occupancy import OccupancySettings, _measure
from origami_composite import CompositeSettings
from threshold_sweep import sweep_thresholds, original_on_thresholds


def template_codes(results, designs, mappings=None):
    codes = {}
    for name, entry in results.items():
        # Saved logical-template bits take precedence over display names.
        model = entry.get('params', {}).get('logical_model') or {}
        active = model.get('active_bits')
        code = ''.join(str(int(b)) for b in active) if active is not None and len(active) == 8 and all(b in (0, 1) for b in active) else ''
        explicit = str((mappings or {}).get(name, {}).get('code', '')).strip()
        if code and explicit and explicit != code:
            raise ValueError(f'{name}: mapping code disagrees with saved classification bits.')
        if not code: code = explicit
        if not code:
            match = re.fullmatch(r'design_\d+_code_(\d+)', name)
            if match and int(match[1]) < 256: code = format(int(match[1]), '08b')
        if not code:
            matched = [c for c, d in designs.items() if d['name'] == name]
            if len(matched) == 1: code = matched[0]
        if code not in designs:
            raise ValueError(f'{name}: cannot match its barcode to the ADC manifest. Set its binary code in reconstruction mappings.')
        if code in codes.values():
            raise ValueError(f'Duplicate classification templates for barcode {code}.')
        codes[name] = code
    if not codes:
        raise ValueError('Open a completed analysis or run classification first.')
    return codes


def measurement_layout(designs, results, grids, codes, radius):
    layout = {}
    reference = next(iter(results))
    names = {c: n for n, c in codes.items()}
    for code, design in designs.items():
        name = names.get(code)
        ref = name or reference
        params = results[ref].get('params', {})
        signs = np.array([-1 if params.get('mirror_all_templates') else 1,
                          -1 if params.get('mirror_template_y') else 1])
        grid = np.asarray(grids[ref], float)
        canonical = grid*signs
        xs, ys = np.unique(canonical[:, 0]), np.unique(canonical[:, 1])[::-1]
        if len(xs) != 12 or len(ys) != 8 or not np.isfinite(grid).all():
            raise ValueError('ADC analysis requires a full 12-column × 8-row physical alignment grid.')
        # Check the analog half; the digital/analog central gap can vary.
        if (not np.allclose(np.diff(xs[6:11]), design['pitch_x_nm'], atol=.05)
                or not np.allclose(-np.diff(ys), design['pitch_y_nm'], atol=.05)):
            raise ValueError(f'{ref}: physical analog spacing differs from the storage manifest.')
        sites = np.array([[xs[12-int(s[4:])], ys[(int(s[1:3])-1)//2]] for s in SITE_IDS])*signs
        layout[code] = dict(template=name, code=code, ids=list(SITE_IDS), sites=sites,
                            targets=design['targets'], design_name=design['name'])
    points = np.concatenate([row['sites'] for row in layout.values()])
    lo, hi = points.min(axis=0)-radius-1e-5, points.max(axis=0)+radius+1e-5
    settings = CompositeSettings(left_nm=float(lo[0]), top_nm=float(hi[1]),
        width_nm=float(hi[0]-lo[0]), height_nm=float(hi[1]-lo[1]), sigma_nm=0,
        exclusion_radius_nm=0, bootstrap_count=0)
    settings.validate()
    return layout, settings


def measure_study(manifest, results, source, grids, classifier=None, mappings=None,
                  progress=lambda text: None, cancelled=lambda: False, source_path=''):
    classifier = classifier or OccupancySettings(diagnostic_origami=0)
    classifier.validate()
    designs = parse_manifest(manifest)
    codes = template_codes(results, designs, mappings)
    source = np.asarray(source)
    if source.ndim != 2 or source.shape[1] != 2:
        raise ValueError('Full source localization coordinates are required to measure the analog canvas.')
    # Avoid counting one candidate in two assigned classes, while permitting
    # compact per-template candidate arrays with explicit globally unique IDs.
    seen = set()
    for name, entry in results.items():
        picks = entry['picks']
        ids = np.asarray(getattr(picks, 'candidate_indices', np.arange(len(picks.accepted_mask))))
        selected = ids[np.asarray(picks.accepted_mask, bool)]
        if len(set(selected)) != len(selected) or seen.intersection(selected):
            raise ValueError('Accepted candidate IDs overlap across barcode classes; use one pooled analysis with unique IDs.')
        seen.update(selected)
    layout, settings = measurement_layout(designs, results, grids, codes, classifier.radius_nm)
    def report(text):
        if cancelled(): raise InterruptedError('ADC measurement cancelled.')
        progress(text)
    report('Extracting analog sites using saved poses')
    populations, shared = _measure(source, results, layout, settings, classifier, report)
    return ADCStudy(designs, populations, dict(manifest=manifest, source_path=str(source_path),
        classifier=asdict(classifier), extraction=asdict(settings), template_codes=codes,
        original_barcode_thresholds=original_on_thresholds(results), shared_localizations=shared,
        classification_params={name: {k: entry.get('params', {}).get(k) for k in
            ('min_site_localizations','min_site_evidence','site_mask_radius_nm','mirror_all_templates','mirror_template_y')}
            for name, entry in results.items()}))


def threshold_sensitivity(manifest, results, source, grids, barcode_start=5, barcode_stop=15,
                          barcode_step=1, analog_thresholds=(1, 2, 3, 5, 8), radius_nm=2,
                          margin=0, mappings=None, progress=lambda text: None, cancelled=lambda: False):
    analog_thresholds = list(analog_thresholds)
    if not analog_thresholds or any(not np.isfinite(t) or int(t) != t or t < 1 for t in analog_thresholds):
        raise ValueError('Analog thresholds must be positive integers.')
    sweep = sweep_thresholds(results, barcode_start, barcode_stop, progress, cancelled, step=barcode_step)
    # A compact structured table avoids hundreds of thousands of Python dicts
    # for a full 256-population threshold grid.
    detail_fields = ('barcode_threshold','analog_threshold','code','site','family','preparation',
                     'target','measured','valid','particles')
    detail_dtype = [('barcode_threshold','f8'),('analog_threshold','i4'),('code','S8'),('site','S6'),
                    ('family','S12'),('preparation','i1'),('target','f8'),('measured','f8'),('valid','i8'),('particles','i8')]
    combinations = len(sweep.thresholds)*len(set(analog_thresholds))
    site_count = len(parse_manifest(manifest))*40
    details = np.empty((combinations, site_count), dtype=detail_dtype)
    rows = []
    for i, threshold in enumerate(sweep.thresholds):
        if cancelled(): raise InterruptedError('ADC threshold analysis cancelled.')
        progress(f'Barcode threshold {threshold:g}: measuring assigned populations')
        # Recompute shared-signal ownership after reassignment. A union of masks
        # would incorrectly exclude localizations belonging to different settings.
        measured = measure_study(manifest, sweep.result_at(i), source, grids,
            OccupancySettings(radius_nm=radius_nm, uncertainty_margin=margin, diagnostic_origami=0),
            mappings, progress, cancelled)
        for analog in sorted(set(analog_thresholds)):
            values = site_rows(measured, threshold=analog, margin=margin)
            metrics = error_metrics([r['measured'] for r in values], [r['target'] for r in values])
            off = [r['measured'] for r in values if r['target'] == 0 and np.isfinite(r['measured'])]
            row = dict(barcode_threshold=float(threshold), analog_threshold=int(analog),
                **metrics, particles=int(sweep.counts[i].sum()),
                valid_observations=sum(r['valid'] for r in values),
                observed_classes=len({r['code'] for r in values if r['particles'] > 0}),
                expected_classes=len(measured.designs), scored_sites=metrics['n'],
                total_sites=40*len(measured.designs), off_signal=float(np.mean(off)) if off else np.nan,
                radius_nm=radius_nm, uncertainty_margin=margin)
            rows.append(row)
            details[len(rows)-1] = [(float(threshold),int(analog),*(r[k] for k in detail_fields[2:])) for r in values]
    # Also compare only the SAME design/site cohort across all grid cells.
    common = np.isfinite(details['measured']).all(axis=0)
    for index, row in enumerate(rows):
        subset = details[index, common]
        metrics = error_metrics(subset['measured'], subset['target'])
        row.update(common_sites=metrics['n'], common_rmse=metrics['rmse'])
    return rows, details.reshape(-1)
