"""Numerical ADC characterization of barcode-assigned, pooled preparations.

Targets describe the assigned population, not independently known identities.
All errors include assembly, imaging, alignment and decoding effects.
"""
from dataclasses import dataclass, field
import csv
import json
from pathlib import Path
import re

import numpy as np


SITE_IDS = tuple(f'H{r:02d}-{c:02d}' for r in range(1, 16, 2) for c in range(6, 1, -1))
FAMILIES = ('full', 'checkerboard', 'sparse', 'isolated', 'empty')
INTERPRETATION = ('Targets are conditional on assigned barcodes. Apparent OFF-site signal combines '
    'assembly, spatial readout and barcode errors; it is not an independently measured barcode error rate. '
    'Preparation differences include both independent folding and barcode-dependent effects. '
    'Sampling intervals condition on the saved assignments and accepted particles.')


@dataclass
class ADCStudy:
    designs: dict
    populations: dict
    metadata: dict = field(default_factory=dict)
    sampling: list = field(default_factory=list)
    sensitivity: list = field(default_factory=list)
    sensitivity_sites: list | np.ndarray = field(default_factory=list)
    calibration: dict = field(default_factory=dict)


def parse_manifest(document):
    """Read physical targets, including implicit OFF sites, from storage export."""
    if not isinstance(document, dict) or not document.get('runs'):
        raise ValueError('Load the sweep storage_manifest.json containing runs and selection_panels.')
    designs = {}
    for run in document['runs']:
        name, code = str(run.get('run_name', '')), str(run.get('barcode', ''))
        if len(code) != 8 or set(code) - {'0', '1'} or code in designs:
            raise ValueError(f'{name}: expected a unique, eight-bit barcode with leading zeros preserved.')
        match = re.fullmatch(r'(?:copy([12])_)?(.+)', name)
        if not match:
            raise ValueError('Every run needs a name.')
        preparation, condition = int(match[1] or 0), match[2]
        if condition == 'empty': family = 'empty'
        elif re.fullmatch(r'isolated_\d+', condition): family = 'isolated'
        elif 'skip1_' in condition: family = 'checkerboard'
        elif 'skip2_' in condition: family = 'sparse'
        elif condition.endswith('full'): family = 'full'
        else: raise ValueError(f'Unrecognized ADC condition: {name}')
        panels = [p for p in run.get('selection_panels', []) if p.get('label') == 'U-Apt R1']
        if len(panels) != 1:
            raise ValueError(f'{name}: expected one U-Apt R1 selection panel.')
        panel = panels[0]
        fractions = panel.get('site_fractions', {})
        selected = set(panel.get('selected_names', []))
        for site in SITE_IDS:
            key = f'U-Apt_{site}_R1'
            if key in selected and key not in fractions:
                raise ValueError(f'{name}: selected site {site} has no programmed fraction.')
        target = np.array([fractions.get(f'U-Apt_{s}_R1', 0.) for s in SITE_IDS], float)
        if not np.isfinite(target).all() or np.any((target < 0) | (target > 1)):
            raise ValueError(f'{name}: fractions must be finite and within 0–1.')
        nonzero = target[target > 0]
        if family == 'empty' and len(nonzero):
            raise ValueError(f'{name}: empty control contains active analog positions.')
        if family == 'isolated' and (len(nonzero) != 1 or nonzero[0] != 1):
            raise ValueError(f'{name}: isolated control must have exactly one fully ON position.')
        if family == 'full' and len(nonzero) != 40:
            raise ValueError(f'{name}: full pattern must program all 40 positions.')
        if len(np.unique(nonzero)) > 1:
            raise ValueError(f'{name}: sweep expects a uniform fraction on its selected positions.')
        designs[code] = dict(code=code, name=name, condition=condition, family=family,
            preparation=preparation, fraction=float(nonzero[0]) if len(nonzero) else 0.,
            selected_sites=int(len(nonzero)), targets=target,
            destination_plate=run.get('destination_plate_name', ''),
            destination_wells=run.get('destination_wells', []),
            pitch_x_nm=float(panel.get('spacing_x_nm', 9.9)),
            pitch_y_nm=float(panel.get('spacing_y_nm', 5.1)))
    return designs


def site_states(population, threshold=None, margin=0):
    if threshold is None:
        return np.asarray(population['states'], np.int8)
    if not np.isfinite(threshold) or threshold < 1 or int(threshold) != threshold:
        raise ValueError('Analog ON threshold must be a positive integer.')
    if not np.isfinite(margin) or margin < 0 or int(margin) != margin:
        raise ValueError('Uncertainty margin must be a nonnegative integer.')
    counts = np.asarray(population['counts'])
    states = (counts >= threshold).astype(np.int8)
    reasons = np.asarray(population['reasons'])
    # A threshold-band exclusion is recomputed; physical/manual exclusions stay.
    invalid = (reasons != '') & (reasons != 'threshold_band')
    if margin:
        invalid |= (counts >= threshold-margin) & (counts < threshold+margin)
    states[invalid] = -1
    return states


def fractions(states):
    states = np.asarray(states)
    if states.ndim != 2 or states.shape[1] != 40 or not np.isin(states, [-1, 0, 1]).all():
        raise ValueError('Expected an origami × 40 matrix of -1 (unknown), 0, or 1.')
    valid = np.sum(states >= 0, axis=0)
    on = np.sum(states == 1, axis=0)
    values = np.divide(on, valid, out=np.full(40, np.nan), where=valid > 0)
    # Wilson intervals remain nonzero at observed 0 and 1; conditional on classification.
    z = 1.959963984540054
    n = np.maximum(valid, 1)
    center = (values + z*z/(2*n)) / (1+z*z/n)
    half = z*np.sqrt(values*(1-values)/n + z*z/(4*n*n)) / (1+z*z/n)
    return values, on, valid, center-half, center+half


def error_metrics(values, targets):
    values, targets = np.asarray(values), np.asarray(targets)
    errors = values[np.isfinite(values) & np.isfinite(targets)] - targets[np.isfinite(values) & np.isfinite(targets)]
    return dict(n=int(len(errors)), bias=float(np.mean(errors)) if len(errors) else np.nan,
        mae=float(np.mean(np.abs(errors))) if len(errors) else np.nan,
        rmse=float(np.sqrt(np.mean(errors**2))) if len(errors) else np.nan)


def site_rows(study, threshold=None, margin=0, calibrated=False):
    rows = []
    for code, design in study.designs.items():
        if calibrated and study.calibration and design['preparation'] != study.calibration['held_out']:
            continue
        p = study.populations.get(code)
        states = site_states(p, threshold, margin) if p is not None else np.empty((0, 40), np.int8)
        measured, on, valid, low, high = fractions(states)
        corrected = study.calibration.get('predictions', {}).get(code, np.full(40, np.nan))
        for j, site in enumerate(SITE_IDS):
            value = corrected[j] if calibrated else measured[j]
            rows.append(dict(code=code, run=design['name'], condition=design['condition'],
                family=design['family'], preparation=design['preparation'], fraction=design['fraction'],
                site=site, site_index=j, target=float(design['targets'][j]), measured=float(value),
                raw_occupancy=float(measured[j]), error=float(value-design['targets'][j]),
                on=int(on[j]), valid=int(valid[j]), uncertain=int(len(states)-valid[j]),
                particles=len(states), interval_low=float(low[j]), interval_high=float(high[j]),
                interval_kind='raw occupancy Wilson 95%; conditional on assignment',
                mode='held-out calibrated' if calibrated else 'raw'))
    return rows


def selected_rows(rows, family='All', preparation='All', fraction='All'):
    return [r for r in rows if (family == 'All' or r['family'] == family)
        and (str(preparation) == 'All' or r['preparation'] == int(preparation))
        and (str(fraction) == 'All' or np.isclose(r['fraction'], float(fraction)))]


def fit_calibration(study, held_out=2, training_family='full'):
    """Per-position linear inverse, fitted ONLY on other preparations.

    Equal weight per observed preparation/site, not per localization. Predictions
    are intentionally not clipped or rescaled; extrapolation is exported.
    """
    if held_out not in (0, 1, 2) or training_family not in FAMILIES + ('All',):
        raise ValueError('Choose a held-out preparation (0, 1, 2) and a training family.')
    summaries = {code: fractions(p['states'])[0] for code, p in study.populations.items()}
    training = [c for c, d in study.designs.items() if d['preparation'] != held_out
                and (training_family == 'All' or d['family'] == training_family) and c in summaries]
    validation = [c for c, d in study.designs.items() if d['preparation'] == held_out]
    if not training or not validation:
        raise ValueError('Calibration needs observed training classes and a separate held-out preparation.')
    models = []
    predictions = {code: np.full(40, np.nan) for code in validation}
    for j, site in enumerate(SITE_IDS):
        pairs = [(study.designs[c]['targets'][j], summaries[c][j]) for c in training if np.isfinite(summaries[c][j])]
        model = dict(site=site, slope=np.nan, intercept=np.nan, training_classes=len(pairs),
                     target_min=np.nan, target_max=np.nan, status='insufficient levels')
        if len(pairs) >= 3:
            x, y = np.asarray(pairs).T
            if len(np.unique(x)) >= 3:
                slope, intercept = np.linalg.lstsq(np.column_stack((x, np.ones(len(x)))), y, rcond=None)[0]
                model.update(slope=float(slope), intercept=float(intercept), target_min=float(x.min()), target_max=float(x.max()),
                             status='ok' if slope > 1e-8 else 'nonpositive or flat response')
                if model['status'] == 'ok':
                    for code in validation:
                        if code in summaries:
                            predictions[code][j] = (summaries[code][j]-intercept)/slope
        models.append(model)
    if not any(m['status'] == 'ok' for m in models):
        raise ValueError('No position has three observed training levels and a positive fitted response.')
    return dict(held_out=held_out, training_family=training_family, training_codes=training,
        validation_codes=validation, models=models, predictions=predictions,
        method='per-position least-squares measured = intercept + slope × target; inverse without clipping',
        interpretation='Held-out preparations still use inferred barcode assignments; this is not independent barcode validation.')


def sampling_analysis(study, sizes=(10, 20, 50, 100, 200, 500), repeats=100, seed=0,
                      calibrated=False, progress=lambda text: None, cancelled=lambda: False):
    """Repeated whole-particle subsets, without replacement; fixed cohort per family.

    The count range is capped at the smallest nonempty class in that family.
    Precision is the RMS per-site SD across subsets; RMSE includes bias.
    """
    sizes = list(sizes)
    if (not sizes or any(not np.isfinite(n) or int(n) != n or n < 1 for n in sizes)
            or int(repeats) != repeats or repeats < 2 or int(seed) != seed or seed < 0):
        raise ValueError('Use positive integer sample sizes, at least two repeats, and a nonnegative integer seed.')
    if calibrated and not study.calibration:
        raise ValueError('Fit held-out calibration first.')
    rng = np.random.default_rng(seed)
    output = []
    for family in FAMILIES:
        codes = [c for c, d in study.designs.items() if d['family'] == family
                 and c in study.populations and len(study.populations[c]['states']) > 0
                 and (not calibrated or c in study.calibration['predictions'])]
        if not codes: continue
        cap = min(len(study.populations[c]['states']) for c in codes)
        counts = sorted(set(int(n) for n in sizes if n <= cap))
        if not counts or cap < max(sizes): counts = sorted(set(counts + [cap]))
        for n in counts:
            progress(f'Sampling {family}: {n} particles/class, {len(codes)} fixed classes')
            repeat_squared = [[] for _ in range(repeats)]
            precision, biases, observed = [], [], 0
            for code in codes:
                if cancelled(): raise InterruptedError('ADC sampling cancelled.')
                states = study.populations[code]['states']
                target = study.designs[code]['targets']
                estimates = np.full((repeats, 40), np.nan)
                for k in range(repeats):
                    if k % 20 == 0 and cancelled(): raise InterruptedError('ADC sampling cancelled.')
                    estimates[k] = fractions(states[rng.choice(len(states), n, replace=False)])[0]
                if calibrated:
                    slope = np.array([m['slope'] if m['status']=='ok' else np.nan for m in study.calibration['models']])
                    intercept = np.array([m['intercept'] for m in study.calibration['models']])
                    estimates = (estimates-intercept)/slope
                # Fix the scored site cohort across repeats, avoiding changing denominators.
                keep = np.isfinite(estimates).all(axis=0)
                errors = estimates[:, keep]-target[keep]
                for k in range(repeats): repeat_squared[k].extend((errors[k]**2).tolist())
                precision.extend(np.var(estimates[:, keep], axis=0, ddof=1).tolist())
                biases.extend(np.mean(errors, axis=0).tolist())
                observed += int(keep.sum())
            scores = np.array([np.sqrt(np.mean(v)) if v else np.nan for v in repeat_squared])
            finite = scores[np.isfinite(scores)]
            output.append(dict(family=family, n=n, classes=len(codes), scored_sites=observed,
                total_sites=40*len(codes), codes=';'.join(codes), repeats=int(repeats), seed=int(seed),
                rmse=float(finite.mean()) if len(finite) else np.nan,
                rmse_low=float(np.quantile(finite, .025)) if len(finite) else np.nan,
                rmse_high=float(np.quantile(finite, .975)) if len(finite) else np.nan,
                precision=float(np.sqrt(np.mean(precision))) if precision else np.nan,
                bias=float(np.mean(biases)) if biases else np.nan,
                mode='held-out calibrated' if calibrated else 'raw',
                method='without replacement; fixed class cohort; sites valid in every repeat',
                interval_kind='2.5–97.5 percentiles across subsets; conditional on saved finite dataset'))
    return output


def finite_json(value):
    if isinstance(value, np.ndarray): return finite_json(value.tolist())
    if isinstance(value, dict): return {str(k): finite_json(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)): return [finite_json(v) for v in value]
    if isinstance(value, np.generic): return finite_json(value.item())
    if isinstance(value, bytes): return value.decode('utf-8')
    if isinstance(value, float) and not np.isfinite(value): return None
    return value


def write_csv(path, rows, fields=None):
    structured = isinstance(rows, np.ndarray) and rows.dtype.names is not None
    fields = fields or (list(rows.dtype.names) if structured else list(rows[0]) if len(rows) else [])
    with Path(path).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            if structured: row = {key: row[key] for key in fields}
            writer.writerow(finite_json(row))


def plot_tables(study, view=None):
    """Exact displayed group summaries, alongside the complete per-site export."""
    view = view or {}
    rows = site_rows(study, calibrated=view.get('mode', 'raw') != 'raw')
    selected = selected_rows(rows, view.get('family', 'All'), view.get('preparation', 'All'), view.get('fraction', 'All'))
    if view.get('site', 'All') != 'All': selected = [r for r in selected if r['site'] == view['site']]
    transfer, spatial, density, isolated = [], [], [], []
    for family in FAMILIES:
        for prep in range(3):
            group = [r for r in selected if r['family'] == family and r['preparation'] == prep]
            for target in sorted({r['target'] for r in group}):
                values = [r['measured'] for r in group if r['target'] == target]
                metric = error_metrics(values, np.full(len(values), target))
                transfer.append(dict(family=family, preparation=prep, target=target,
                    measured=target+metric['bias'], **metric))
            if group:
                active = [r for r in group if r['target'] > 0]
                off = [r['measured'] for r in group if r['target'] == 0 and np.isfinite(r['measured'])]
                density.append(dict(family=family, preparation=prep,
                    active_rmse=error_metrics([r['measured'] for r in active], [r['target'] for r in active])['rmse'],
                    active_observed_sites=sum(np.isfinite(r['measured']) for r in active),
                    off_signal=float(np.mean(off)) if off else np.nan, off_observed_sites=len(off)))
    for site in SITE_IDS:
        group = [r for r in selected if r['site'] == site]
        metric = error_metrics([r['measured'] for r in group], [r['target'] for r in group])
        spatial.append(dict(site=site, mean_error=metric['bias'], observed_design_sites=metric['n'],
            valid_particle_observations=sum(r['valid'] for r in group), selected_designs=len(group)))
    isolated_rows = selected_rows(rows, 'isolated', view.get('preparation', 'All'))
    for source in SITE_IDS:
        codes = {r['code'] for r in isolated_rows if r['site'] == source and r['target'] == 1}
        for destination in SITE_IDS:
            group = [r for r in isolated_rows if r['code'] in codes and r['site'] == destination]
            values = [r['measured'] for r in group if np.isfinite(r['measured'])]
            isolated.append(dict(intended_site=source, measured_site=destination,
                measured=float(np.mean(values)) if values else np.nan, observed_classes=len(values),
                valid_particle_observations=sum(r['valid'] for r in group)))
    return dict(input_output=transfer, spatial_error=spatial, pattern_density=density, isolated_response=isolated)


def export_study(study, directory, figures=None, view=None, progress=lambda text: None):
    """Write numerical data, unmodified manifest, settings, and vector figures."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    raw = site_rows(study)
    write_csv(directory/'sites_raw.csv', raw)
    table_fields = dict(input_output=['family','preparation','target','measured','n','bias','mae','rmse'],
        spatial_error=['site','mean_error','observed_design_sites','valid_particle_observations','selected_designs'],
        pattern_density=['family','preparation','active_rmse','active_observed_sites','off_signal','off_observed_sites'],
        isolated_response=['intended_site','measured_site','measured','observed_classes','valid_particle_observations'])
    for name, rows in plot_tables(study, view).items():
        write_csv(directory/f'plotted_{name}.csv', rows, table_fields[name])
    write_csv(directory/'sampling.csv', study.sampling, fields=None if study.sampling else ['family','n','rmse','precision'])
    write_csv(directory/'threshold_sensitivity.csv', study.sensitivity,
              fields=None if study.sensitivity else ['barcode_threshold','analog_threshold','rmse'])
    write_csv(directory/'threshold_sensitivity_sites.csv', study.sensitivity_sites,
              fields=None if len(study.sensitivity_sites) else ['barcode_threshold','analog_threshold','code','site','measured','valid'])
    if study.calibration:
        write_csv(directory/'sites_calibrated.csv', site_rows(study, calibrated=True))
        write_csv(directory/'calibration_models.csv', study.calibration['models'])
    arrays = {}
    for code, p in study.populations.items():
        for key in ('counts', 'states', 'reasons', 'candidate_ids'):
            arrays[f'{code}_{key}'] = np.asarray(p[key])
    np.savez_compressed(directory/'particles.npz', **arrays)
    report = dict(format='paint-adc-characterization-v1', site_ids=SITE_IDS,
        interpretation=INTERPRETATION, designs=study.designs, metadata=study.metadata,
        calibration=study.calibration, view=view or {}, sampling=study.sampling,
        sensitivity=study.sensitivity, missing_classes=[c for c in study.designs
            if c not in study.populations or not len(study.populations[c]['states'])],
        error_units='fraction; multiply by 100 for percentage points',
        aggregation='equal weight per observed design/site; missing values excluded and coverage reported')
    (directory/'settings.json').write_text(json.dumps(finite_json(report), indent=2, allow_nan=False), encoding='utf-8')
    if 'manifest' in study.metadata:
        (directory/'storage_manifest.json').write_text(json.dumps(study.metadata['manifest'], indent=2), encoding='utf-8')
    for name, figure in (figures or {}).items():
        progress(f'Exporting {name}')
        for suffix in ('pdf', 'svg', 'png'):
            figure.savefig(directory/f'{name}.{suffix}', dpi=200, bbox_inches='tight')
    return directory
