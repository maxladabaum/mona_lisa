"""Six reusable publication/export figures; no GUI dependencies."""
import numpy as np
from matplotlib.figure import Figure

from adc_analysis import SITE_IDS, FAMILIES, site_rows, selected_rows, error_metrics


PLOTS = ('Input–output', 'Sampling', 'Spatial error', 'Isolated response', 'Pattern density', 'Threshold sensitivity')
COLORS = dict(zip(FAMILIES, ('#2471a3', '#d68910', '#148f77', '#884ea0', '#626567')))
MARKERS = ('o', 's', '^')


def _mean(values):
    values = np.asarray(values, float)
    return float(values[np.isfinite(values)].mean()) if np.isfinite(values).any() else np.nan


def _empty(axis, text):
    axis.text(.5, .5, text, ha='center', va='center', wrap=True, transform=axis.transAxes)
    axis.set_axis_off()


def _heat(figure, axis, values, title, *, error=False, maximum=None, minimum=0):
    image = axis.imshow(np.ma.masked_invalid(values), cmap='RdBu_r' if error else 'viridis',
        vmin=-maximum if error else minimum, vmax=maximum, aspect='auto')
    axis.set_title(title)
    axis.set_facecolor('#d8d8d8')
    axis.set_xticks(range(5), [f'C{c:02d}' for c in range(6, 1, -1)])
    axis.set_yticks(range(8), [f'H{r:02d}' for r in range(1, 16, 2)])
    figure.colorbar(image, ax=axis, shrink=.8)
    return image


def draw_plot(study, plot, view=None, figure=None):
    view = view or {}
    figure = figure or Figure(figsize=(11, 6), layout='constrained')
    figure.clear()
    calibrated = view.get('mode', 'raw') != 'raw'
    rows = site_rows(study, calibrated=calibrated)
    selected = selected_rows(rows, view.get('family', 'All'), view.get('preparation', 'All'), view.get('fraction', 'All'))
    position = view.get('site', 'All')
    if position != 'All': selected = [r for r in selected if r['site'] == position]
    if plot == PLOTS[0]: _transfer(figure, selected, calibrated)
    elif plot == PLOTS[1]: _sampling(figure, study, view)
    elif plot == PLOTS[2]: _spatial(figure, selected)
    elif plot == PLOTS[3]: _isolated(figure, rows, view)
    elif plot == PLOTS[4]: _density(figure, selected)
    elif plot == PLOTS[5]: _sensitivity(figure, study)
    else: raise ValueError(f'Unknown ADC plot: {plot}')
    return figure


def _transfer(figure, rows, calibrated):
    axis, residual = figure.subplots(1, 2)
    axis.plot([0, 1], [0, 1], '--', color='.4', label='Ideal')
    residual.axhline(0, color='.4', linestyle='--')
    valid = [r for r in rows if np.isfinite(r['measured'])]
    for family in FAMILIES:
        for prep in range(3):
            group = [r for r in valid if r['family'] == family and r['preparation'] == prep]
            levels = sorted({r['target'] for r in group})
            if not levels: continue
            means = [_mean([r['measured'] for r in group if r['target'] == x]) for x in levels]
            label = f'{family}, prep {prep}'
            axis.plot(levels, means, marker=MARKERS[prep], color=COLORS[family], alpha=.85, label=label)
            residual.plot(levels, 100*(np.asarray(means)-levels), marker=MARKERS[prep], color=COLORS[family])
    # Faint dots expose positional variation without treating positions as replicates.
    axis.scatter([r['target'] for r in valid], [r['measured'] for r in valid], s=5, color='.3', alpha=.1)
    metrics = error_metrics([r['measured'] for r in rows], [r['target'] for r in rows])
    axis.set(xlabel='Programmed ON fraction', ylabel='Calibrated input estimate' if calibrated else 'Measured ON fraction',
        title='Held-out inverse calibration' if calibrated else 'Raw transfer function', xlim=(-.03, 1.03))
    if valid: axis.legend(fontsize=7, ncol=2)
    residual.set(xlabel='Programmed ON fraction', ylabel='Signed error (percentage points)',
        title=f"RMSE {100*metrics['rmse']:.2f} pp · {metrics['n']}/{len(rows)} observed sites")
    figure.suptitle('Lines: mean across selected design/sites in each preparation; dots: individual design/sites')


def _sampling(figure, study, view):
    axes = figure.subplots(1, 3)
    mode = 'raw' if view.get('mode', 'raw') == 'raw' else 'held-out calibrated'
    data = [r for r in study.sampling if r['mode'] == mode and (view.get('family', 'All') in ('All', r['family']))]
    if not data:
        for a in axes: _empty(a, 'Run sampling analysis for this mode.\nWhole origami are sampled without replacement.')
        return
    for family in FAMILIES:
        points = sorted([r for r in data if r['family'] == family], key=lambda r:r['n'])
        if not points: continue
        x = [r['n'] for r in points]
        label = f"{family} ({points[0]['classes']} classes)"
        axes[0].plot(x, [100*r['rmse'] for r in points], 'o-', color=COLORS[family], label=label)
        axes[0].fill_between(x, [100*r['rmse_low'] for r in points], [100*r['rmse_high'] for r in points], color=COLORS[family], alpha=.15)
        axes[1].plot(x, [100*r['precision'] for r in points], 'o-', color=COLORS[family], label=label)
        axes[2].plot(x, [r['scored_sites']/r['total_sites'] for r in points], 'o-', color=COLORS[family])
    for a in axes: a.set_xscale('log'); a.set_xlabel('Distinct origami sampled per assigned class')
    axes[0].set(ylabel='RMSE (percentage points)', title='Accuracy relative to programmed input')
    axes[1].set(ylabel='RMS sampling SD (percentage points)', title='Precision across repeated subsets')
    axes[2].set(ylabel='Fraction of cohort sites scored', title='Sampling coverage', ylim=(0, 1.05))
    axes[0].legend(fontsize=7)
    figure.suptitle('Fixed nonempty class cohort per family; all positions/preparations in the chosen mode\n'
        'Bands: 2.5–97.5% of subsets. Precision tends to zero at the full saved sample; it is not total uncertainty.', fontsize=10)


def _spatial(figure, rows):
    axes = figure.subplots(1, 3)
    errors, coverage, classes = [], [], []
    for site in SITE_IDS:
        group = [r for r in rows if r['site'] == site]
        errors.append(100*_mean([r['error'] for r in group]))
        coverage.append(sum(r['valid'] for r in group) if group else np.nan)
        classes.append(sum(np.isfinite(r['measured']) for r in group) if group else np.nan)
    finite = np.abs(np.asarray(errors)[np.isfinite(errors)])
    maximum = max(1., float(finite.max())) if len(finite) else 1.
    _heat(figure, axes[0], np.asarray(errors).reshape(8, 5), 'Mean signed error (percentage points)', error=True, maximum=maximum)
    _heat(figure, axes[1], np.asarray(coverage).reshape(8, 5), 'Valid particle observations')
    _heat(figure, axes[2], np.asarray(classes).reshape(8, 5), 'Observed design/site values')
    figure.suptitle('Canonical canvas: C06 → C02, H01 → H15; gray = missing; equal weight per design/site')


def _isolated(figure, rows, view):
    matrix_axis, map_axis = figure.subplots(1, 2, gridspec_kw={'width_ratios': [2, 1]})
    rows = selected_rows(rows, 'isolated', view.get('preparation', 'All'))
    by_code = {}
    for r in rows: by_code.setdefault(r['code'], []).append(r)
    buckets = [[[] for _ in SITE_IDS] for _ in SITE_IDS]
    for group in by_code.values():
        active = [r['site_index'] for r in group if r['target'] == 1]
        if len(active) != 1: continue
        for r in group: buckets[active[0]][r['site_index']].append(r['measured'])
    values = np.array([[_mean(v) for v in row] for row in buckets])
    finite = values[np.isfinite(values)]
    low = min(0., float(finite.min())) if len(finite) else 0.
    high = max(1., float(finite.max())) if len(finite) else 1.
    im = matrix_axis.imshow(np.ma.masked_invalid(values), vmin=low, vmax=high, aspect='auto', cmap='viridis')
    matrix_axis.set_facecolor('#d8d8d8')
    matrix_axis.set(xlabel='Measured analog position', ylabel='Intended ON position of assigned class', title='Isolated-site response (click a row)')
    ticks = np.arange(0, 40, 5)
    matrix_axis.set_xticks(ticks, [SITE_IDS[i] for i in ticks], rotation=60)
    matrix_axis.set_yticks(ticks, [SITE_IDS[i] for i in ticks])
    figure.colorbar(im, ax=matrix_axis, shrink=.8, label='Mean measured ON fraction / estimate')
    index = max(0, min(39, int(view.get('isolated_index', 0))))
    matrix_axis.axhline(index, color='#f54269', lw=.8)
    _heat(figure, map_axis, values[index].reshape(8, 5), f'Assigned isolated {SITE_IDS[index]}', maximum=high, minimum=low)
    map_axis.scatter(index % 5, index // 5, facecolors='none', edgecolors='#f54269', s=180)
    figure.suptitle('Combined assembly, imaging and decoding response; not a barcode confusion matrix\n'
        'Uses isolated controls and preparation filter; fraction/family/site filters do not apply.', fontsize=10)


def _density(figure, rows):
    active_axis, off_axis = figure.subplots(1, 2)
    for family_index, family in enumerate(FAMILIES):
        for prep in range(3):
            group = [r for r in rows if r['family'] == family and r['preparation'] == prep]
            active = [r for r in group if r['target'] > 0]
            off = [r for r in group if r['target'] == 0]
            metric = error_metrics([r['measured'] for r in active], [r['target'] for r in active])
            x = family_index+(prep-1)*.12
            active_axis.plot(x, 100*metric['rmse'], marker=MARKERS[prep], color=COLORS[family], linestyle='none')
            off_axis.plot(x, 100*_mean([r['measured'] for r in off]), marker=MARKERS[prep], color=COLORS[family], linestyle='none')
    for a in (active_axis, off_axis): a.set_xticks(range(len(FAMILIES)), FAMILIES, rotation=20)
    active_axis.set(ylabel='RMSE (percentage points)', title='Error at programmed-active sites')
    off_axis.set(ylabel='Mean estimated ON fraction (%)', title='Apparent signal at programmed-OFF sites')
    figure.suptitle('Markers: ○ prep 0, □ prep 1, △ prep 2. Equal weight per design/site.\n'
        'Choose fraction 1 for matched-input comparison with isolated controls; full patterns have no OFF sites.', fontsize=10)


def _sensitivity(figure, study):
    axes = figure.subplots(2, 2)
    if not study.sensitivity:
        for axis in axes.flat: _empty(axis, 'Run the two-threshold analysis.\nRequires saved digital-group evidence for all candidates.')
        return
    data = study.sensitivity
    barcode = sorted({r['barcode_threshold'] for r in data})
    analog = sorted({r['analog_threshold'] for r in data})
    for axis, key, label, scale in zip(axes.flat,
            ('common_rmse', 'particles', 'valid_observations', 'scored_sites'),
            ('Raw RMSE on common design/sites (pp)', 'Retained particles', 'Valid particle/site observations', 'Observed design/site values'),
            (100, 1, 1, 1)):
        values = np.full((len(analog), len(barcode)), np.nan)
        for r in data: values[analog.index(r['analog_threshold']), barcode.index(r['barcode_threshold'])] = scale*r[key]
        im = axis.imshow(np.ma.masked_invalid(values), origin='lower', aspect='auto', cmap='viridis')
        axis.set_facecolor('#d8d8d8')
        axis.set_xticks(range(len(barcode)), [f'{v:g}' for v in barcode], rotation=45)
        axis.set_yticks(range(len(analog)), analog)
        axis.set(xlabel='Barcode ON threshold', ylabel='Analog-site ON threshold', title=label)
        figure.colorbar(im, ax=axis, shrink=.8)
    figure.suptitle(f"Fixed alignment/QC; {data[0]['common_sites']} common sites scored across the grid. "
        'All patterns/preparations; exploratory threshold comparison.', fontsize=10)
