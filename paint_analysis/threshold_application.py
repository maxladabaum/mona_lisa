"""Promote a sweep row to a complete, inspectable classification."""
from copy import copy

import numpy as np

from origami_analysis import digital_group_template_evidence
from threshold_sweep import STATUS, check_cancel, threshold_text


def prepare_classification(sweep, row, results, progress=lambda text: None, cancelled=lambda: False):
    """Reuse full crops/poses, updating decisions and diagnostics without refitting."""
    if set(results) != set(sweep.names):
        raise ValueError('The analysis templates have changed. Run a new sweep before applying it.')
    n = len(sweep.candidate_ids)
    states = sweep.states(row)
    threshold = float(sweep.thresholds[row])
    first = sweep.results[sweep.names[0]]['params']
    alignment = np.asarray(first.get('classification_lookup_eligible', first.get('_alignment_accepted_mask')), bool)
    valid = np.isfinite(sweep.evidence).all(axis=1) & (sweep.evidence >= 0).all(axis=1) & np.isfinite(sweep.prominence).all(axis=1)
    prepared = {}
    exact = np.zeros((n, len(sweep.names)), bool)
    passing = np.zeros_like(exact)
    dispositions = tuple(f'classified as {sweep.names[a]}' if a >= 0 else
        {4: 'excluded: alignment rejected at Step 2', 5: 'suppressed duplicate of a stronger nearby fit',
         6: 'tile halo only'}.get(int(s), 'unclassified: ' + STATUS[s].lower())
        for a, s in zip(sweep.assignments[row], sweep.statuses[row]))
    probability = None
    logical_by_order = {}
    for t, name in enumerate(sweep.names):
        check_cancel(cancelled)
        progress(f'Updating classification diagnostics: {t+1}/{len(sweep.names)} templates')
        entry = results[name]
        picks = entry['picks']
        if (len(getattr(picks, 'regions', ())) != n or len(getattr(picks, 'aligned_regions', ())) != n
                or not np.array_equal(getattr(picks, 'candidate_indices', np.arange(n)), sweep.candidate_ids)
                or not np.array_equal(picks.rectangle_corners_nm, sweep.results[name]['picks'].rectangle_corners_nm, equal_nan=True)):
            raise ValueError('The full saved candidates do not match this sweep. Load its completed analysis and run a new sweep.')
        params = {key: value for key, value in entry['params'].items() if not key.startswith('classification_')}
        saved = sweep.results[name]['params']
        model = params['logical_model']
        ids = tuple(map(str, model['bit_ids']))
        order = [sweep.bit_ids.index(bit) for bit in ids]
        active = np.asarray(model['active_bits'], bool)
        saved_model = saved['logical_model']
        if (ids != tuple(map(str, saved_model['bit_ids'])) or
                not np.array_equal(active, saved_model['active_bits'])):
            raise ValueError(f'{name}: the barcode definition has changed. Run a new sweep.')
        groups = model.get('bit_physical_cells', model.get('bit_cells'))
        posterior, log_bayes, logical, correlation = digital_group_template_evidence(
            np.where(valid[:, None], sweep.evidence[:, order], 0), active, groups,
            minimum_support_per_position=threshold, minimum_group_prominence=sweep.minimum_prominence)
        if probability is None:
            probability = logical[:, np.argsort(order)].copy()
            probability[~valid] = np.nan
        logical = logical_by_order.setdefault(ids, logical)
        expected = active[[ids.index(bit) for bit in sweep.bit_ids]]
        exact[:, t] = np.all(states == expected, axis=1) & valid & alignment
        qc = np.asarray(saved['classification_qc_eligible'], bool)
        passing[:, t] = exact[:, t] & qc
        bright = np.mean(logical[:, active], axis=1) if active.any() else np.ones(n)
        empty = np.mean(1-logical[:, ~active], axis=1) if (~active).any() else np.ones(n)
        params.update(min_site_localizations=threshold, min_site_evidence=sweep.minimum_prominence,
            digital_pixel_ids=sweep.bit_ids, digital_group_localization_evidence=sweep.evidence,
            digital_group_prominences=sweep.prominence, digital_pixel_probabilities=probability,
            classification_method='exact digital ON/OFF lookup (applied threshold sweep)',
            classification_evidence_model='direct digital groups', classification_observed_digital_states=states,
            classification_expected_digital_states=expected, classification_exact_digital_match=exact[:, t],
            classification_lookup_eligible=alignment, classification_qc_eligible=qc,
            classification_dispositions=dispositions, classification_scores=np.where(exact[:, t], 0., -np.inf),
            classification_logical_bit_ids=ids, classification_active_logical_bits=active,
            classification_logical_bit_probabilities=logical, classification_monte_carlo_posterior=posterior,
            classification_monte_carlo_log_bayes_factor=log_bayes, classification_cell_agreement=log_bayes,
            classification_lattice_precision=bright, classification_bright_cell_probability=bright,
            classification_empty_cell_fraction=empty, classification_cell_pattern_correlation=correlation,
            classification_crop_retained_fraction=getattr(picks, 'crop_retained_fractions', np.ones(n)))
        updated = copy(picks)
        updated.accepted_mask = sweep.assignments[row] == t
        prepared[name] = dict(picks=updated, params=params)
    # Equal-prior evidence is distinct from hard assignments, as in normal classification.
    raw = exact / np.maximum(exact.sum(axis=1, keepdims=True), 1)
    filtered = passing / np.maximum(passing.sum(axis=1, keepdims=True), 1)
    margins = np.where(sweep.assignments[row] >= 0, np.inf, np.nan)
    runners = ('',) * n
    for t, entry in enumerate(prepared.values()):
        entry['params'].update(classification_template_probabilities=filtered[:, t],
            classification_raw_template_probabilities=raw[:, t],
            classification_template_probability_vectors=filtered,
            classification_raw_template_probability_vectors=raw,
            classification_winner_margins=margins, classification_runner_up_templates=runners)
    picks = next(iter(prepared.values()))['picks']
    unclassified = np.flatnonzero(np.isin(sweep.statuses[row], (1, 2, 3, 7)))
    centers = np.asarray([np.median(picks.regions[i], axis=0)[:2] for i in unclassified]).reshape(-1, 2)
    details = [dict(center_nm=center, template_name='', template_attribution='unmatched',
                    failure_reasons=[STATUS[sweep.statuses[row, i]]],
                    theoretical_points_nm=np.empty((0, 2)), candidate_index=int(i),
                    point_count=len(picks.regions[i]), evidence_model='direct digital groups')
               for i, center in zip(unclassified, centers)]
    if hasattr(picks, 'template_points_nm'):
        from paint_analysis_gui import unclassified_theoretical_points
        params = next(iter(prepared.values()))['params']
        for i, detail in zip(unclassified, details):
            check_cancel(cancelled)
            detail['theoretical_points_nm'] = unclassified_theoretical_points(picks, params, i)
    check_cancel(cancelled)
    return dict(results=prepared, counts=dict(zip(sweep.names, map(int, sweep.counts[row]))),
                unclassified_centers=centers, unclassified_details=details, threshold=threshold)


def install_classification(app, prepared):
    """Install on the Tk thread; invalidate every plot derived from old assignments."""
    app.origami_identification_generation += 1
    results = prepared['results']
    for entry in results.values():
        entry['params']['identification_generation'] = app.origami_identification_generation
    app.origami_multi_template_results = results
    if hasattr(app, '_sync_boundary_filter_controls'):
        app._sync_boundary_filter_controls()
    app.origami_multi_template_counts = prepared['counts']
    app.origami_multi_template_unclassified_centers_nm = prepared['unclassified_centers']
    app.origami_multi_template_unclassified_count = len(prepared['unclassified_centers'])
    app.origami_multi_template_unclassified_details = prepared['unclassified_details']
    app.origami_multi_template_overlay_results = {}
    app.origami_multi_template_overlays_building = set()
    app.origami_single_overlay_building = False
    app.origami_result = app.origami_result_render_settings = None
    app.origami_density_cache = app.origami_density_cache_key = None
    app.origami_selected_index = app.origami_selected_match_index = None
    app.origami_last_rendered_plot_option = ''
    app.origami_gallery_current_indices = np.empty(0, int)
    app.origami_gallery_tile_hitboxes = []
    app.origami_gallery_view_limits = app.origami_gallery_home_limits = None
    app.origami_roi_history = []
    app.origami_roi_history_position = -1
    for key in ('origami_review_cache', 'origami_orientation_cache', 'origami_dropout_cache',
                'origami_latest_sweep', '_origami_digital_assignment_display_cache', '_origami_saved_classifications'):
        app.__dict__.pop(key, None)
    app.origami_min_site_localizations.set(prepared['threshold'])
    selected = app.origami_template_result_view.get()
    active = results.get(selected, next(iter(results.values())))
    app.origami_pick_result = active['picks']
    app.origami_identification_params = dict(active['params'])
    app.origami_identification_baseline = app._origami_identification_snapshot()
    app._on_origami_identification_setting_changed()
    app._sync_origami_classification_selector_state()
    app._show_origami_stage('Identify')
    app._on_origami_template_result_selection()
    from paint_analysis_gui import ORIGAMI_TAB
    app.notebook.select(ORIGAMI_TAB)
    app.status.set(f"Applied ON threshold {threshold_text(prepared['threshold'])}: "
                   f"{sum(prepared['counts'].values()):,} assigned. Classification plots use the new calls. "
                   'Save Analysis to keep this classification.')
    boundary = next(iter(results.values()))['params'].get('boundary_settings')
    if boundary and boundary['enabled']:
        params = next(iter(results.values()))['params']
        failed = int(np.count_nonzero(~np.asarray(params['boundary_passed'], bool)))
        limit = (f"{boundary['maximum_count']:g} localizations" if boundary.get('limit_mode') == 'count'
                 else f"{boundary['maximum_percent']:g}%")
        app.status.set(app.status.get() + f' Boundary filter: {failed:,} candidate crops outside tolerance; '
                       f'maximum {limit} outside the padded rectangle.')
    params = next(iter(results.values()))['params']
    corner = params.get('corner_filter_settings', {})
    if corner.get('enabled'):
        failed = int(np.count_nonzero(~np.asarray(params['corner_filter_passed'], bool)))
        app.status.set(app.status.get() + f' Corner support: {failed:,} candidate crops failed; '
                       f"minimum {corner['minimum']} locs per corner within {corner['radius_nm']:g} nm.")
    crop_extra = float(next(iter(results.values()))['params'].get('crop_extra_margin_nm', 0))
    if crop_extra:
        app.status.set(app.status.get() + f' Inspection crops: +{crop_extra:g} nm per side from saved candidate points; poses and barcode measurements unchanged.')
