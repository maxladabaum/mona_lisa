"""Reclassify saved digital evidence with frozen alignment and quality gates."""
from copy import copy
import csv
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import json

import numpy as np

from origami_analysis import digital_group_template_evidence


STATUS = ('Assigned', 'Unknown code', 'Ambiguous code', 'QC rejected',
          'Alignment rejected', 'Duplicate excluded', 'Tile halo', 'Invalid measurements')


class SweepCancelled(RuntimeError):
    pass


def check_cancel(cancelled):
    if cancelled():
        raise SweepCancelled('Threshold sweep cancelled.')


def threshold_text(value):
    """Round-trip labels and filenames without integer truncation or .0 suffixes."""
    return np.format_float_positional(float(value), unique=True, trim='-')


def threshold_range_spec(start, stop, step=1):
    """Exact decimal stepping; include the end only when the step reaches it."""
    try:
        values = [Decimal(str(value).strip()) for value in (start, stop, step)]
        if any(not value.is_finite() or value <= 0 or not np.isfinite(float(value))
               or float(value) <= 0 for value in values):
            raise ValueError()
        first, last, spacing = map(Fraction, values)
        if first > last:
            raise ValueError()
    except (InvalidOperation, ValueError, TypeError, OverflowError):
        raise ValueError('Enter finite positive ON thresholds with start ≤ end and a positive step (for example 5–15, step 0.5).') from None
    return first, spacing, (last-first)//spacing + 1


def masked_picks(picks, mask):
    result = copy(picks)
    result.accepted_mask = np.asarray(mask, bool)
    return result


def original_on_thresholds(results):
    """Read saved classification parameters without substituting current controls."""
    thresholds = {}
    for name, entry in results.items():
        try:
            value = float(entry.get('params', {}).get('min_site_localizations'))
        except (TypeError, ValueError):
            value = float('nan')
        thresholds[name] = value if np.isfinite(value) and value >= 0 else None
    return thresholds


def original_threshold_label(results):
    thresholds = original_on_thresholds(results)
    values = sorted({value for value in thresholds.values() if value is not None})
    prefix = 'Original saved ON threshold: '
    if not values:
        return prefix + 'unavailable (not recorded in this analysis).'
    label = prefix + ', '.join(threshold_text(value) for value in values) + ' locs / group position'
    if len(values) > 1:
        label += ' (varies by template)'
    missing = sum(value is None for value in thresholds.values())
    if missing:
        label += f'; unavailable for {missing} template(s)'
    return label


@dataclass
class ThresholdSweep:
    thresholds: np.ndarray
    names: tuple
    bit_ids: tuple
    candidate_ids: np.ndarray
    codes: np.ndarray  # Packed bits: threshold, candidate, byte; never one Python string per observation.
    assignments: np.ndarray
    statuses: np.ndarray
    counts: np.ndarray
    results: dict
    evidence: np.ndarray
    prominence: np.ndarray
    minimum_prominence: float
    source_path: str = ''

    def states(self, row):
        return np.unpackbits(self.codes[row], axis=1, count=len(self.bit_ids)).astype(bool)

    def code(self, row, candidate):
        return ''.join(map(str, np.unpackbits(self.codes[row, candidate], count=len(self.bit_ids))))

    def result_at(self, row):
        """Only replace acceptance/decision metadata; keep shared crops and poses."""
        states = self.states(row)
        probabilities = states.astype(float)
        result = {}
        for index, name in enumerate(self.names):
            entry = self.results[name]
            params = {key: value for key, value in entry['params'].items()
                      if not key.startswith('classification_')}
            params.update(min_site_localizations=float(self.thresholds[row]),
                          digital_pixel_probabilities=probabilities,
                          classification_observed_digital_states=states,
                          classification_method='fixed-alignment ON-threshold sweep')
            result[name] = dict(params=params, picks=masked_picks(entry['picks'], self.assignments[row] == index))
        return result

    def union_results(self):
        return {name: dict(params=entry['params'], picks=masked_picks(entry['picks'],
                            np.any(self.assignments == index, axis=0)))
                for index, (name, entry) in enumerate(self.results.items())}

    def reusable_result_at(self, row):
        """Reconstruction snapshot retaining the gates needed for another threshold."""
        results = self.result_at(row)
        dispositions = tuple(f'classified as {self.names[a]}' if a >= 0 else
            {4: 'excluded: alignment rejected at Step 2', 5: 'suppressed duplicate of a stronger nearby fit',
             6: 'tile halo only'}.get(int(status), 'unclassified: ' + STATUS[status].lower())
            for a, status in zip(self.assignments[row], self.statuses[row]))
        for name, entry in results.items():
            for key in ('classification_lookup_eligible', 'classification_qc_eligible'):
                if key in self.results[name]['params']:
                    entry['params'][key] = self.results[name]['params'][key]
            entry['params']['classification_dispositions'] = dispositions
        return results

    def export(self, directory, cancelled=lambda: False):
        """Stream candidate trajectories and counts without expanding the sweep."""
        from pathlib import Path
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / 'candidate_codes.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['candidate_id', 'on_threshold', 'digital_code', 'assigned_template', 'status'])
            for row, threshold in enumerate(self.thresholds):
                for candidate, identifier in enumerate(self.candidate_ids):
                    if candidate % 1000 == 0:
                        check_cancel(cancelled)
                    assignment = self.assignments[row, candidate]
                    writer.writerow([int(identifier), threshold_text(threshold), self.code(row, candidate),
                                     self.names[assignment] if assignment >= 0 else '',
                                     STATUS[self.statuses[row, candidate]]])
        with (directory / 'type_counts.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['on_threshold', *self.names, *STATUS[1:]])
            for row, threshold in enumerate(self.thresholds):
                check_cancel(cancelled)
                writer.writerow([threshold_text(threshold), *self.counts[row].tolist(),
                                 *np.bincount(self.statuses[row], minlength=len(STATUS))[1:].tolist()])
        (directory / 'sweep.json').write_text(json.dumps(dict(
            format='paint-on-threshold-sweep-v1', thresholds=self.thresholds.tolist(),
            bit_ids=list(self.bit_ids), template_names=list(self.names), source_path=self.source_path,
            minimum_prominence=self.minimum_prominence,
            original_on_thresholds=original_on_thresholds(self.results),
            measurement_source=next(iter(self.results.values()))['params'].get('_threshold_sweep_measurement_origin', 'saved digital-group counts'),
            held_fixed='Saved alignment, schema brightness factors, site radius, QC gates, duplicate and tile-halo exclusions.',
            interpretation='Codes are threshold-dependent observations, not ground-truth identities.'), indent=2) + '\n')


def sweep_thresholds(results, start, stop, progress=lambda text: None, cancelled=lambda: False, *, step=1):
    first_threshold, spacing, threshold_count = threshold_range_spec(start, stop, step)
    if not results:
        raise ValueError('Run Steps 3 and 4, or open a full analysis containing saved digital-group measurements.')
    names = tuple(results)
    first = results[names[0]]
    saved = first['params']
    count = len(first['picks'].accepted_mask)
    bit_ids = tuple(map(str, saved.get('digital_pixel_ids', ())))
    model = saved.get('digital_pixel_model') or saved.get('logical_model')
    if not bit_ids or not isinstance(model, dict):
        raise ValueError('Digital-group measurements are unavailable. Open the full analysis, including unclassified candidates, or run Step 3.')
    if len(set(bit_ids)) != len(bit_ids):
        raise ValueError('Saved digital-group identifiers must be unique.')
    shape = (count, len(bit_ids))
    evidence = np.asarray(saved.get('digital_group_localization_evidence', ()), float)
    prominence = np.asarray(saved.get('digital_group_prominences', ()), float)
    if evidence.shape != shape or prominence.shape != shape:
        raise ValueError('Saved group counts are missing or incomplete. A compact reconstruction cannot recover rejected candidates; open the full analysis.')
    if not count:
        raise ValueError('No saved candidates are available.')
    if threshold_count * count * (5 + (len(bit_ids)+7)//8) > 256 * 1024**2:
        raise ValueError('This range would exceed 256 MiB of sweep results. Use a smaller threshold range.')
    minimum_prominence = float(saved.get('min_site_evidence', 0))
    ids = np.asarray(getattr(first['picks'], 'candidate_indices', np.arange(count)))
    if ids.shape != (count,) or len(np.unique(ids)) != count:
        raise ValueError('Saved candidates need unique identifiers.')
    valid = np.isfinite(evidence).all(axis=1) & (evidence >= 0).all(axis=1) & np.isfinite(prominence).all(axis=1)
    qc = []
    lookup = {}
    alignment = np.asarray(saved.get('classification_lookup_eligible', saved.get('_alignment_accepted_mask', ())), bool)
    if alignment.shape != (count,):
        raise ValueError('Saved alignment eligibility is missing. Run Steps 2–3 again.')
    dispositions = saved.get('classification_dispositions', ())
    duplicate = np.array(['suppressed duplicate' in str(value) for value in dispositions])
    halo = np.array(['tile halo' in str(value) for value in dispositions])
    if duplicate.shape != (count,):
        duplicate = np.zeros(count, bool)
        halo = np.zeros(count, bool)
    for index, name in enumerate(names):
        check_cancel(cancelled)
        progress(f'Checking saved measurements: {index+1}/{len(names)} templates')
        entry, params = results[name], results[name]['params']
        if len(entry['picks'].accepted_mask) != count:
            raise ValueError('Templates do not share the full candidate population. Open the full analysis to sweep rejected and accepted origami together.')
        for key, reference in (('digital_group_localization_evidence', evidence), ('digital_group_prominences', prominence)):
            values = params.get(key)
            if values is not saved.get(key) and not np.array_equal(np.asarray(values), reference, equal_nan=True):
                raise ValueError('Templates use different saved digital measurements. Rerun Steps 2–4 with shared alignment.')
        if (tuple(map(str, params.get('digital_pixel_ids', ()))) != bit_ids
                or float(params.get('min_site_evidence', 0)) != minimum_prominence
                or not np.array_equal(entry['picks'].rectangle_corners_nm, first['picks'].rectangle_corners_nm, equal_nan=True)
                or not np.array_equal(getattr(entry['picks'], 'candidate_indices', np.arange(count)), ids)):
            raise ValueError('Templates do not share candidate identities, alignment, or group settings.')
        eligible = np.asarray(params.get('classification_qc_eligible', ()), bool)
        if eligible.shape != (count,):
            raise ValueError('Saved QC eligibility is missing. Run Step 4 before sweeping the ON threshold.')
        other_alignment = np.asarray(params.get('classification_lookup_eligible', params.get('_alignment_accepted_mask', ())), bool)
        if not np.array_equal(alignment, other_alignment):
            raise ValueError('Templates use different alignment eligibility.')
        qc.append(eligible)
        logical = params.get('logical_model') or {}
        template_ids = tuple(map(str, logical.get('bit_ids', ())))
        active = np.asarray(logical.get('active_bits', ()), bool)
        if set(template_ids) != set(bit_ids) or len(template_ids) != len(bit_ids) or active.shape != (len(bit_ids),):
            raise ValueError(f'{name}: incompatible digital-bit definition.')
        expected = active[[template_ids.index(bit) for bit in bit_ids]]
        key = np.packbits(expected).tobytes()
        lookup.setdefault(key, []).append(index)
    qc = np.asarray(qc)
    any_qc = np.any(qc, axis=0)
    model_ids = tuple(map(str, model['bit_ids']))
    groups = model.get('bit_physical_cells', model.get('bit_cells'))
    groups = [groups[model_ids.index(bit)] for bit in bit_ids]
    thresholds = np.fromiter((float(first_threshold + index*spacing) for index in range(threshold_count)),
                             dtype=np.float64, count=threshold_count)
    if np.any(np.diff(thresholds) <= 0):
        raise ValueError('Step is too small to distinguish thresholds at this magnitude. Increase the step.')
    codes = np.empty((threshold_count, count, (len(bit_ids)+7)//8), np.uint8)
    assignments = np.full((threshold_count, count), -1, np.int32)
    statuses = np.full((threshold_count, count), 1, np.uint8)
    counts = np.zeros((threshold_count, len(names)), np.int64)
    for row, threshold in enumerate(thresholds):
        check_cancel(cancelled)
        progress(f'Evaluating ON threshold {threshold_text(threshold)}: {row+1}/{threshold_count}')
        # Recompute probabilities, which were already threshold-gated in the saved
        # analysis. Reusing those would prevent a lower threshold turning bits ON.
        probabilities = np.zeros(shape)
        probabilities[valid] = digital_group_template_evidence(evidence[valid], np.zeros(len(bit_ids), bool), groups,
            minimum_support_per_position=float(threshold), minimum_group_prominence=minimum_prominence)[2]
        states = (probabilities >= .5) & (evidence >= threshold) & (prominence >= minimum_prominence)
        codes[row] = np.packbits(states, axis=1)
        for candidate, packed in enumerate(codes[row]):
            if candidate % 4096 == 0:
                check_cancel(cancelled)
            options = lookup.get(packed.tobytes(), ())
            passing = [index for index in options if qc[index, candidate]]
            status = 0 if len(passing) == 1 else 2 if len(passing) > 1 else 3 if options else 1
            if not any_qc[candidate]: status = 3
            if not valid[candidate]: status = 7
            if not alignment[candidate]: status = 4
            if duplicate[candidate]: status = 5
            if halo[candidate]: status = 6
            statuses[row, candidate] = status
            if status == 0:
                assignments[row, candidate] = passing[0]
        counts[row] = np.bincount(assignments[row][assignments[row] >= 0], minlength=len(names))
    return ThresholdSweep(thresholds, names, bit_ids, ids.copy(), codes, assignments, statuses,
                          counts, dict(results), evidence, prominence, minimum_prominence)


def load_sweep_measurements(path, progress=lambda text: None, cancelled=lambda: False, *, include_source=False, grid_builder=None):
    """Load all candidate poses and group counts, without crops or localization tables.

    The normal reconstruction reader keeps only accepted poses. A sweep needs
    rejected candidates as well, but not the expensive detection intermediates.
    """
    from types import SimpleNamespace
    from reconstruction_analysis import ReconstructionArchive
    with ReconstructionArchive(path, progress) as reader:
        root = reader.fields(reader.root)
        if 'state' not in root:
            raise ValueError('Open the completed .paintanalysis file to sweep all saved candidates.')
        state = reader.fields(root['state'])
        if 'origami_multi_template_results' not in state:
            raise ValueError('This completed analysis has no saved barcode classifications.')
        refs = reader.fields(state['origami_multi_template_results'])
        results = {}
        for number, (name, ref) in enumerate(refs.items(), 1):
            check_cancel(cancelled)
            progress(f'Loading digital measurements: {number}/{len(refs)} templates')
            fields = reader.fields(ref)
            params = reader.params(fields['params'])
            stored = reader.fields(fields['params'])
            for key in ('digital_pixel_ids', 'digital_group_localization_evidence', 'digital_group_prominences',
                        'min_site_evidence', 'min_site_localizations', 'site_mask_radius_nm', 'classification_lookup_eligible',
                        '_alignment_accepted_mask', 'classification_qc_eligible', 'classification_dispositions'):
                if key in stored:
                    # Shared-candidate classification writes the same disposition
                    # for every template. Avoid hundreds of copies of its strings.
                    if key == 'classification_dispositions' and results:
                        params[key] = next(iter(results.values()))['params'].get(key, ())
                    else:
                        params[key] = reader.decode(stored[key])
            for key in ('logical_model', 'digital_pixel_model'):
                if key in stored and stored[key] is not None:
                    model = reader.fields(stored[key])
                    params[key] = {field: reader.decode(model[field]) for field in
                        ('bit_ids', 'active_bits', 'physical_shape', 'bit_cells', 'bit_physical_cells',
                         'bit_brightness_factors', 'alignment_cells', 'column_offsets_nm') if field in model}
            picks = reader.fields(fields['picks'])
            values = {key: reader.decode(picks[key]) for key in ('accepted_mask', 'rectangle_corners_nm')}
            if 'candidate_indices' in picks:
                values['candidate_indices'] = reader.decode(picks['candidate_indices'])
            for key in ('orientation_ambiguous', 'orientation_flipped', 'rectangle_confidence', 'rectangle_fit_rms_nm'):
                if key in picks:
                    values[key] = reader.decode(picks[key])
            entry = dict(params=params, picks=SimpleNamespace(**values))
            model = params.get('digital_pixel_model') or params.get('logical_model')
            if model and 'digital_group_localization_evidence' not in params:
                if grid_builder is None or 'aligned_regions' not in picks or 'site_mask_radius_nm' not in params:
                    raise ValueError('This older analysis has no saved group counts. Recovery needs aligned crops, '
                                     'the digital-group schema, and the saved site radius; open it through Open completed analysis.')
                previous = next(iter(results.values()), None)
                if previous is not None:
                    old = previous['params']
                    old_model = old.get('digital_pixel_model') or old.get('logical_model')
                    # active_bits may differ between templates; compare only
                    # the measurement schema, accepting lists/tuples/NumPy arrays.
                    fields_to_match = ('bit_ids', 'bit_physical_cells', 'bit_cells', 'bit_brightness_factors', 'physical_shape')
                    def schema(model):
                        return json.dumps({key: model.get(key) for key in fields_to_match},
                                          sort_keys=True, default=lambda value: np.asarray(value).tolist())
                    if (not np.array_equal(previous['picks'].rectangle_corners_nm, values['rectangle_corners_nm'], equal_nan=True)
                            or old.get('site_mask_radius_nm') != params['site_mask_radius_nm']
                            or schema(old_model) != schema(model)):
                        raise ValueError('Older templates do not share the same saved alignment/group measurements.')
                    evidence = old['digital_group_localization_evidence']
                else:
                    from origami_analysis import direct_digital_group_localization_evidence
                    regions = reader.items(picks['aligned_regions'])
                    if len(regions) != len(values['accepted_mask']):
                        raise ValueError('Saved aligned crops do not cover every candidate.')
                    grid = grid_builder(params)
                    evidence = np.empty((len(regions), len(model['bit_ids'])))
                    for begin in range(0, len(regions), 128):
                        check_cancel(cancelled)
                        stop = min(begin+128, len(regions))
                        progress(f'Recovering group counts from saved aligned crops: {stop}/{len(regions)}')
                        block = regions[begin:stop]
                        crops = [reader.decode(ref) for ref in block]
                        evidence[begin:stop] = direct_digital_group_localization_evidence(crops, grid,
                            model.get('bit_physical_cells', model.get('bit_cells')),
                            assignment_radius_nm=float(params['site_mask_radius_nm']),
                            brightness_factors=model.get('bit_brightness_factors'))
                        del crops
                        for ref in block:
                            if isinstance(ref, dict): reader.cache.pop(ref['ref'], None)
                params['_threshold_sweep_measurement_origin'] = 'recounted from saved aligned crops without refitting'
                params['digital_group_localization_evidence'] = evidence
                params['digital_pixel_ids'] = tuple(model['bit_ids'])
            if model and 'digital_group_localization_evidence' in params:
                params.setdefault('digital_pixel_ids', tuple(model['bit_ids']))
            if model and 'digital_group_prominences' not in params and 'digital_group_localization_evidence' in params:
                raw = digital_group_template_evidence(params['digital_group_localization_evidence'],
                    np.zeros(len(model['bit_ids']), bool), model.get('bit_physical_cells', model.get('bit_cells')))[2]
                params['digital_group_prominences'] = np.maximum(0, 2*raw-1)
            results[name] = entry
        if include_source:
            check_cancel(cancelled)
            if 'origami_source_points_nm' not in state:
                raise ValueError('The completed analysis lacks the source coordinates needed for image reconstruction.')
            progress('Opening saved reconstruction coordinates…')
            from reconstruction_analysis import _owner
            return _owner(path, reader.decode(state['origami_source_points_nm']), results,
                reader.value(state, 'origami_composite_configuration'),
                reader.value(state, 'origami_multi_template_unclassified_count', 0),
                reader.value(state, 'origami_loaded_source_path', path), reader.value(state, 'origami_image_manifest'))
        return results
