"""Pool independently thresholded acquisitions without mixing their coordinates."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from threshold_sweep import load_sweep_measurements, original_on_thresholds, sweep_thresholds, threshold_range_spec
from session_cache import TransientArrayCache, track_mapped_array, working_cache_parent
from origami_composite import check_reconstruction_disk_headroom


SOURCE_GAP_NM = 1_000_000.


def source_spec(path, threshold=None):
    path = str(Path(path).expanduser().resolve())
    if threshold is None or str(threshold).strip().lower() == 'saved':
        value = None
    else:
        threshold_range_spec(threshold, threshold)
        value = float(threshold)
    return dict(path=path, threshold=value)


def geometry_signature(params):
    keys = ('rows', 'columns', 'spacing_x_nm', 'spacing_y_nm', 'column_offsets_nm',
            'mirror_all_templates', 'mirror_template_y', 'alignment_template_overlay_points_nm',
            '_reconstruction_grid_nm', '_reconstruction_exclusions_nm', 'logical_model', 'digital_pixel_model')
    return json.dumps({key: params[key] for key in keys if key in params}, sort_keys=True,
                      default=lambda value: np.asarray(value).tolist())


class CombinedAnalysisPool:
    def __init__(self):
        self.loaded = {}
        self.geometry = None

    def combine(self, specs, progress=lambda text: None, grid_builder=None):
        specs = [source_spec(item['path'], item.get('threshold')) for item in specs]
        if not specs:
            raise ValueError('Add at least one completed .paintanalysis file.')
        paths = [item['path'] for item in specs]
        if len(set(paths)) != len(paths):
            raise ValueError('The same analysis file cannot be included twice.')
        sources, signatures = [], []
        for number, path in enumerate(paths, 1):
            if Path(path).suffix != '.paintanalysis':
                raise ValueError('Choose completed .paintanalysis files, not compact reconstruction sessions.')
            stat = Path(path).stat()
            signature = (path, stat.st_size, stat.st_mtime_ns)
            progress(f'Opening reconstruction source {number}/{len(paths)}: {Path(path).name}')
            if signature not in self.loaded:
                self.loaded[signature] = load_sweep_measurements(path, progress, include_source=True, grid_builder=grid_builder)
            sources.append(self.loaded[signature])
            signatures.append(signature)
        prototypes = {}
        for path, source in zip(paths, sources):
            for name, entry in source.origami_multi_template_results.items():
                if name in prototypes and geometry_signature(entry['params']) != geometry_signature(prototypes[name]['params']):
                    raise ValueError(f'{Path(path).name}: {name} has a different barcode definition or alignment geometry. '
                                     'Combined files must use compatible templates and coordinate frames.')
                prototypes.setdefault(name, entry)
        selected, provenance, unclassified = [], [], 0
        for number, (spec, source) in enumerate(zip(specs, sources), 1):
            results = source.origami_multi_template_results
            original = original_on_thresholds(results)
            if spec['threshold'] is None:
                picked = results
                first = next(iter(results.values()))['params']
                eligible = np.asarray(first.get('classification_lookup_eligible', first.get('_alignment_accepted_mask')), bool)
                assigned = np.logical_or.reduce([entry['picks'].accepted_mask for entry in results.values()])
                dispositions = first.get('classification_dispositions', ())
                excluded = np.array(['suppressed duplicate' in str(d) or 'tile halo' in str(d) for d in dispositions])
                if excluded.shape != assigned.shape:
                    excluded = np.zeros_like(assigned)
                unclassified += int(np.count_nonzero(eligible & ~assigned & ~excluded))
            else:
                progress(f'Reclassifying file {number}/{len(sources)} at ON threshold {spec["threshold"]:g}')
                sweep = sweep_thresholds(results, spec['threshold'], spec['threshold'], progress)
                picked = sweep.reusable_result_at(0)
                unclassified += int(np.isin(sweep.statuses[0], (1, 2, 3, 7)).sum())
            selected.append(picked)
            provenance.append(dict(**spec, original_on_thresholds=original,
                applied_on_thresholds=original if spec['threshold'] is None else {name: spec['threshold'] for name in results},
                accepted_counts={name: int(np.count_nonzero(entry['picks'].accepted_mask)) for name, entry in picked.items()}))
        key = tuple(signatures)
        if self.geometry is None or self.geometry[0] != key:
            source, shifts = self.combine_coordinates(paths, sources, progress)
            self.geometry = (key, source, shifts)
        _, coordinates, shifts = self.geometry
        candidate_offset = 0
        fragments = {name: [] for name in prototypes}
        for file_index, (results, shift) in enumerate(zip(selected, shifts)):
            n = len(next(iter(results.values()))['picks'].accepted_mask)
            for name, entry in results.items():
                picks = entry['picks']
                ids = np.flatnonzero(picks.accepted_mask)
                corners = np.asarray(picks.rectangle_corners_nm[ids], float).copy()
                corners[:, :, 0] += shift
                if not np.isfinite(corners).all():
                    raise ValueError(f'{name}: an accepted origami has nonfinite coordinates.')
                fragments[name].append((corners, ids + candidate_offset))
            provenance[file_index]['candidate_offset'] = candidate_offset
            provenance[file_index]['candidate_count'] = n
            candidate_offset += n
        merged = {}
        for name, blocks in fragments.items():
            corners = np.concatenate([block[0] for block in blocks])
            indices = np.concatenate([block[1] for block in blocks])
            params = {key: value for key, value in prototypes[name]['params'].items()
                      if not key.startswith('classification_') and key not in
                      ('digital_group_localization_evidence', 'digital_group_prominences', 'digital_pixel_probabilities',
                       'digital_group_min_site_fiducial_fractions')}
            params['_combined_source_gap_nm'] = SOURCE_GAP_NM
            merged[name] = dict(params=params, picks=SimpleNamespace(rectangle_corners_nm=corners,
                candidate_indices=indices, accepted_mask=np.ones(len(indices), bool)))
        configuration = deepcopy(sources[0].origami_composite_configuration)
        if configuration is not None:
            configuration['analysis_sources'] = provenance
            for source in sources[1:]:
                for name, mapping in (source.origami_composite_configuration or {}).get('mappings', {}).items():
                    configuration['mappings'].setdefault(name, deepcopy(mapping))
        owner = SimpleNamespace(origami_source_points_nm=coordinates, origami_multi_template_results=merged,
            origami_multi_template_counts={name: len(entry['picks'].accepted_mask) for name, entry in merged.items()},
            origami_custom_templates=[], origami_composite_configuration=configuration,
            origami_image_manifest=getattr(sources[0], 'origami_image_manifest', None),
            origami_multi_template_unclassified_count=unclassified, origami_loaded_source_path='Combined completed analyses',
            origami_identification_running=False, origami_identification_baseline=None,
            reconstruction_path=f'{len(sources)} completed analyses', reconstruction_region=None,
            reconstruction_analysis_sources=provenance)
        progress(f'Combined {len(sources)} files: {sum(len(entry["picks"].accepted_mask) for entry in merged.values()):,} accepted origami')
        self.loaded = {signature: self.loaded[signature] for signature in signatures}
        return owner

    @staticmethod
    def combine_coordinates(paths, sources, progress):
        total = sum(len(source.origami_source_points_nm) for source in sources)
        if not total:
            raise ValueError('The selected files contain no localization coordinates.')
        parent = Path(paths[0]).parent / '.analysis-cache'
        parent.mkdir(exist_ok=True)
        scratch = TransientArrayCache(working_cache_parent(parent, total*16))
        check_reconstruction_disk_headroom()
        output = track_mapped_array(np.lib.format.open_memmap(scratch.directory/'combined-coordinates.npy',
            mode='w+', dtype=np.float64, shape=(total, 2)))
        shifts, cursor, right = [], 0, 0.
        for number, owner in enumerate(sources, 1):
            data = owner.origami_source_points_nm
            low, high = np.inf, -np.inf
            for start in range(0, len(data), 100_000):
                progress(f'Checking coordinates: file {number}/{len(sources)}, {min(start+100_000,len(data)):,}/{len(data):,}')
                block = data[start:start+100_000]
                if not np.isfinite(block).all():
                    raise ValueError('Combined analyses require finite localization coordinates.')
                low, high = min(low, float(block[:, 0].min())), max(high, float(block[:, 0].max()))
            seen_poses = set()
            for entry in owner.origami_multi_template_results.values():
                if id(entry['picks'].rectangle_corners_nm) in seen_poses:
                    continue
                seen_poses.add(id(entry['picks'].rectangle_corners_nm))
                x = np.asarray(entry['picks'].rectangle_corners_nm)[:, :, 0]
                x = x[np.isfinite(x)]
                if x.size:
                    low, high = min(low, float(x.min())), max(high, float(x.max()))
            if not np.isfinite([low, high]).all():
                raise ValueError(f'File {number} has no finite source coordinates or candidate poses.')
            shift = right + SOURCE_GAP_NM - low
            shifts.append(shift)
            right = high + shift
            for start in range(0, len(data), 100_000):
                stop = min(start+100_000, len(data))
                check_reconstruction_disk_headroom()
                output[cursor:cursor+stop-start] = data[start:stop]
                output[cursor:cursor+stop-start, 0] += shift
                cursor += stop-start
                progress(f'Preparing isolated acquisition coordinates: {cursor:,}/{total:,}')
        output.flush()
        return output, shifts

    def close(self):
        self.loaded.clear()
        self.geometry = None
