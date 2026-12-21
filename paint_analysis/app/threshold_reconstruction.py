"""Bounded reconstruction cache for a frozen digital-threshold experiment."""
from dataclasses import asdict
import json
import csv
from pathlib import Path
import shutil
import tempfile
import threading

import numpy as np
from scipy.spatial import cKDTree

from origami_composite import (_reconstruction_source, reconstruct_composite,
                              reconstruction_mapping_issues, check_reconstruction_disk_headroom, _progress_heartbeat)
from fiducial_normalization import fiducial_definition, prepare_fiducial_references
from threshold_sweep import check_cancel, threshold_text
from reconstruction_neighborhoods import ReconstructionNeighborhoods


class SweepReconstruction:
    def __init__(self, sweep, source, settings, mappings, manifest, grids, exclusions, fwhm=None):
        self.sweep, self.original_source = sweep, source
        self.settings, self.mappings, self.manifest = settings, mappings, manifest
        self.grids, self.exclusions = grids, exclusions
        self.index = None
        self.neighborhoods = None
        self.storage = tempfile.TemporaryDirectory(prefix='paint-threshold-images-')
        self.images = {}
        self.errors = {}
        self.fwhm = fwhm
        self.reference = None
        self.reference_error = None
        self.metrics = {}
        self.score_errors = {}
        self.comparisons = {}
        self.error_maps = {}
        self.reference_path = None
        self.error_max = 0.
        self.display_densities = {}
        self.display_percentile = 99.
        self.display_error = None

    def display_white_point(self, row=None):
        from display_white_point import white_point
        if row is None:
            row = next(iter(self.display_densities), None)
        if row not in self.display_densities:
            raise ValueError('Build a measured image to set the display white point.')
        density = np.load(self.display_densities[row], mmap_mode='r')
        return white_point(np.max(density, axis=2), self.display_percentile)

    def display_image(self, row=None, *, comparison=False, reference_row=None):
        """Render on demand from float data, so white-point edits never require rebuilding."""
        from display_white_point import normalized_density, render_normalized
        legacy = self.reference_path if row is None else (self.comparisons.get(row, self.images.get(row))
                                                        if comparison else self.images.get(row))
        if self.display_percentile is None or (row is None and self.reference is None) or (row is not None and row not in self.display_densities):
            return np.load(legacy, mmap_mode='r'), None
        from origami_composite import _orient_composite_raster
        from sweep_image_rmse import canonical_raster
        try:
            point = self.display_white_point(row if row is not None else reference_row)
            self.display_error = None
        except ValueError as exc:
            self.display_error = str(exc)
            return np.load(legacy, mmap_mode='r'), None
        if row is None:
            density = _orient_composite_raster(normalized_density(self.reference.density),
                self.settings.rotation_deg, self.settings.mirror_x, self.settings.mirror_y)
        else:
            density = np.load(self.display_densities[row], mmap_mode='r')
            if comparison:
                full = np.zeros(self.reference.density.shape, np.float32)
                canonical = canonical_raster(density, self.settings)
                x, y = self.reference.offset
                full[y:y+canonical.shape[0], x:x+canonical.shape[1]] = canonical
                density = _orient_composite_raster(full, self.settings.rotation_deg,
                                                  self.settings.mirror_x, self.settings.mirror_y)
        return render_normalized(density, point)

    def prepare(self, progress, cancelled):
        self.settings.validate()
        union = self.sweep.union_results()
        issues = reconstruction_mapping_issues(union, self.mappings)
        if issues:
            raise ValueError('Configure reconstruction mappings first: ' + '; '.join(f'{name}: {reason}' for name, reason in issues[:3]))
        names = [name for name, entry in union.items() if self.mappings.get(name, {}).get('include', True)
                 and np.any(entry['picks'].accepted_mask)]
        if not names:
            raise ValueError('No assigned origami in the included templates at any threshold.')
        references = None
        if self.settings.fiducial_normalization:
            references = {name: fiducial_definition(name, union[name], self.grids[name], self.manifest,
                            self.mappings.get(name, {}))['sites_nm'] for name in names}
        check_cancel(cancelled)
        source = _reconstruction_source(self.original_source, union, names, self.settings, progress,
                                        reference_sites=references)
        check_cancel(cancelled)
        progress('Building a reusable index of all sweep candidate neighborhoods…')
        self.index = cKDTree(source)
        self.neighborhoods = ReconstructionNeighborhoods(self.index, self.settings)

    def build(self, row, progress=lambda text: None, cancelled=lambda: False):
        if row in self.images:
            return self.images[row]
        worker = threading.get_ident()
        def report(text):
            if cancelled():
                if threading.get_ident() == worker:
                    check_cancel(cancelled)
                return
            progress(text)
        if self.index is None:
            with _progress_heartbeat(report) as preparation_progress:
                self.prepare(preparation_progress, cancelled)
        results = self.sweep.result_at(row)
        report('Reusing fixed localization neighborhoods; updating assignments and shared-signal exclusions…')
        references = None
        if self.settings.fiducial_normalization:
            references = prepare_fiducial_references(self.index.data, results, self.mappings, self.settings,
                self.manifest, self.grids, report, source_index=self.index, neighborhood_cache=self.neighborhoods)
        result = reconstruct_composite(self.index.data, results, self.mappings, self.settings,
            self.exclusions, report, references, source_index=self.index, neighborhood_cache=self.neighborhoods)
        check_cancel(cancelled)
        check_reconstruction_disk_headroom()
        report('Saving reconstructed image…')
        path = Path(self.storage.name) / f'threshold-{threshold_text(self.sweep.thresholds[row])}.npy'
        # Keep normalized float32 display data on disk; raw float64 densities
        # and per-candidate reports are released before the next threshold.
        np.save(path, result['rgb'])
        from display_white_point import normalized_density
        display_path = path.with_name(path.stem+'-display-density.npy')
        np.save(display_path, normalized_density(result['density']))
        self.display_densities[row] = display_path
        try:
            from sweep_image_rmse import FullImageReference
            if self.reference is None and self.reference_error is None:
                try:
                    self.reference = FullImageReference(self.manifest, self.sweep.results, self.mappings,
                        self.grids, self.settings, result, self.fwhm, cancelled, report)
                    self.reference_path = Path(self.storage.name) / 'simulated-full-image.npy'
                    np.save(self.reference_path, self.reference.preview())
                except (ValueError, KeyError, TypeError) as exc:
                    self.reference_error = str(exc)
            if self.reference_error:
                raise ValueError(self.reference_error)
            report('Calculating full-image RGB NRMSE…')
            score, comparison, errors = self.reference.score(result)
            check_cancel(cancelled)
            comparison_path = path.with_name(path.stem+'-comparison.npy')
            error_path = path.with_name(path.stem+'-error.npy')
            report('Saving RGB comparison and error map…')
            np.save(comparison_path, comparison)
            np.save(error_path, errors)
            self.comparisons[row], self.error_maps[row] = comparison_path, error_path
            self.metrics[row] = score
            self.error_max = max(self.error_max, float(np.max(errors)))
        except ValueError as exc:
            self.score_errors[row] = str(exc)
        self.images[row] = path
        return path

    def best_row(self):
        return min(self.metrics, key=lambda row: (self.metrics[row]['nrmse_percent'], row)) if self.metrics else None

    def reset_simulation(self, fwhm):
        """Invalidate scores/images while retaining expensive source preparation."""
        self.fwhm = fwhm
        self.reference = None
        self.reference_error = None
        self.reference_path = None
        self._display_point_key = None
        for records in (self.images, self.errors, self.metrics, self.score_errors, self.comparisons, self.error_maps, self.display_densities):
            records.clear()
        self.error_max = 0.

    def metric_rows(self):
        for row, threshold in enumerate(self.sweep.thresholds):
            score = self.metrics.get(row)
            record = dict(on_threshold=threshold_text(threshold), assigned_origami=int(self.sweep.counts[row].sum()),
                          status='scored' if score else self.score_errors.get(row, self.errors.get(row, 'not built')),
                          rgb_nrmse_percent=score['nrmse_percent'] if score else None,
                          normalized_rgb_rmse=score['rmse'] if score else None)
            for i, channel in enumerate(('red', 'green', 'blue')):
                for key, field in (('measured_share_percent', 'measured'), ('simulated_share_percent', 'simulated')):
                    record[f'{field}_{channel}_share_percent'] = float(score[key][i]) if score else None
            yield record

    def export(self, directory, cancelled=lambda: False):
        from matplotlib.image import imsave
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        capped_pixels = {}
        for row, path in list(self.images.items()):
            check_cancel(cancelled)
            image, capped = self.display_image(row)
            capped_pixels[threshold_text(self.sweep.thresholds[row])] = capped
            np.save(target / path.name, image)
            imsave(target / (path.stem + '.png'), image, origin='upper')
        for paths in (self.comparisons, self.error_maps, self.display_densities):
            for row, path in paths.items():
                check_cancel(cancelled)
                if paths is self.comparisons:
                    np.save(target / path.name, self.display_image(row, comparison=True)[0])
                else:
                    shutil.copy2(path, target / path.name)
        if self.reference_path is not None:
            reference, _ = self.display_image()
            np.save(target / self.reference_path.name, reference)
            imsave(target / 'simulated-full-image.png', reference, origin='upper')
            from display_white_point import normalized_density
            from origami_composite import _orient_composite_raster
            np.save(target / 'simulated-display-density.npy', _orient_composite_raster(
                normalized_density(self.reference.density), self.settings.rotation_deg,
                self.settings.mirror_x, self.settings.mirror_y))
        rows = list(self.metric_rows())
        with (target / 'full_image_rmse.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (target / 'reconstruction_settings.json').write_text(json.dumps(dict(
            settings=asdict(self.settings), mappings=self.mappings, rgb_batch_manifest=self.manifest,
            simulated_fwhm_nm=self.reference.fwhm if self.reference else self.fwhm,
            rmse_reference='Full manifest, one ideal origami per design, including missing designs; fixed geometry across thresholds.',
            rmse_normalization='Unit total RGB signal per image; preserves channel balance; no per-channel fitting.',
            thresholds_built=[float(self.sweep.thresholds[row]) for row in self.images],
            errors={threshold_text(self.sweep.thresholds[row]): error for row, error in self.errors.items()},
            display_white_point_percentile=self.display_percentile,
            display_capped_pixels_percent=capped_pixels,
            display_scale=('Unit total RGB signal per image; per-image measured percentile of per-pixel maximum RGB; '
                           'pixel intensity capped with RGB ratios preserved. Simulation display uses the first built measured image white point.'
                           if self.display_percentile is not None else 'Independent per-image maximum.' )), indent=2) + '\n')

    def close(self):
        if self.neighborhoods is not None:
            self.neighborhoods.clear()
            self.neighborhoods = None
        self.index = None
        self.original_source = None
        self.reference = None
        self.storage.cleanup()
