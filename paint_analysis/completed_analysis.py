"""Permanent, directly mapped snapshots of successfully completed tiled runs."""
from pathlib import Path
from zipfile import ZipFile
import time

import numpy as np

from analysis_session import save_analysis_session
from crash_tracking import record as record_diagnostic
from restart_cache import CACHE_COMMENT


COMPLETED_FILENAME = 'completed.paintanalysis'
COMPLETED_COMMENT = b'paint-analysis-fast-completed-v1'
MINIMUM_FREE_BYTES = 16 * 1024**3


def fast_analysis_comment(path):
    """Recognize prepared archives by their format marker, not their filename."""
    with ZipFile(path) as archive:
        return archive.comment if archive.comment in {COMPLETED_COMMENT, CACHE_COMMENT} else None


def completed_snapshot(run, kind, payload):
    """Build saved state from this run's source and final results, without Tk access."""
    original = run['analysis']
    state = dict(original['state'])
    settings = dict(original['settings'])
    state.update(
        origami_source_points_nm=payload['points_nm'], origami_source_locs=payload['locs'],
        origami_loaded_source_label=payload['source'], origami_loaded_source_path=payload['source_path'],
        origami_loaded_source_params=run['context']['source_params'], origami_loaded_roi_nm=None,
        origami_staged_candidates=None, origami_staged_candidate_signature=None,
        origami_staged_candidate_poses=[], origami_coarse_selected_index=0,
        origami_source_candidate_fingerprint='', origami_selected_index=None,
        origami_selected_match_index=None, origami_gallery_view_limits=None,
        origami_composite_configuration=None, origami_multi_template_results={},
        origami_multi_template_counts={}, origami_multi_template_overlay_results={},
        origami_multi_template_unclassified_count=0,
        origami_multi_template_unclassified_centers_nm=np.empty((0, 2)),
        origami_multi_template_unclassified_details=[], origami_result=None,
        origami_result_source='', origami_result_source_count=0,
        origami_result_render_settings=None, origami_result_occupancy_threshold=1)
    settings.update(origami_template_result_view='All templates', origami_gallery_page=1)
    if kind == 'origami_multi_picks':
        templates = {str(item['name']): dict(picks=item['picks'], params={**payload['params'], **item['params']})
                     for item in payload['templates']}
        counts = {name: int(count) for name, count in zip(templates, payload['counts'])}
        active = next((name for name in templates if counts[name] > 0), next(iter(templates)))
        state.update(origami_multi_template_results=templates, origami_multi_template_counts=counts,
                     origami_pick_result=templates[active]['picks'],
                     origami_identification_params=templates[active]['params'],
                     origami_multi_template_overlay_results=payload.get('overlays', {}),
                     origami_multi_template_unclassified_count=int(payload['unclassified_count']),
                     origami_multi_template_unclassified_centers_nm=payload['unclassified_centers_nm'],
                     origami_multi_template_unclassified_details=payload['unclassified_details'])
        # Counts can be displayed without scanning the whole source table.
        settings['origami_plot_option'] = 'Origami type counts'
    elif kind == 'origami_tiled':
        state.update(origami_pick_result=payload['picks'], origami_identification_params=payload['identification_params'],
                     origami_result=payload['result'], origami_result_source=payload['source'],
                     origami_result_source_count=int(payload['source_count']),
                     origami_result_render_settings=payload['render_settings'],
                     origami_result_occupancy_threshold=int(payload['occupancy_threshold']))
        settings['origami_plot_option'] = 'Aligned density'
    else:
        raise ValueError('Unsupported completed tiled result.')
    return dict(state=state, settings=settings, diagnostics={},
                filter_enabled=dict(original.get('filter_enabled', {})),
                completed_run=dict(run_id=run['run_id'], tiles=int(payload['tile_count'])))


def save_completed_analysis(directory, run, kind, payload, *, completed_only=False,
                            validate=None, report=lambda message: None):
    """Save only finished full-image runs; a save failure must not hide their results.

    The caller holds the checkpoint lock throughout computation and this atomic
    save. This file belongs to the run, independently of the optional restart cache.
    """
    params = payload.get('params', payload.get('identification_params', {}))
    planned = len(run['context']['tile_lattice'])
    indices = run['context']['tile_indices']
    if (completed_only or kind not in {'origami_multi_picks', 'origami_tiled'}
            or params.get('_tiled_paused') or params.get('_checkpoint_preview')
            or not planned or len(indices) != planned or set(map(int, indices)) != set(range(planned))
            or payload.get('tile_count') != planned):
        return None
    path = Path(directory) / COMPLETED_FILENAME
    payload.pop('_completed_analysis_path', None)
    payload.pop('_completed_analysis_save_error', None)
    try:
        # The run lock excludes live writers. Remove only interrupted temporary
        # files belonging to this automatic save, never checkpoints or exports.
        for temporary in path.parent.glob(f'.{COMPLETED_FILENAME}*.tmp'):
            if temporary.is_file() and not temporary.is_symlink():
                temporary.unlink()
        report(f'Analysis finished. Saving completed results for fast opening to {path}…')
        snapshot = completed_snapshot(run, kind, payload)
        snapshot['settings']['origami_checkpoint_location'] = str(directory)
        if validate is not None:
            validate(snapshot)
        last_report = 0.
        def progress(size):
            nonlocal last_report
            now = time.monotonic()
            if now - last_report >= .5:
                report(f'Saving completed analysis for fast opening: {size / 1024**3:.2f} GiB written…')
                last_report = now
        save_analysis_session(path, snapshot, stored=True, archive_comment=COMPLETED_COMMENT,
                              minimum_free_bytes=MINIMUM_FREE_BYTES, progress_callback=progress)
        payload['_completed_analysis_path'] = path
        report(f'Completed analysis saved for fast opening: {path}')
        record_diagnostic('completed_analysis_saved', path=str(path), run_id=run['run_id'])
        return path
    except Exception as exc:
        payload['_completed_analysis_save_error'] = str(exc)
        report(f'Analysis finished, but its fast-opening save failed: {exc}. Tile checkpoints are retained.')
        record_diagnostic('completed_analysis_save_failed', path=str(path), error=str(exc))
        return None
