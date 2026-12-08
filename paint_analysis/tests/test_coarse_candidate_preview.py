from types import SimpleNamespace

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backend_bases import MouseEvent
from matplotlib.figure import Figure
from matplotlib.path import Path
from scipy.spatial import cKDTree

from coarse_candidate_preview import CoarseCandidatePreview
from origami_analysis import pick_origami_candidates


def detected_candidates():
    rng = np.random.default_rng(52)
    template = np.array([(x, y) for x in (-60., 60.) for y in (-15., 0., 15.)])
    angle = 0.6
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    points = np.vstack([
        np.vstack([rng.normal(site, 1, (20, 2)) for site in template]) @ rotation.T + [index * 220, 0]
        for index in range(3)
    ])
    settings = dict(bin_size_nm=5., connect_distance_nm=15., density_threshold=.2,
                    minimum_points=100, candidate_template_points_nm=template)
    poses = []
    candidates = pick_origami_candidates(points, candidate_pose_output=poses, **settings)
    return points, settings, candidates, poses


def preview(candidates, poses=()):
    regions, density, contrast, extent, labels = candidates
    figure = Figure(figsize=(12, 5), layout="constrained")
    canvas = FigureCanvasAgg(figure)
    plot = CoarseCandidatePreview(figure, regions, density, contrast, extent, labels,
                                 threshold=.2, bin_size_nm=5, poses=poses)
    canvas.draw()
    return plot, canvas


def test_saved_coarse_poses_match_signal_without_changing_detection():
    points, settings, candidates, poses = detected_candidates()
    baseline = pick_origami_candidates(points, **settings)
    assert len(poses) == len(candidates[0]) == 3
    for original, recorded, pose in zip(baseline[0], candidates[0], poses):
        np.testing.assert_array_equal(recorded, original)
        assert np.all(Path(pose["corners_nm"]).contains_points(recorded))
        distance, _ = cKDTree(recorded).query(pose["template_points_nm"])
        assert max(distance) < 6
        # The footprint follows the rotated pose, not the world axes.
        assert np.all(np.abs(np.diff(pose["corners_nm"][:2], axis=0)) > 1)
    for original, recorded in zip(baseline[1:], candidates[1:]):
        np.testing.assert_array_equal(recorded, original)


def test_click_selects_candidate_and_threshold_does_not_change_selection():
    _, _, candidates, poses = detected_candidates()
    plot, canvas = preview(candidates, poses)
    assert plot.contour is None
    center = np.mean(poses[1]["corners_nm"], axis=0)
    x, y = plot.overview.transData.transform(center)
    event = MouseEvent("button_press_event", canvas, x, y, button=1)
    assert plot.candidate_at(event) == 1
    plot.select(1)
    canvas.draw()
    assert plot.detail.get_title().startswith("C2 · 120 localizations")
    np.testing.assert_array_equal(plot.detail.collections[0].get_offsets(), candidates[0][1])
    np.testing.assert_array_equal(plot.detail.collections[2].get_offsets(), poses[1]["template_points_nm"])
    limits = plot.overview.get_xlim(), plot.overview.get_ylim()
    plot.show_threshold(True)
    assert plot.contour is not None
    plot.show_threshold(False)
    assert plot.contour is None
    assert plot.selected == 1
    assert limits == (plot.overview.get_xlim(), plot.overview.get_ylim())
    event.inaxes = plot.detail
    assert plot.candidate_at(event) is None


def test_old_candidates_without_poses_and_empty_results_render():
    _, _, candidates, _ = detected_candidates()
    plot, canvas = preview(candidates)
    assert "pose unavailable" in plot.detail.get_title()
    for corners, region in zip(plot.corners, candidates[0]):
        assert np.all(Path(corners).contains_points(region))
    empty = ([], np.zeros((3, 3)), np.zeros((3, 3)), (0, 15, 0, 15), np.full((3, 3), -1))
    plot, canvas = preview(empty)
    plot.show_threshold(True)
    canvas.draw()
    assert plot.selected is None
    assert "No Step 1 candidates" in plot.detail.texts[0].get_text()


def test_gui_uses_staged_results_and_clicks_do_not_rerun_detection(tmp_path, monkeypatch):
    import tkinter as tk
    from test_analysis_view_restore import app
    from analysis_session import save_analysis_session, load_analysis_session
    monkeypatch.setattr(tk, "_default_root", tk._default_root)
    _, _, candidates, poses = detected_candidates()
    gui = app()
    gui.origami_toolbar.mode = ""
    gui.origami_staged_candidates = candidates
    gui.origami_staged_candidate_signature = (5., 15., 20., .2)
    gui.origami_staged_candidate_poses = poses
    # Earlier alignment results must not override the new Step 1 cache.
    gui.origami_pick_result = SimpleNamespace()
    gui.origami_min_density_contrast.set(.9)
    gui._plot_origami_coarse_density()
    plot = gui.origami_coarse_preview
    assert plot.threshold == .2
    assert plot.regions is candidates[0]
    x, y = plot.overview.transData.transform(np.mean(poses[2]["corners_nm"], axis=0))
    event = MouseEvent("button_press_event", gui.origami_canvas, x, y, button=1)
    gui.origami_toolbar.mode = "pan/zoom"
    gui._on_origami_canvas_click(event)
    assert plot.selected == 0
    gui.origami_toolbar.mode = ""
    gui._on_origami_canvas_click(event)
    assert plot.selected == gui.origami_coarse_selected_index == 2
    gui.origami_show_coarse_detection.set(True)
    gui._toggle_origami_coarse_detection()
    assert plot.contour is not None
    # Exercise the real archive serializer with the additional display metadata.
    path = tmp_path / "poses.paintanalysis"
    save_analysis_session(path, {"poses": poses, "candidates": candidates})
    saved = load_analysis_session(path, {})
    restored, canvas = preview(saved["candidates"], saved["poses"])
    np.testing.assert_array_equal(restored.corners, plot.corners)


def test_inspector_selection_and_poses_survive_full_session_restore(tmp_path, monkeypatch):
    import tkinter as tk
    from test_analysis_view_restore import app, populate
    from analysis_session import save_analysis_session, load_analysis_session
    monkeypatch.setattr(tk, "_default_root", tk._default_root)
    _, _, candidates, poses = detected_candidates()
    live = populate(app())
    live.origami_staged_candidates = candidates
    live.origami_staged_candidate_signature = (5., 15., 20., .2)
    live.origami_staged_candidate_poses = poses
    live.origami_coarse_selected_index = 2
    live._plot_origami_coarse_density()
    path = tmp_path / "inspector.paintanalysis"
    save_analysis_session(path, live._capture_origami_analysis())
    payload = load_analysis_session(path, live._analysis_record_types())
    restored = app()
    restored._install_origami_analysis(payload)
    assert restored.origami_coarse_preview.selected == 2
    np.testing.assert_array_equal(restored.origami_coarse_preview.corners, live.origami_coarse_preview.corners)
    # Opening an older archive in the same app must not reuse the previous
    # archive's pose metadata or selected candidate.
    del payload["state"]["origami_staged_candidate_poses"]
    del payload["state"]["origami_coarse_selected_index"]
    restored._install_origami_analysis(payload)
    assert restored.origami_coarse_preview.selected == 0
    assert restored.origami_coarse_preview.poses == []


def test_explicit_step_one_upgrades_old_pose_cache_then_reuses_it(monkeypatch):
    import tkinter as tk
    from pathlib import Path as FilePath
    from unittest.mock import Mock
    from test_analysis_view_restore import app
    monkeypatch.setattr(tk, "_default_root", tk._default_root)
    points, settings, candidates, _ = detected_candidates()
    gui = app()
    signature = (5., 15., 20., .2, 100, len(points), "source",
                 settings["candidate_template_points_nm"], ())
    gui.origami_source_points_nm = points
    gui.origami_loaded_source_path = FilePath("source.hdf5")
    gui.origami_staged_candidates = candidates
    gui.origami_staged_candidate_signature = signature
    gui._origami_candidate_stage_signature = lambda: signature
    gui._reload_origami_source_if_roi_changed = lambda callback: False
    gui._origami_identification_worker_progress = lambda *args: None
    for stage in ("candidates", "alignment", "sites", "acceptance"):
        setattr(gui, f"origami_run_{stage}_button", Mock())
    jobs = []
    gui._run_worker = lambda fn: jobs.append(fn())
    gui._run_origami_candidate_stage()
    assert len(jobs) == 1
    assert len(jobs[0][1]["candidate_poses"]) == 3
    gui.origami_staged_candidate_poses = jobs[0][1]["candidate_poses"]
    gui.origami_staged_candidates = jobs[0][1]["candidates"]
    gui.origami_identification_running = False
    gui._plot_origami_coarse_density = Mock()
    gui._run_origami_candidate_stage()
    assert len(jobs) == 1
    gui._plot_origami_coarse_density.assert_called_once()
