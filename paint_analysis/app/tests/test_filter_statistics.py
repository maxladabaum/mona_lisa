from types import SimpleNamespace
import numpy as np
from filter_statistics import filter_statistics, statistics_text


def results():
    output = {}
    boundary = np.array([1, 1, 1, 0, 0, 0, 1, 1], bool)
    corner = np.array([1, 0, 1, 1, 0, 0, 1, 1], bool)
    for k in range(2):
        exact = np.arange(8) % 2 == k
        base = np.array([1, 1, 1, 1, 1, 1, 0, 1], bool)
        output[str(k)] = dict(picks=SimpleNamespace(accepted_mask=exact & base & boundary & corner),
            params=dict(classification_exact_digital_match=exact, boundary_base_qc=base,
                        classification_dispositions=['']*7 + ['suppressed duplicate of a stronger nearby fit'],
                        boundary_settings={'enabled': True}, corner_filter_settings={'enabled': True},
                        boundary_passed=boundary, corner_filter_passed=corner))
    return output


def test_counts_use_same_unique_prefilter_cohort():
    s = filter_statistics(results())
    assert s['total'] == 6
    assert (s['boundary'], s['corner'], s['both']) == (3, 3, 2)
    assert (s['boundary_only'], s['corner_only'], s['neither']) == (1, 1, 2)
    assert 'Pass both: 2/6 (33.3%)' in statistics_text(results())


def test_disabled_filter_is_not_reported_as_measured_pass():
    data = results()
    for entry in data.values():
        entry['params']['corner_filter_settings']['enabled'] = False
    s = filter_statistics(data)
    assert s['both'] == 3
    assert 'Corner support pass: off' in statistics_text(data)
    assert 'Pass both:' not in statistics_text(data)


def test_empty_and_ambiguous_cohorts():
    assert filter_statistics({}) is None
    data = results()
    data['duplicate'] = data['0']
    assert filter_statistics(data)['total'] == 3
    for entry in data.values():
        entry['params']['boundary_base_qc'] = np.zeros(8, bool)
    assert filter_statistics(data)['total'] == 0
    assert '0/0' in statistics_text(data)


def test_summary_refreshes_on_control_sync():
    from paint_analysis_gui import PaintAnalysisApp
    from unittest.mock import Mock
    app = SimpleNamespace(origami_filter_statistics=Mock(), origami_multi_template_results=results())
    PaintAnalysisApp._sync_boundary_filter_controls(app)
    assert 'Pass both: 2/6' in app.origami_filter_statistics.set.call_args.args[0]
    for entry in app.origami_multi_template_results.values():
        entry['params']['boundary_settings']['enabled'] = False
    PaintAnalysisApp._sync_boundary_filter_controls(app)
    assert 'Boundary pass: off' in app.origami_filter_statistics.set.call_args.args[0]


def test_selected_design_counts_and_ambiguity():
    data = results()
    a, b = filter_statistics(data, '0'), filter_statistics(data, '1')
    assert (a['total'], a['boundary'], a['corner'], a['both']) == (3, 2, 2, 2)
    assert (b['total'], b['boundary'], b['corner'], b['both']) == (3, 1, 1, 0)
    assert 'Pass both: 0/3 (0.0%)' in statistics_text(data, '1')
    data['duplicate'] = data['0']
    assert filter_statistics(data, '0')['total'] == 0


def test_selection_refresh_shows_selected_and_all_counts():
    from paint_analysis_gui import PaintAnalysisApp
    from unittest.mock import Mock
    selector = Mock()
    app = SimpleNamespace(origami_filter_statistics=Mock(), origami_multi_template_results=results(),
                          origami_template_result_view=selector)
    for name, expected in [('0', '2/3'), ('1', '0/3')]:
        selector.get.return_value = name
        PaintAnalysisApp._refresh_filter_statistics(app)
        text = app.origami_filter_statistics.set.call_args.args[0]
        assert text.startswith(name + ' (entire design, all gallery pages)')
        assert f'Pass both: {expected}' in text
        assert 'All designs' in text
    selector.get.return_value = 'All templates'
    PaintAnalysisApp._refresh_filter_statistics(app)
    assert app.origami_filter_statistics.set.call_args.args[0].startswith('All designs')
