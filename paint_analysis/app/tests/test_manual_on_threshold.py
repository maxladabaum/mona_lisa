import queue
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from origami_composite_ui import CompositeWindow
from test_threshold_sweep import fixture_results
from test_threshold_application import full_results
from threshold_sweep import sweep_thresholds


class Variable:
    def __init__(self, value): self.value = value
    def get(self): return self.value
    def set(self, value): self.value = value


def window(full=False):
    app = SimpleNamespace(origami_identification_running=False, analysis_io_busy=False)
    data = app if full else SimpleNamespace()
    data.origami_multi_template_results = full_results() if full else fixture_results()
    panel = SimpleNamespace(owner=app, data_owner=data, busy=False, _closed=False,
        on_threshold=Variable('7.5'), status=Mock(), events=queue.Queue(),
        full_grid=Mock(), refresh_templates=Mock(), invalidate=Mock(),
        figure=Mock(), canvas=Mock(), lift=Mock())
    return panel


def apply(panel):
    CompositeWindow.apply_on_threshold(panel)
    while True:
        kind, payload = panel.events.get(timeout=5)
        if kind != 'progress':
            return kind, payload


def test_manual_fractional_threshold_updates_standalone_and_can_be_lowered_again():
    panel = window()
    original = panel.data_owner.origami_multi_template_results
    kind, payload = apply(panel)
    assert kind == 'on_threshold_applied', payload
    CompositeWindow.install_on_threshold(panel, *payload)
    updated = panel.reconstruction_owner.origami_multi_template_results
    assert updated['b']['picks'].accepted_mask[0]
    assert updated['b']['params']['min_site_localizations'] == 7.5
    assert not original['b']['picks'].accepted_mask.any()
    panel.data_owner = panel.reconstruction_owner
    panel.busy = False
    panel.on_threshold.set('5')
    kind, payload = apply(panel)
    assert kind == 'on_threshold_applied', payload
    CompositeWindow.install_on_threshold(panel, *payload)
    updated = panel.reconstruction_owner.origami_multi_template_results
    assert updated['both']['picks'].accepted_mask[0]
    assert not updated['b']['picks'].accepted_mask[0]
    again = sweep_thresholds(updated, 5, 5)
    np.testing.assert_array_equal(again.statuses, sweep_thresholds(original, 5, 5).statuses)
    panel.figure.clear.assert_called()
    assert panel.result_inputs is None


def test_full_analysis_uses_complete_classification_update_and_returns_to_reconstruction():
    panel = window(full=True)
    kind, payload = apply(panel)
    assert kind == 'on_threshold_applied', payload
    prepared = payload[-1]
    assert prepared['threshold'] == 7.5
    assert panel.owner.analysis_io_busy
    with patch('threshold_application.install_classification') as install:
        CompositeWindow.install_on_threshold(panel, *payload)
        install.assert_called_once_with(panel.owner, prepared)
    panel.lift.assert_called_once()


def test_missing_lightweight_measurements_load_all_candidates_from_analysis():
    panel = window()
    panel.data_owner.reconstruction_path = '/saved/completed.paintanalysis'
    panel.data_owner.origami_multi_template_results = {'both': {'params': {},
        'picks': SimpleNamespace(accepted_mask=np.ones(2, bool))}}
    recovered = SimpleNamespace(origami_multi_template_results=fixture_results())
    with patch('threshold_sweep.load_sweep_measurements', return_value=recovered) as load:
        kind, payload = apply(panel)
    assert kind == 'on_threshold_applied', payload
    assert payload[2] is recovered
    assert load.call_args.kwargs['include_source'] is True
    assert len(payload[3].candidate_ids) == 7  # Includes fixed exclusions.


@pytest.mark.parametrize('value', ['0', '-1', 'nan', 'mixed'])
def test_invalid_threshold_does_not_start_or_mutate(value):
    panel = window()
    panel.on_threshold.set(value)
    with patch('origami_composite_ui.messagebox.showerror') as alert:
        CompositeWindow.apply_on_threshold(panel)
    assert alert.called and not panel.busy and panel.events.empty()


def test_threshold_field_tracks_loaded_common_or_mixed_values():
    panel = window()
    CompositeWindow.sync_on_threshold(panel)
    assert panel.on_threshold.get() == '15'
    panel.data_owner.origami_multi_template_results['both']['params']['min_site_localizations'] = 7.5
    CompositeWindow.sync_on_threshold(panel)
    assert panel.on_threshold.get() == 'mixed'


def test_changed_input_rejected_before_installing():
    panel = window()
    kind, payload = apply(panel)
    assert kind == 'on_threshold_applied'
    panel.data_owner.origami_multi_template_results = {}
    with pytest.raises(ValueError, match='changed'):
        CompositeWindow.install_on_threshold(panel, *payload)
