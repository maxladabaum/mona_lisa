from types import SimpleNamespace
from unittest.mock import Mock
import time
import numpy as np
import pytest
from test_threshold_application import full_results
from threshold_sweep import sweep_thresholds
import classification_threshold_ui as ui


@pytest.mark.parametrize('value', [5, 7.5, 15])
def test_direct_apply_matches_sweep(monkeypatch, value):
    results = full_results()
    callbacks = []
    app = SimpleNamespace(origami_identification_running=False, analysis_io_busy=False,
        origami_min_site_localizations=SimpleNamespace(get=lambda: value),
        origami_multi_template_results=results, status=Mock(), after=lambda delay, callback: callbacks.append(callback))
    installed = []
    monkeypatch.setattr(ui, 'install_classification', lambda app, prepared: installed.append(prepared))
    ui.apply_threshold(app)
    deadline = time.monotonic()+5
    while app.analysis_io_busy and time.monotonic() < deadline:
        if callbacks:
            callbacks.pop(0)()
        time.sleep(.01)
    assert not app.analysis_io_busy
    assert len(installed) == 1
    assert installed[0]['threshold'] == value
    expected = sweep_thresholds(results, value, value).result_at(0)
    for name, entry in installed[0]['results'].items():
        np.testing.assert_array_equal(entry['picks'].accepted_mask, expected[name]['picks'].accepted_mask)


def test_invalid_threshold_does_not_start_worker():
    app = SimpleNamespace(origami_identification_running=False, analysis_io_busy=False,
        origami_min_site_localizations=SimpleNamespace(get=lambda: -1), status=Mock())
    ui.apply_threshold(app)
    assert not app.analysis_io_busy
    assert 'Cannot apply' in app.status.set.call_args.args[0]
