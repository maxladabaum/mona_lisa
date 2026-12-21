import json
import time
from types import SimpleNamespace
import tkinter as tk

import numpy as np
import pytest

from adc_ui import ADCCharacterizationTab, positive_integers
from workspace_tab import WorkspaceTab
from test_adc_measurement import experiment
from test_adc_analysis import study_fixture


def finish(root, tab):
    deadline=time.monotonic()+20
    while tab.busy and time.monotonic()<deadline:
        root.update()
        time.sleep(.02)
    root.update()
    assert not tab.busy, tab.status.get()


def test_workspace_measurement_calibration_sampling_and_click(tmp_path):
    previous=tk._default_root
    root=tk.Tk(); root.withdraw()
    parent=WorkspaceTab(root)
    manifest,results,source,grids=experiment()
    parent.busy=False
    parent.data_owner=SimpleNamespace(origami_multi_template_results=results, origami_source_points_nm=source)
    parent.mapping_values=lambda:{}
    parent.full_grid=lambda params:grids['on']
    tab=ADCCharacterizationTab(parent)
    try:
        path=tmp_path/'storage_manifest.json';path.write_text(json.dumps(manifest))
        tab.load_manifest(str(path))
        parent.data_owner.reconstruction_region=dict(left_nm=0,top_nm=0,width_nm=5,height_nm=5)
        with pytest.raises(ValueError,match='saved extraction region'): tab.snapshot()
        parent.data_owner.reconstruction_region=None
        tab.measure();finish(root,tab)
        assert tab.study is not None, tab.status.get()
        assert np.all(tab.study.populations['10000000']['states']==1)
        assert len(tab.notebook.tabs())==6
        tab.notebook.select(3);root.update()
        tab.pick_isolated(SimpleNamespace(inaxes=tab.figures['Isolated response'].axes[0],ydata=12.1))
        assert tab.isolated_index==12
        # The UI must not alter the original classifications.
        assert results['on']['picks'].accepted_mask.tolist()==[True,True,False,False]
        tab.study=study_fixture(20)
        tab.calibrate();finish(root,tab)
        assert tab.study.calibration['held_out']==2
        assert tab.mode.get()=='held-out calibrated'
        tab.sizes.set('5,20');tab.repeats.set('3')
        tab.sample();finish(root,tab)
        assert tab.study.sampling and all(r['mode']=='held-out calibrated' for r in tab.study.sampling)
        tab.calibrate();finish(root,tab)
        assert not tab.study.sampling # recalibration invalidates calibrated sampling
        tab.use_current()
        assert tab.study is None
    finally:
        parent.destroy();root.destroy();tk._default_root=previous


def test_invalid_integer_controls():
    assert positive_integers('3, 1,3')==[1,3]
    for text in ('','1.2','0','-1','1,'):
        with pytest.raises(ValueError): positive_integers(text)
