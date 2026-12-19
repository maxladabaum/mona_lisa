"""Apply one digital threshold directly to the loaded Classification analysis."""
import queue
import threading

from threshold_sweep import threshold_range_spec, sweep_thresholds, check_cancel, SweepCancelled
from threshold_application import prepare_classification, install_classification


def apply_threshold(app, boundary=None, corner=None, crop_extra_nm=None):
    if (app.origami_identification_running or getattr(app, 'analysis_io_busy', False)
            or getattr(app, 'active_worker_count', 0) or getattr(app, 'session_load_in_progress', False)):
        app.status.set('Wait for the current analysis operation before applying the ON threshold.')
        return
    try:
        value = app.origami_min_site_localizations.get()
        threshold_range_spec(value, value)
        results = app.origami_multi_template_results
        if not results:
            raise ValueError('Load a completed analysis before applying the ON threshold.')
    except Exception as exc:
        app.status.set(f'Cannot apply ON threshold: {exc}')
        return
    events = queue.Queue()
    cancel = threading.Event()
    app._classification_update_cancel = cancel
    app.analysis_io_busy = True
    app.status.set(f'Applying ON threshold {value:g} to saved barcode measurements…')

    def work():
        try:
            def progress(text):
                check_cancel(cancel.is_set)
                events.put(('progress', text))
            working = results
            if crop_extra_nm is not None:
                from crop_expansion import expand_results
                working = expand_results(working, crop_extra_nm, progress, cancel.is_set)
            if boundary is not None:
                from boundary_filter import filter_results
                working = filter_results(working, **boundary, progress=progress)
            if corner is not None:
                from corner_filter import filter_results
                working = filter_results(working, **corner, progress=progress)
            sweep = sweep_thresholds(working, value, value, progress, cancelled=cancel.is_set)
            prepared = prepare_classification(sweep, 0, working, progress, cancelled=cancel.is_set)
            events.put(('complete', prepared))
        except SweepCancelled:
            events.put(('cancelled', None))
        except Exception as exc:
            events.put(('error', str(exc)))

    def poll():
        # Closing can detach this read-only update and start saving the prior
        # analysis. Its old callback must not clear the new save's busy flag.
        if getattr(app, '_classification_update_cancel', None) is not cancel:
            return
        try:
            while True:
                kind, payload = events.get_nowait()
                if kind == 'progress':
                    app.status.set(payload)
                    continue
                try:
                    if kind == 'cancelled' or cancel.is_set():
                        app.status.set('Update cancelled; the previous analysis is unchanged.')
                        return
                    if kind == 'error':
                        raise ValueError(payload)
                    if app.origami_multi_template_results is not results:
                        raise ValueError('The analysis changed. Apply the threshold again.')
                    app.analysis_io_busy = False
                    install_classification(app, payload)
                except Exception as exc:
                    app.status.set(f'Cannot apply ON threshold: {exc}')
                finally:
                    app.analysis_io_busy = False
                    if getattr(app, '_classification_update_cancel', None) is cancel:
                        del app._classification_update_cancel
                return
        except queue.Empty:
            app.after(100, poll)

    threading.Thread(target=work, daemon=True).start()
    app.after(100, poll)
