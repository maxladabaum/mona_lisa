"""Apply one digital threshold directly to the loaded Classification analysis."""
import queue
import threading

from threshold_sweep import threshold_range_spec, sweep_thresholds
from threshold_application import prepare_classification, install_classification


def apply_threshold(app):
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
    app.analysis_io_busy = True
    app.status.set(f'Applying ON threshold {value:g} to saved barcode measurements…')

    def work():
        try:
            progress = lambda text: events.put(('progress', text))
            sweep = sweep_thresholds(results, value, value, progress)
            prepared = prepare_classification(sweep, 0, results, progress)
            events.put(('complete', prepared))
        except Exception as exc:
            events.put(('error', str(exc)))

    def poll():
        try:
            while True:
                kind, payload = events.get_nowait()
                if kind == 'progress':
                    app.status.set(payload)
                    continue
                try:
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
                return
        except queue.Empty:
            app.after(100, poll)

    threading.Thread(target=work, daemon=True).start()
    app.after(100, poll)
