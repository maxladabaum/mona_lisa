"""Count unique classified candidates before the two optional post-analysis filters."""
import numpy as np


def filter_statistics(results, selected=None):
    if not results:
        return None
    n = len(next(iter(results.values()))['picks'].accepted_mask)
    matches = np.zeros(n, int)
    selected_mask = np.zeros(n, bool)
    boundary = np.zeros(n, bool)
    corner = np.zeros(n, bool)
    enabled = {'boundary': set(), 'corner': set()}
    for name, entry in results.items():
        p = entry['params']
        b_on = bool(p.get('boundary_settings', {}).get('enabled'))
        c_on = bool(p.get('corner_filter_settings', {}).get('enabled'))
        enabled['boundary'].add(b_on)
        enabled['corner'].add(c_on)
        exact = np.asarray(p.get('classification_exact_digital_match', ()), bool)
        base = np.asarray(p.get('boundary_base_qc', p.get('classification_qc_eligible', ())), bool)
        if exact.shape == (n,) and base.shape == (n,):
            eligible = exact & base
        elif not b_on and not c_on:
            eligible = np.asarray(entry['picks'].accepted_mask, bool)
        else:
            raise ValueError('Saved pre-filter classification decisions are unavailable.')
        dispositions = p.get('classification_dispositions', [''] * n)
        eligible = eligible & np.array(['suppressed duplicate' not in str(d) and 'tile halo' not in str(d)
                                        for d in dispositions])
        b = np.asarray(p['boundary_passed'], bool) if b_on else np.ones(n, bool)
        c = np.asarray(p['corner_filter_passed'], bool) if c_on else np.ones(n, bool)
        if name == selected:
            selected_mask = eligible
        matches += eligible
        boundary |= eligible & b
        corner |= eligible & c
    if any(len(states) != 1 for states in enabled.values()):
        raise ValueError('Filter settings differ between designs; apply filters to all designs first.')
    cohort = matches == 1
    if selected is not None:
        cohort &= selected_mask
    b_on, c_on = True in enabled['boundary'], True in enabled['corner']
    return dict(total=int(cohort.sum()), boundary_enabled=b_on, corner_enabled=c_on,
                boundary=int((cohort & boundary).sum()), corner=int((cohort & corner).sum()),
                both=int((cohort & boundary & corner).sum()),
                boundary_only=int((cohort & boundary & ~corner).sum()),
                corner_only=int((cohort & ~boundary & corner).sum()),
                neither=int((cohort & ~boundary & ~corner).sum()))


def statistics_text(results, selected=None):
    try:
        s = filter_statistics(results, selected)
    except (ValueError, KeyError) as exc:
        return f'Filter statistics unavailable: {exc}'
    if s is None:
        return 'Filter statistics: load a completed analysis.'
    total = s['total']
    def count(key):
        return f"{s[key]:,}/{total:,}" + (f" ({100*s[key]/total:.1f}%)" if total else '')
    boundary = count('boundary') if s['boundary_enabled'] else 'off'
    corner = count('corner') if s['corner_enabled'] else 'off'
    scope = 'All designs' if selected is None else f'{selected} (entire design, all gallery pages)'
    text = (f'{scope} — {total:,} uniquely assigned origami before boundary/corner filters; other QC retained.\n'
            f'Boundary pass: {boundary} · Corner support pass: {corner}')
    if s['boundary_enabled'] and s['corner_enabled']:
        text += (f" · Pass both: {count('both')} · Boundary only: {s['boundary_only']:,}"
                 f" · Corner only: {s['corner_only']:,} · Fail both: {s['neither']:,}")
    else:
        text += f" · Pass all active filters: {count('both')}"
    return text
