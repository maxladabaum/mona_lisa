"""Shared display ordering for classification and reconstruction templates."""
import math
import re


TEMPLATE_SORT_FIELDS = ('Design', 'Code', 'Accepted', 'Digital pixels ON', 'Color', 'X shift', 'Y shift')


def digital_pixels_on(name, params, code=None):
    """Count logical ON pixels, excluding permanent fiducials and physical sites."""
    model = params.get('logical_model') or params.get('digital_pixel_model') or {}
    bits = model.get('active_bits')
    if bits is not None:
        try:
            return sum(int(bit) for bit in bits) if len(bits) and all(bit in (0, 1) for bit in bits) else None
        except (TypeError, ValueError):
            return None
    # Exported template names encode a decimal barcode, not an ON count.
    match = re.fullmatch(r'design_[0-9]+_code_([0-9]+)', name)
    if match:
        return bin(int(match[1])).count('1')
    text = str(code).strip() if code is not None else ''
    return text.count('1') if text and set(text) <= {'0', '1'} else None


def order_template_mappings(rows, counts, field, descending=False, template_params=None):
    """Sort plain mapping values without changing them; missing values stay last."""
    def natural(value):
        return tuple((1, int(part)) if part.isdigit() else (0, part.casefold())
                     for part in re.split(r'(\d+)', str(value)))

    names = sorted(rows, key=natural)
    if field == 'Accepted':
        value = lambda name: counts.get(name)
    elif field == 'Digital pixels ON':
        value = lambda name: digital_pixels_on(name, (template_params or {}).get(name, {}), rows[name].get('code'))
    elif field in ('Code', 'Color'):
        key = field.lower()
        def value(name):
            text = rows[name].get(key)
            return natural(str(text).strip()) if text is not None and str(text).strip() else None
    elif field in ('X shift', 'Y shift'):
        key = 'x_shift_nm' if field == 'X shift' else 'y_shift_nm'
        def value(name):
            try:
                number = float(rows[name].get(key))
            except (ValueError, TypeError):
                return None
            return number if math.isfinite(number) else None
    else:
        value = natural
    metrics = {name: value(name) for name in names}
    present = [name for name in names if metrics[name] is not None]
    missing = [name for name in names if metrics[name] is None]
    return sorted(present, key=metrics.get, reverse=descending) + missing
