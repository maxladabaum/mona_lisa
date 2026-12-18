"""Display-only RGB scaling, independent of reconstruction and error scoring."""
import numpy as np


def log_white_point_percentile(value):
    """Log tail control: 2 = 99%, 3 = 99.9%; 'max' selects 100%."""
    if str(value).strip().lower() == 'max':
        return 100.
    value = float(value)
    if not np.isfinite(value) or not 0 < value <= 15:
        raise ValueError('Log white point must be greater than 0 and at most 15, or “max”.')
    return validate_percentile(float(-100 * np.expm1(-value * np.log(10.))))


def percentile_log_white_point(value):
    value = validate_percentile(value)
    if value == 100:
        return 'max'
    return f'{-np.log10((100-value)/100):.12g}'


def validate_percentile(value):
    value = float(value)
    if not np.isfinite(value) or not 0 < value <= 100:
        raise ValueError('Display white-point percentile must be greater than 0 and at most 100.')
    return value


def normalized_density(density):
    total = float(np.sum(density, dtype=np.float64))
    if not np.isfinite(total) or total < 0:
        raise ValueError('RGB signal must be finite and nonnegative.')
    if total == 0:
        return np.zeros(density.shape, dtype=np.float32)
    result = np.empty(density.shape, dtype=np.float32)
    np.divide(density, total, out=result, casting='unsafe')
    return result


def reference_peaks(density):
    """One maximum RGB value per pixel, after total-RGB normalization."""
    total = float(np.sum(density, dtype=np.float64))
    if total == 0:
        return np.zeros(density.shape[:2], dtype=np.float32)
    return np.asarray(np.max(density, axis=2) / total, dtype=np.float32)


def white_point(peaks, percentile):
    value = float(np.percentile(peaks, validate_percentile(percentile)))
    if not np.isfinite(value) or value <= 0:
        raise ValueError('This percentile falls in the black background. Choose a higher percentile.')
    return value


def render_normalized(density, point):
    """Cap pixel intensity with one factor for its three channels, preserving RGB ratios."""
    rgb = np.empty(density.shape, np.uint8)
    capped = 0
    for start in range(0, len(density), 256):
        block = density[start:start+256]
        peak = np.max(block, axis=2)
        capped += np.count_nonzero(peak > point)
        scaled = block / np.maximum(peak, point)[:, :, None]
        np.clip(scaled, 0, 1, out=scaled)
        scaled *= 255
        np.rint(scaled, out=scaled)
        rgb[start:start+256] = scaled
    return rgb, 100 * float(capped) / max(density.shape[0]*density.shape[1], 1)


def apply_to_composite(result, percentile):
    """Update only the rendered RGB and display metadata; keep raw density unchanged."""
    from sweep_image_rmse import rgb_preview
    density = normalized_density(result['density'])
    peaks = np.max(density, axis=2)
    reason = 'Measured image contains no positive signal.'
    if percentile is None or not np.any(peaks > 0):
        result['rgb'] = rgb_preview(result['density'])
        result['report']['display_white_point'] = dict(mode='per-image maximum',
            requested_percentile=percentile, unavailable_reason=reason if percentile is not None else None)
        return 'Per-image maximum.' if percentile is None else reason + ' Using per-image maximum.'
    point = white_point(peaks, percentile)
    rgb, capped = render_normalized(density, point)
    result['rgb'] = rgb
    result['report']['display_white_point'] = dict(mode='measured percentile', percentile=percentile,
        normalized_white_point=point, capped_pixels_percent=capped,
        normalization='Unit total RGB signal; percentile of per-pixel maximum RGB over the full measured canvas.',
        highlights='A common factor caps all three channels of each pixel, preserving RGB ratios.')
    return f'Measured {percentile:.10g}th percentile · {capped:.2f}% of measured pixels capped · raw signal and NRMSE unchanged.'
