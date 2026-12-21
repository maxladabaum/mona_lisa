"""Scale-independent error between aligned measured and simulated densities."""
import numpy as np


def density_region_mask(shape, extent, region=None):
    """Select bin centers inside the scoring rectangle, requiring full coverage."""
    left, right, bottom, top = map(float, extent)
    if not np.isfinite(extent).all() or right <= left or top <= bottom:
        raise ValueError('Invalid aligned density extent.')
    ny, nx = shape
    dx, dy = (right-left)/nx, (top-bottom)/ny
    mask = np.ones(shape, bool)
    if region is not None:
        x0, x1 = float(region['left_nm']), float(region['left_nm']) + float(region['width_nm'])
        y0, y1 = float(region['top_nm']) - float(region['height_nm']), float(region['top_nm'])
        if not np.isfinite([x0, x1, y0, y1]).all() or x1 <= x0 or y1 <= y0:
            raise ValueError('Invalid image region.')
        if x0 < left-1e-8 or x1 > right+1e-8 or y0 < bottom-1e-8 or y1 > top+1e-8:
            raise ValueError('The image region extends outside the saved aligned-density bounds. '
                             f'Requested X [{x0:g}, {x1:g}], Y [{y0:g}, {y1:g}] nm; '
                             f'saved X [{left:g}, {right:g}], Y [{bottom:g}, {top:g}] nm. '
                             'Restore the manifest image region and rebuild if these settings were unintended. '
                             'A deliberately larger region needs density data covering that entire region.')
        xs, ys = left+(np.arange(nx)+.5)*dx, bottom+(np.arange(ny)+.5)*dy
        mask = ((ys[:, None] >= y0) & (ys[:, None] < y1)
                & (xs[None, :] >= x0) & (xs[None, :] < x1))
    if not np.any(mask):
        raise ValueError('No density bins fall inside the selected region.')
    return mask, dx, dy


def compare_aligned_densities(measured, simulated, extent, region=None):
    """Normalize each signal's integral in the scored area, then measure RMSE.

    NRMSE = RMS(M_normalized - S_normalized) / RMS(S_normalized).
    Overall signal strength is removed; no translation, rotation, background
    subtraction, or width fitting is performed. Zero-signal comparisons are
    unavailable rather than assigned zero error.
    """
    measured, simulated = np.asarray(measured, float), np.asarray(simulated, float)
    if measured.ndim != 2 or measured.shape != simulated.shape or not measured.size:
        raise ValueError('Measured and simulated density must use the same nonempty pixel grid.')
    mask, dx, dy = density_region_mask(measured.shape, extent, region)
    m, s = measured[mask], simulated[mask]
    if not np.isfinite(m).all() or not np.isfinite(s).all() or np.any(m < 0) or np.any(s < 0):
        raise ValueError('Density in the scored area must be finite and nonnegative.')
    if not np.any(m > 0):
        raise ValueError('No measured signal in the scored area.')
    if not np.any(s > 0):
        raise ValueError('No simulated signal in the scored area.')
    # Peak pre-scaling avoids overflow, and cancels in integral normalization.
    m = m / np.max(m)
    s = s / np.max(s)
    m /= m.sum() * dx * dy
    s /= s.sum() * dx * dy
    residual = m - s
    rmse = float(np.sqrt(np.mean(residual**2)))
    reference_rms = float(np.sqrt(np.mean(s**2)))
    measured_view = np.full(measured.shape, np.nan)
    simulated_view = np.full(simulated.shape, np.nan)
    measured_view[mask], simulated_view[mask] = m, s
    return dict(nrmse_percent=100*rmse/reference_rms, rmse=rmse,
                scored_bins=int(mask.sum()), pixel_x_nm=dx, pixel_y_nm=dy,
                measured=measured_view, simulated=simulated_view,
                residual=measured_view-simulated_view, extent=tuple(extent))


def compare_aligned_rgb(measured, simulated, extent, region=None):
    """Compare linear RGB densities with one total-signal normalization per image.

    Relative channel strengths are preserved. Only overall gain is removed.
    Channel shares describe integrated signal, not perceptual color coordinates.
    Zero individual channels are valid; a zero total signal is unavailable.
    """
    measured, simulated = np.asarray(measured, float), np.asarray(simulated, float)
    if (measured.ndim != 3 or measured.shape[-1] != 3
            or measured.shape != simulated.shape or not measured.size):
        raise ValueError('Measured and simulated RGB must use the same nonempty H × W × 3 grid.')
    mask, dx, dy = density_region_mask(measured.shape[:2], extent, region)
    signals, shares = [], []
    for name, signal in (('measured', measured), ('simulated', simulated)):
        values = signal[mask]
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError('RGB density in the scored area must be finite and nonnegative.')
        peak = float(np.max(values))
        if peak <= 0:
            raise ValueError(f'No {name} RGB signal in the scored area.')
        values = values / peak
        total = values.sum()
        shares.append(100 * values.sum(axis=0) / total)
        signals.append(values / (total * dx * dy))
    m, s = signals
    rmse = float(np.sqrt(np.mean((m - s)**2)))
    return dict(nrmse_percent=100 * rmse / float(np.sqrt(np.mean(s**2))), rmse=rmse,
                measured_share_percent=shares[0], simulated_share_percent=shares[1],
                share_difference_pp=shares[0] - shares[1],
                scored_bins=int(mask.sum()), pixel_x_nm=dx, pixel_y_nm=dy)
