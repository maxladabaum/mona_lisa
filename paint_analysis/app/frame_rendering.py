"""Frame colors rendered with the same pixel grid and blur as density maps."""

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import Normalize

from frame_raster import fill_frame_histogram, fill_frame_gaussians
from map_rendering import render_picasso_map


def frame_norm(limits):
    low, high = limits
    return Normalize(low if low != high else low - .5,
                     high if low != high else high + .5)


def render_frame_map(locs, info, disp_px_size_nm, blur_method, min_blur_width,
                     viewport_nm=None, *, colormap="turbo"):
    """Color each localization before applying the shared spatial render kernels.

    Overlapping RGB contributions blend; frame numbers are never averaged and
    then mapped to a new color. Contrast uses the exact Picasso density image.
    All accumulation and blurring runs on the map render worker.
    """
    from picasso import render

    if "frame" not in locs.columns:
        raise ValueError("Color by frame requires a localization table with a frame column.")
    pixel_size = float(disp_px_size_nm)
    if not np.isfinite(pixel_size) or pixel_size <= 0:
        raise ValueError("Render pixel size must be finite and positive.")
    frames = locs["frame"].to_numpy(dtype=float)
    finite = np.isfinite(frames)
    if not finite.any():
        raise ValueError("Color by frame requires at least one finite frame number.")
    limits = (float(frames[finite].min()), float(frames[finite].max()))
    # A missing frame cannot be assigned a color. Keep all other observations.
    source = locs if finite.all() else locs.loc[finite]
    result = render_picasso_map(source, info, pixel_size, blur_method,
                                min_blur_width, viewport_nm)
    x0, x1, y0, y1 = result["extent"]
    camera_pixel = float(info[0]["Pixelsize"])
    oversampling = camera_pixel / pixel_size
    x_min, x_max, y_min, y_max = np.array([x0, x1, y0, y1]) / camera_pixel
    chunks = []
    precisions = []
    for start in range(0, len(source), 250_000):
        chunk = source.iloc[start:start + 250_000]
        # Picasso's compiled setup promotes camera coordinates to float64 when
        # applying viewport offsets. Preserve that arithmetic for float32 files.
        x = chunk["x"].to_numpy(dtype=float)
        y = chunk["y"].to_numpy(dtype=float)
        # Match Picasso's strict viewport edges and coordinate arithmetic.
        keep = (x > x_min) & (x < x_max) & (y > y_min) & (y < y_max)
        if keep.any():
            chunks.append(np.column_stack((oversampling * (x[keep] - x_min),
                                           oversampling * (y[keep] - y_min),
                                           chunk["frame"].to_numpy()[keep])))
            if blur_method in {"gaussian", "gaussian_iso", "convolve"}:
                precisions.append(chunk[["lpx", "lpy"]].to_numpy()[keep])
    points = np.concatenate(chunks) if chunks else np.empty((0, 3))
    rgb = np.zeros((*result["image"].shape, 3), dtype=np.float32)
    if len(points):
        colors = colormaps[colormap](frame_norm(limits)(points[:, 2]))[:, :3]
        if blur_method in {"gaussian", "gaussian_iso"}:
            widths = oversampling * np.maximum(np.concatenate(precisions), min_blur_width)
            if blur_method == "gaussian_iso":
                widths[:] = widths.mean(axis=1, keepdims=True)
            fill_frame_gaussians(rgb, points[:, 0], points[:, 1], widths[:, 0],
                                 widths[:, 1], colors, render._DRAW_MAX_SIGMA)
        else:
            fill_frame_histogram(rgb, points[:, 0], points[:, 1], colors)
            if blur_method in {"smooth", "convolve"}:
                widths = (np.ones(2) if blur_method == "smooth" else
                          oversampling * np.maximum(np.median(np.concatenate(precisions), axis=0),
                                                    min_blur_width))
                for channel in range(3):
                    rgb[:, :, channel] = render._fftconvolve(rgb[:, :, channel], *widths)
    # Normalize color separately from density, leaving a reusable RGB image for
    # instant contrast changes. FFT roundoff outside populated pixels is black.
    density = result["image"]
    np.divide(rgb, density[:, :, None], out=rgb, where=density[:, :, None] > 0)
    rgb[density <= 0] = 0
    np.clip(rgb, 0, 1, out=rgb)
    points[:, 0] = points[:, 0] * pixel_size + x0
    points[:, 1] = points[:, 1] * pixel_size + y0
    result.update(color_mode="Frame", frame_colormap=colormap, frame_limits=limits,
                  frame_points=points, frame_rgb=rgb)
    return result


def frame_display_rgb(colors, brightness):
    """Use Density mode's luminance curve without making frame hue a dimmer.

    Multiplying sRGB colors by density darkens low-luminance palette entries
    and blended colors a second time. Instead, match magma's linear-light
    luminance at the same contrast value. Scale toward black or mix toward
    white as needed, keeping channel ordering and staying inside the RGB gamut.
    Highlights therefore become paler rather than clipping individual channels.
    Work in chunks to bound temporary memory for large render grids.
    """
    weights = np.array([.2126, .7152, .0722], dtype=np.float32)
    palette = np.asarray(colormaps["magma"](np.arange(256))[:, :3], dtype=np.float32)
    density_luminance = _srgb_to_linear(palette) @ weights
    source = np.asarray(colors).reshape(-1, 3)
    contrast = np.asarray(brightness).reshape(-1)
    output = np.empty(source.shape, dtype=np.float32)
    for start in range(0, len(source), 250_000):
        stop = start + 250_000
        level = np.clip(np.nan_to_num(contrast[start:stop], nan=0., posinf=1., neginf=0.), 0, 1)
        # Match Matplotlib's 256-entry magma lookup, including the upper endpoint.
        target = density_luminance[np.minimum((level * 256).astype(np.int32), 255)].copy()
        target[level == 0] = 0
        linear = _srgb_to_linear(np.clip(np.asarray(source[start:stop], dtype=np.float32), 0, 1))
        current = linear @ weights
        dim = np.ones_like(current)
        np.divide(target, current, out=dim, where=current > 0)
        np.minimum(dim, 1, out=dim)
        lighten = np.zeros_like(current)
        np.divide(np.maximum(target - current, 0), 1 - current,
                  out=lighten, where=current < 1)
        linear *= dim[:, None]
        linear += (1 - linear) * lighten[:, None]
        output[start:stop] = np.clip(_linear_to_srgb(linear), 0, 1)
    return output.reshape(np.shape(colors))


def _srgb_to_linear(rgb):
    return np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)


def _linear_to_srgb(rgb):
    return np.where(rgb <= .0031308, rgb * 12.92, 1.055 * rgb ** (1 / 2.4) - .055)


def draw_frame_map(axis, result, brightness=None):
    """Display the cached spatial raster; keep the colorbar in frame units."""
    if brightness is None:
        density = result["image"]
        brightness = np.clip(density / max(float(density.max()), 1.e-12), 0, 1)
    return axis.imshow(frame_display_rgb(result["frame_rgb"], brightness),
                       extent=result["extent"], origin="lower", interpolation="nearest",
                       aspect="equal", cmap=result["frame_colormap"],
                       norm=frame_norm(result["frame_limits"]))
