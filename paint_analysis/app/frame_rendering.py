"""Individual-localization frame colors, independent of density rendering."""

import numpy as np
from matplotlib.colors import Normalize


def render_frame_map(locs, info, disp_px_size_nm, blur_method, min_blur_width,
                     viewport_nm=None, *, colormap="turbo"):
    """Prepare every finite localization in the viewport without averaging frames.

    The render arguments match the density renderer for the shared zoom worker.
    Pixel size and blur do not affect the point display. Frame limits come from
    the entire input table, so zooming does not change the meaning of a color.
    """
    if "frame" not in locs.columns:
        raise ValueError("Color by frame requires a localization table with a frame column.")
    pixelsize = float(info[0]["Pixelsize"])
    full_extent = (0.0, float(info[0]["Width"]) * pixelsize,
                   0.0, float(info[0]["Height"]) * pixelsize)
    extent = full_extent
    if viewport_nm is not None:
        x0, x1, y0, y1 = viewport_nm
        clipped = (max(0.0, min(x0, x1)), min(full_extent[1], max(x0, x1)),
                   max(0.0, min(y0, y1)), min(full_extent[3], max(y0, y1)))
        if clipped[1] > clipped[0] and clipped[3] > clipped[2]:
            extent = clipped

    chunks = []
    frame_min, frame_max = np.inf, -np.inf
    for start in range(0, len(locs), 250_000):
        chunk = locs.iloc[start:start + 250_000]
        frames = chunk["frame"].to_numpy(dtype=float)
        finite_frames = np.isfinite(frames)
        if finite_frames.any():
            frame_min = min(frame_min, float(frames[finite_frames].min()))
            frame_max = max(frame_max, float(frames[finite_frames].max()))
        x = chunk["x"].to_numpy(dtype=float) * pixelsize
        y = chunk["y"].to_numpy(dtype=float) * pixelsize
        keep = (finite_frames & np.isfinite(x) & np.isfinite(y)
                & (x >= extent[0]) & (x <= extent[1])
                & (y >= extent[2]) & (y <= extent[3]))
        if keep.any():
            chunks.append(np.column_stack((x[keep], y[keep], frames[keep])))
    if not np.isfinite(frame_min):
        raise ValueError("Color by frame requires at least one finite frame number.")
    points = np.concatenate(chunks) if chunks else np.empty((0, 3))
    return {
        "result_type": "map", "color_mode": "Frame", "frame_colormap": colormap,
        "frame_points": points, "frame_limits": (frame_min, frame_max),
        "extent": extent, "viewport_nm": viewport_nm, "n_rendered": len(points),
        "disp_px_size_nm": float(disp_px_size_nm),
    }


def draw_frame_map(axis, result):
    """Draw actual frame-valued points on a black, spatially calibrated map."""
    # The background supplies the same extent/image-based navigation contract
    # as density maps, without allocating a full-resolution density image.
    axis.imshow(np.zeros((1, 1, 3)), extent=result["extent"], origin="lower",
                interpolation="nearest", aspect="equal")
    low, high = result["frame_limits"]
    norm = Normalize(low if low != high else low - 0.5,
                     high if low != high else high + 0.5)
    points = result["frame_points"]
    return axis.scatter(points[:, 0], points[:, 1], c=points[:, 2],
                        cmap=result["frame_colormap"], norm=norm, s=2,
                        linewidths=0, rasterized=True)
