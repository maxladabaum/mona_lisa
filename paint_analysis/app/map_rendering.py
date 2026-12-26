"""Shared Picasso density rendering and viewport geometry for map colors."""

from typing import Any

import numpy as np
import pandas as pd


def render_picasso_map(
    locs: pd.DataFrame,
    info: list[dict[str, Any]],
    disp_px_size_nm: float,
    blur_method: str,
    min_blur_width: float,
    viewport_nm: tuple[float, float, float, float] | None = None,
) -> dict[str, Any]:
    from picasso import render

    blur = None if blur_method == "none" else blur_method
    pixelsize = float(info[0]["Pixelsize"])
    if viewport_nm is None:
        viewport = None
        extent = (0.0, float(info[0]["Width"]) * pixelsize, 0.0, float(info[0]["Height"]) * pixelsize)
    else:
        x0_nm, x1_nm, y0_nm, y1_nm = viewport_nm
        x_min_nm = max(0.0, min(x0_nm, x1_nm))
        x_max_nm = min(float(info[0]["Width"]) * pixelsize, max(x0_nm, x1_nm))
        y_min_nm = max(0.0, min(y0_nm, y1_nm))
        y_max_nm = min(float(info[0]["Height"]) * pixelsize, max(y0_nm, y1_nm))
        if x_max_nm <= x_min_nm or y_max_nm <= y_min_nm:
            viewport = None
            extent = (0.0, float(info[0]["Width"]) * pixelsize, 0.0, float(info[0]["Height"]) * pixelsize)
        else:
            viewport = ((y_min_nm / pixelsize, x_min_nm / pixelsize), (y_max_nm / pixelsize, x_max_nm / pixelsize))
            extent = (x_min_nm, x_max_nm, y_min_nm, y_max_nm)

    n_rendered, image = render.render(
        locs,
        info,
        viewport=viewport,
        blur_method=blur,
        min_blur_width=float(min_blur_width),
        disp_px_size=float(disp_px_size_nm),
    )
    return {
        "result_type": "map",
        "image": np.asarray(image, dtype=float),
        "extent": extent,
        "viewport_nm": viewport_nm,
        "n_rendered": int(n_rendered),
        "disp_px_size_nm": float(disp_px_size_nm),
        "blur_method": blur_method,
        "min_blur_width": float(min_blur_width),
    }

