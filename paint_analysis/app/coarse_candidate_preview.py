"""Interactive, display-only inspection of cached coarse origami candidates."""
from __future__ import annotations

import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.path import Path


class CoarseCandidatePreview:
    def __init__(self, figure, regions, density, contrast, extent, labels,
                 threshold, bin_size_nm, poses=(), selected=0):
        self.regions = regions
        self.density = np.asarray(density)
        self.contrast = np.asarray(contrast)
        self.extent = extent
        self.threshold = threshold
        self.bin_size_nm = bin_size_nm
        self.poses = poses
        self.contour = None
        self.selected = None
        self.overview, self.detail = figure.subplots(1, 2)
        self.corners = []
        for index, region in enumerate(regions):
            pose = poses[index] if index < len(poses) else {}
            if "corners_nm" in pose:
                corners = np.asarray(pose["corners_nm"])
            else:
                # Old archives and density-only picking have no saved template pose.
                low = np.min(region, axis=0) - bin_size_nm
                high = np.max(region, axis=0) + bin_size_nm
                corners = np.array([low, [high[0], low[1]], high, [low[0], high[1]]])
            self.corners.append(corners)

        # Scale from selected signal so an unusually bright aggregate cannot
        # make all the other candidates invisible. This never changes detection.
        signal = self.density[np.asarray(labels) >= 0]
        if not len(signal):
            signal = self.density[self.density > 0]
        self.vmax = max(float(np.quantile(signal, 0.99)) if len(signal) else 1.0, 1e-12)
        image = self.overview.imshow(
            self.density.T, extent=extent, origin="lower", cmap="magma",
            interpolation="nearest", aspect="equal", vmin=0, vmax=self.vmax,
        )
        figure.colorbar(image, ax=self.overview, shrink=0.82,
                        label="Smoothed localizations / bin (display clipped)")
        self.outlines = PolyCollection(self.corners, facecolors="none",
                                       edgecolors="#67e8f9", linewidths=1.0)
        self.overview.add_collection(self.outlines)
        self.highlight = PolyCollection([], facecolors="none", edgecolors="#fde047", linewidths=2)
        self.overview.add_collection(self.highlight)
        self.labels = []
        for index, corners in enumerate(self.corners):
            top = corners[np.argmax(corners[:, 1])]
            self.labels.append(self.overview.annotate(
                f"C{index + 1}", top, xytext=(3, 4), textcoords="offset points",
                color="#a5f3fc", fontsize=7,
                bbox=dict(facecolor="#111827", edgecolor="none", alpha=0.7, pad=1),
            ))
        self.overview.set(xlim=extent[:2], ylim=extent[2:],
                          xlabel="x position (nm)", ylabel="y position (nm)",
                          title=f"{len(regions):,} Step 1 candidates · {bin_size_nm:g} nm bins\n"
                                "Click a footprint or label to inspect; yellow = selected")
        if len(regions):
            self.select(min(max(int(selected), 0), len(regions) - 1))
        else:
            self.detail.text(0.5, 0.5, "No Step 1 candidates found", ha="center", va="center",
                             transform=self.detail.transAxes)
            self.detail.set_axis_off()

    def show_threshold(self, visible):
        if self.contour is not None:
            self.contour.remove()
            self.contour = None
        if visible and self.contrast.size and np.nanmin(self.contrast) < self.threshold < np.nanmax(self.contrast):
            x0, x1, y0, y1 = self.extent
            nx, ny = self.density.shape
            x = x0 + (np.arange(nx) + 0.5) * (x1 - x0) / nx
            y = y0 + (np.arange(ny) + 0.5) * (y1 - y0) / ny
            if nx > 1 and ny > 1:
                self.contour = self.overview.contour(x, y, self.contrast.T,
                    levels=[self.threshold], colors=["#22d3ee"], linewidths=0.6)

    def select(self, index):
        self.selected = index
        corners = self.corners[index]
        self.highlight.set_verts([corners])
        for number, label in enumerate(self.labels):
            label.set_color("#fde047" if number == index else "#a5f3fc")
        points = np.asarray(self.regions[index])
        pose = self.poses[index] if index < len(self.poses) else {}
        template = np.asarray(pose.get("template_points_nm", np.empty((0, 2))))
        geometry = np.vstack((points, corners, template))
        low, high = np.min(geometry, axis=0), np.max(geometry, axis=0)
        half_span = max(float(np.max(high - low)) / 2, self.bin_size_nm) + 2 * self.bin_size_nm
        center = (low + high) / 2
        low, high = center - half_span, center + half_span
        axis = self.detail
        axis.clear()
        axis.set_facecolor("#0b0b15")
        # Crop the cached raster before drawing the zoom, avoiding a second
        # full-size image allocation on large ROIs.
        x0, x1, y0, y1 = self.extent
        spacing = np.array([(x1 - x0) / self.density.shape[0],
                            (y1 - y0) / self.density.shape[1]])
        start = np.maximum(np.floor((low - [x0, y0]) / spacing).astype(int), 0)
        stop = np.minimum(np.ceil((high - [x0, y0]) / spacing).astype(int), self.density.shape)
        if np.all(stop > start):
            crop = self.density[start[0]:stop[0], start[1]:stop[1]]
            origin = np.array([x0, y0]) + start * spacing
            end = np.array([x0, y0]) + stop * spacing
            axis.imshow(crop.T, extent=(origin[0], end[0], origin[1], end[1]),
                        origin="lower", cmap="magma", interpolation="nearest",
                        vmin=0, vmax=self.vmax, alpha=0.65)
        axis.scatter(points[:, 0], points[:, 1], s=4, color="white", alpha=0.65,
                     linewidths=0, label="Candidate localizations", rasterized=True)
        axis.add_collection(PolyCollection([corners], facecolors="none",
                                           edgecolors="#fde047", linewidths=1.2))
        if len(template):
            axis.scatter(template[:, 0], template[:, 1], s=70, facecolors="none",
                         edgecolors="#22d3ee", linewidths=1.3, label="Coarse fiducial template")
        subtitle = ("Coarse pose; Step 2 refines alignment" if len(template)
                    else "Candidate bounds; coarse template pose unavailable")
        axis.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), aspect="equal",
                 xlabel="x position (nm)", ylabel="y position (nm)",
                 title=f"C{index + 1} · {len(points):,} localizations\n{subtitle}")
        axis.legend(loc="upper right", fontsize=8, facecolor="#111827", labelcolor="white")
        axis.grid(False)

    def candidate_at(self, event):
        """Hit-test in display pixels so tiny footprints remain easy to select."""
        if event.inaxes is not self.overview or event.xdata is None or event.ydata is None:
            return None
        point = np.array([event.x, event.y])
        candidates = []
        for index, corners in enumerate(self.corners):
            screen = self.overview.transData.transform(corners)
            distance = np.linalg.norm(screen.mean(axis=0) - point)
            if (Path(corners).contains_point((event.xdata, event.ydata))
                    or distance <= 9 or self.labels[index].contains(event)[0]):
                candidates.append((distance, index))
        return min(candidates)[1] if candidates else None
