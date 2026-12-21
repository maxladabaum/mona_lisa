"""Bounded reuse of fixed localization measurements across threshold builds."""
import hashlib

import numpy as np


class ReconstructionNeighborhoods:
    """Cache geometry, not acceptance, ownership, or normalized intensities.

    Stop admitting entries when full: sequential scans larger than the budget
    should retain a useful subset instead of evicting everything on every pass.
    """
    def __init__(self, source_index, settings, max_bytes=128 * 1024**2):
        self.source_index = source_index
        self.settings = settings
        self.max_bytes = max_bytes
        self.bytes_used = 0
        self.entries = {}
        self.hits = self.misses = 0

    def validate(self, source_index, settings):
        if source_index is not self.source_index or settings != self.settings:
            raise ValueError('Cached neighborhoods belong to different source data or reconstruction settings.')

    def get(self, kind, corners, geometry, compute):
        digest = hashlib.sha256()
        for array in (corners, *geometry):
            array = np.asarray(array, dtype=np.float64)
            digest.update(str(array.shape).encode())
            digest.update(array.tobytes())
        key = (kind, digest.digest())
        if key in self.entries:
            self.hits += 1
            return self.entries[key]
        self.misses += 1
        values = compute()
        # Include conservative allowance for array/key/dictionary overhead.
        size = sum(value.nbytes + 256 for value in values) + 512
        if self.bytes_used + size <= self.max_bytes:
            for value in values:
                value.setflags(write=False)
            self.entries[key] = values
            self.bytes_used += size
        return values

    def image_points(self, corners, sites):
        from origami_composite import extract_image_points
        return self.get('image', corners, (sites,), lambda: extract_image_points(
            self.source_index.data, self.source_index, corners, self.settings, sites, return_weights=True))

    def clear(self):
        self.entries.clear()
        self.bytes_used = 0
        self.source_index = None
