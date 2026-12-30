"""Leaf-level octree grid assignment, ported from untwine's epf/Grid.{hpp,cpp}."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .voxelkey import VoxelKey

# untwine: epf/EpfTypes.hpp
MAX_POINTS_PER_NODE = 100_000


@dataclass(frozen=True)
class Bounds:
    minx: float
    miny: float
    minz: float
    maxx: float
    maxy: float
    maxz: float

    def as_tuple(self) -> tuple[float, float, float, float, float, float]:
        return (self.minx, self.miny, self.minz, self.maxx, self.maxy, self.maxz)


def cubify(bounds: Bounds) -> Bounds:
    """Expands ``bounds`` to a cube anchored at its min corner, sized to its longest axis.

    Ported from untwine's prep/FilePrep.cpp::determineBounds(). This -- not anything
    inside Grid itself -- is what "--cube" actually does: for a long, thin input (e.g. a
    narrow flight-line survey), gridding the data's tight native bounds directly would
    split every axis the same number of times regardless of how little that axis
    actually varies, fragmenting the octree into far more (and far smaller) nodes than
    a cubic grid would. Must be applied once, before building the Grid, and the same
    (now-cubic) bounds must be used for the rest of the build (pyramid.py's VoxelInfo
    math included) -- it's not a Grid-internal concern.
    """
    side = max(
        bounds.maxx - bounds.minx, bounds.maxy - bounds.miny, bounds.maxz - bounds.minz
    )
    return Bounds(
        bounds.minx,
        bounds.miny,
        bounds.minz,
        bounds.minx + side,
        bounds.miny + side,
        bounds.minz + side,
    )


def calc_level(bounds: Bounds, num_points: int, cubic: bool) -> int:
    xside = bounds.maxx - bounds.minx
    yside = bounds.maxy - bounds.miny
    zside = bounds.maxz - bounds.minz
    side = max(xside, yside, zside)

    level = 0
    n = float(num_points)
    while n > MAX_POINTS_PER_NODE:
        if cubic:
            if xside >= side:
                n /= 2
            if yside >= side:
                n /= 2
            if zside >= side:
                n /= 2
        else:
            n /= 8
        side /= 2
        level += 1
    return level


class Grid:
    """Divides ``bounds`` into a ``2**level`` cube grid and maps points to leaf voxels."""

    def __init__(
        self, bounds: Bounds, num_points: int, level: int = -1, cubic: bool = False
    ):
        self.bounds = bounds
        if level == -1:
            level = calc_level(bounds, num_points, cubic)
        self.reset_level(level)

    def reset_level(self, level: int) -> None:
        # Need at least level 1 or sampling breaks (matches untwine).
        self.max_level = max(level, 1)
        self.grid_size = 2**self.max_level
        self.xsize = (self.bounds.maxx - self.bounds.minx) / self.grid_size
        self.ysize = (self.bounds.maxy - self.bounds.miny) / self.grid_size
        self.zsize = (self.bounds.maxz - self.bounds.minz) / self.grid_size

    def keys(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Vectorized leaf-voxel assignment. Returns an (n, 3) int64 array of (xi, yi, zi)."""
        xi = np.floor((x - self.bounds.minx) / self.xsize).astype(np.int64)
        yi = np.floor((y - self.bounds.miny) / self.ysize).astype(np.int64)
        zi = np.floor((z - self.bounds.minz) / self.zsize).astype(np.int64)
        np.clip(xi, 0, self.grid_size - 1, out=xi)
        np.clip(yi, 0, self.grid_size - 1, out=yi)
        np.clip(zi, 0, self.grid_size - 1, out=zi)
        return np.stack([xi, yi, zi], axis=1)

    def key(self, x: float, y: float, z: float) -> VoxelKey:
        xi, yi, zi = self.keys(np.array([x]), np.array([y]), np.array([z]))[0]
        return VoxelKey(self.max_level, int(xi), int(yi), int(zi))


def reprocess_level(num_points: int) -> int:
    """Extra subdivision levels for a leaf voxel that ended up with too many points.

    Ported from untwine's epf/Reprocessor.cpp: assumes each level roughly quarters
    (not eighths) the point count of an overloaded cell, since the distribution
    within it is assumed to be non-uniform.
    """
    return max(0, math.ceil(math.log2(num_points / MAX_POINTS_PER_NODE) / 2))
