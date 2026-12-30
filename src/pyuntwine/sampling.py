"""Level-of-detail point selection for one octree node's eight children.

Ported from untwine's bu/VoxelInfo.hpp and bu/Processor.cpp::sample(). To build the
point set for voxel ``pk`` from its 8 children, every not-yet-hoisted child point is
given a random priority (a shuffle), then placed into a fine sub-grid of ``pk``
(``CELL_COUNT`` cells along the longest axis); the first point (in shuffle order) to
land in a sub-grid cell is *accepted* into ``pk``'s own point set, everything else is
*rejected* and stays with its child -- rejected points are exactly what gets written
out as that child's final, decimated node content.
"""

from __future__ import annotations

import math

import numpy as np

from .grid import Bounds
from .voxelkey import ROOT, VoxelKey

# untwine: untwine/Common.hpp
CELL_COUNT = 128

_SQRT3 = math.sqrt(3)


def voxel_bounds(
    key: VoxelKey, bounds: Bounds
) -> tuple[float, float, float, float, float, float]:
    cells = 2**key.d
    xwidth = (bounds.maxx - bounds.minx) / cells
    ywidth = (bounds.maxy - bounds.miny) / cells
    zwidth = (bounds.maxz - bounds.minz) / cells
    minx = bounds.minx + key.x * xwidth
    miny = bounds.miny + key.y * ywidth
    minz = bounds.minz + key.z * zwidth
    return minx, miny, minz, minx + xwidth, miny + ywidth, minz + zwidth


def sample(
    sources_by_direction: dict[int, list[np.ndarray]],
    key: VoxelKey,
    bounds: Bounds,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray]]:
    """Returns ``(accepted, accepted_owner, rejected_by_direction)``.

    ``accepted`` bubbles up to become part of ``key``'s own point pool; ``accepted_owner``
    is the originating direction (0-7) of each accepted point, so a caller that must
    guarantee some minimal content for a given child (see pyramid.py) can reclaim one of
    its points even if every one of its points happened to be accepted.
    ``rejected_by_direction[d]`` is what octant ``d`` (0-7) keeps for its own node.
    """
    arrays = []
    owners = []
    for direction, chunks in sources_by_direction.items():
        for arr in chunks:
            arrays.append(arr)
            owners.append(np.full(len(arr), direction, dtype=np.int8))

    points = np.concatenate(arrays)
    owner = np.concatenate(owners)
    n = len(points)

    minx, miny, minz, maxx, maxy, maxz = voxel_bounds(key, bounds)
    max_width = max(maxx - minx, maxy - miny, maxz - minz)
    spacing = max_width / CELL_COUNT
    # Use a finer grid than the final target spacing since we're selecting points for
    # the (coarser) parent level -- matches VoxelInfo's ctor.
    if key != ROOT:
        spacing *= 1.5
    cell_width = spacing / _SQRT3

    gi = np.floor((points["X"] - minx) / cell_width).astype(np.int64)
    gj = np.floor((points["Y"] - miny) / cell_width).astype(np.int64)
    gk = np.floor((points["Z"] - minz) / cell_width).astype(np.int64)
    # Packs (i, j, k) into one sortable id. 21 bits/axis comfortably covers the cell
    # counts possible here (a few hundred to a few thousand per axis).
    grid_id = (gi << 42) | (gj << 21) | gk

    perm = rng.permutation(n)
    shuffled_ids = grid_id[perm]
    # np.unique's returned indices are the first occurrence, in input order, of each
    # unique value -- i.e. exactly the first (highest-priority) point per grid cell.
    _, first_of_shuffled = np.unique(shuffled_ids, return_index=True)
    accepted_idx = perm[first_of_shuffled]

    accepted_mask = np.zeros(n, dtype=bool)
    accepted_mask[accepted_idx] = True

    accepted = points[accepted_mask]
    accepted_owner = owner[accepted_mask]
    rejected_mask = ~accepted_mask
    rejected_points = points[rejected_mask]
    rejected_owner = owner[rejected_mask]

    rejected_by_direction = {
        d: rejected_points[rejected_owner == d] for d in sources_by_direction
    }
    return accepted, accepted_owner, rejected_by_direction
