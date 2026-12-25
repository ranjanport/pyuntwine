"""Phase 1 ("epf"): ingest input LAS/LAZ files into per-leaf-octree-voxel temp files.

Ported from untwine's epf/Epf.cpp. Each input point is assigned to a leaf voxel of a
grid sized so that, on average, no leaf holds more than ``MAX_POINTS_PER_NODE`` points;
any leaf that still ends up oversized (non-uniform density) is split further in a
second "reprocess" pass. The result is a directory of ``<level>-<x>-<y>-<z>.bin`` files
that phase 2 (pyramid.py) merges bottom-up.
"""

from __future__ import annotations

import logging
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import laspy

from . import schema
from .grid import Bounds, Grid, MAX_POINTS_PER_NODE, reprocess_level
from .tempstore import TempVoxelStore, read_points

logger = logging.getLogger(__name__)

CHUNK_SIZE = 1_000_000


@dataclass
class InputSummary:
    bounds: Bounds
    num_points: int
    has_color: bool
    has_nir: bool
    srs_wkt: str
    scale: tuple[float, float, float]
    offset: tuple[float, float, float]


def scan_inputs(input_files: Sequence[str | Path]) -> InputSummary:
    """Read headers only (no point data) to size the build up front."""
    minx = miny = minz = math.inf
    maxx = maxy = maxz = -math.inf
    total = 0
    has_color = has_nir = False
    srs_wkt = ""
    scale = offset = None

    for f in input_files:
        with laspy.open(str(f)) as reader:
            h = reader.header
            minx, miny, minz = (min(a, b) for a, b in zip((minx, miny, minz), h.mins))
            maxx, maxy, maxz = (max(a, b) for a, b in zip((maxx, maxy, maxz), h.maxs))
            total += h.point_count
            names = set(h.point_format.dimension_names)
            has_color = has_color or "red" in names
            has_nir = has_nir or "nir" in names
            if scale is None:
                scale = tuple(h.scales)
                offset = tuple(h.offsets)
                try:
                    crs = h.parse_crs()
                    srs_wkt = crs.to_wkt() if crs is not None else ""
                except Exception:
                    srs_wkt = ""
            elif len(input_files) > 1:
                # Use the finest scale across inputs so no file loses precision.
                scale = tuple(min(a, b) for a, b in zip(scale, h.scales))

    if len(input_files) > 1:
        # Recenter the offset on the combined bounds; scale already took the finest value.
        offset = ((minx + maxx) / 2, (miny + maxy) / 2, (minz + maxz) / 2)

    bounds = Bounds(minx, miny, minz, maxx, maxy, maxz)
    return InputSummary(bounds, total, has_color, has_nir, srs_wkt, scale, offset)


def _process_file(
    path: str | Path,
    grid: Grid,
    store: TempVoxelStore,
    scale: tuple[float, float, float],
    offset: tuple[float, float, float],
) -> None:
    with laspy.open(str(path)) as reader:
        for chunk in reader.chunk_iterator(CHUNK_SIZE):
            if len(chunk) == 0:
                continue
            arr = schema.from_laspy(chunk)
            schema.quantize(arr, scale, offset)
            keys = grid.keys(arr["X"], arr["Y"], arr["Z"])
            store.append_many(keys, arr, grid.max_level)


def _reprocess(key, path: Path, num_points: int, grid: Grid, store: TempVoxelStore) -> None:
    extra = reprocess_level(num_points)
    if extra <= 0:
        return
    sub_grid = Grid(grid.bounds, 0, level=grid.max_level + extra)
    arr = read_points(path, schema.POINT_DTYPE)
    keys = sub_grid.keys(arr["X"], arr["Y"], arr["Z"])
    store.append_many(keys, arr, sub_grid.max_level)
    path.unlink()


def run(
    input_files: Sequence[str | Path],
    temp_dir: str | Path,
    summary: InputSummary,
    cubic: bool = False,
    threads: int = 1,
) -> int:
    """Runs phases 1 (ingest) and the leaf reprocess pass. Returns the leaf grid level."""
    grid = Grid(summary.bounds, summary.num_points, level=-1, cubic=cubic)
    store = TempVoxelStore(temp_dir)

    # Largest files first, same rationale as untwine's Epf::run(): with multiple
    # threads, this keeps the slowest file from being the last one started.
    sorted_files = sorted(input_files, key=lambda f: Path(f).stat().st_size, reverse=True)

    def process_one(f):
        logger.info("Processing %s", f)
        _process_file(f, grid, store, summary.scale, summary.offset)

    if threads > 1 and len(sorted_files) > 1:
        with ThreadPoolExecutor(max_workers=threads) as pool:
            # list() to force exceptions in worker threads to surface here.
            list(pool.map(process_one, sorted_files))
    else:
        for f in sorted_files:
            process_one(f)
    store.close_all()

    point_size = schema.POINT_DTYPE.itemsize
    oversized = [
        (k, p, n) for k, p, n in store.leaf_files(point_size) if n > MAX_POINTS_PER_NODE
    ]

    def reprocess_one(item):
        key, path, n = item
        logger.info("Reprocessing oversized voxel %s (%d points)", key, n)
        _reprocess(key, path, n, grid, store)

    if threads > 1 and len(oversized) > 1:
        with ThreadPoolExecutor(max_workers=threads) as pool:
            list(pool.map(reprocess_one, oversized))
    else:
        for item in oversized:
            reprocess_one(item)
    store.close_all()

    return grid.max_level
