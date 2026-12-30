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
import numpy as np

from . import schema
from .grid import Bounds, Grid, MAX_POINTS_PER_NODE, reprocess_level
from .tempstore import TempVoxelStore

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


def _process_range(
    path: str | Path,
    grid: Grid,
    store: TempVoxelStore,
    scale: tuple[float, float, float],
    offset: tuple[float, float, float],
    start: int,
    count: int,
) -> None:
    """Same as _process_file, but reads only points [start, start + count).

    Used by --reader-thread to split a single (possibly huge) file into several
    independently-read ranges: each worker opens its own laspy reader, so this gets
    real parallel decompression, not just parallelism across separate files. LAS/LAZ
    support point-indexed seeking (laspy's LazBackend.seek), so this works for both.
    """
    with laspy.open(str(path)) as reader:
        if start:
            reader.seek(start)
        remaining = count
        while remaining > 0:
            chunk = reader.read_points(min(CHUNK_SIZE, remaining))
            if len(chunk) == 0:
                break
            arr = schema.from_laspy(chunk)
            schema.quantize(arr, scale, offset)
            keys = grid.keys(arr["X"], arr["Y"], arr["Z"])
            store.append_many(keys, arr, grid.max_level)
            remaining -= len(chunk)


def _file_point_count(path: str | Path) -> int:
    with laspy.open(str(path)) as reader:
        return reader.header.point_count


def _plan_read_tasks(
    files_with_counts: list[tuple[str | Path, int]], reader_threads: int
) -> list[tuple[str | Path, int, int]]:
    """Splits file(s) into roughly ``reader_threads`` equal-sized (path, start, count)
    read tasks, so a single large file benefits from --reader-thread just as much as
    many separate files do -- without this, "--reader-thread N" would be a no-op
    whenever there's only one input file, which for a single giant LAS/LAZ (the
    common case this was added for) is exactly when it matters most.
    """
    total = sum(c for _, c in files_with_counts)
    if reader_threads <= 1 or total == 0:
        return [(f, 0, c) for f, c in files_with_counts]

    target = max(1, -(-total // reader_threads))  # ceil(total / reader_threads)
    tasks: list[tuple[str | Path, int, int]] = []
    for f, count in files_with_counts:
        start = 0
        remaining = count
        while remaining > 0:
            n = min(target, remaining)
            tasks.append((f, start, n))
            start += n
            remaining -= n
    return tasks


def _reprocess(
    key, path: Path, num_points: int, grid: Grid, store: TempVoxelStore
) -> None:
    extra = reprocess_level(num_points)
    if extra <= 0:
        return
    sub_grid = Grid(grid.bounds, 0, level=grid.max_level + extra)

    # Stream through the oversized voxel in bounded chunks rather than reading it
    # all in one array. A voxel needing reprocessing can easily be several million
    # points (tens-hundreds of MB) on its own; with --threads N running up to N of
    # these concurrently, loading each one whole multiplies that by N and is exactly
    # what caused real-world OOMs (dense survey data regularly produces several such
    # voxels at once -- there's nothing exotic about it).
    with open(path, "rb") as f:
        while True:
            arr = np.fromfile(f, dtype=schema.POINT_DTYPE, count=CHUNK_SIZE)
            if len(arr) == 0:
                break
            keys = sub_grid.keys(arr["X"], arr["Y"], arr["Z"])
            store.append_many(keys, arr, sub_grid.max_level)
    path.unlink()


def run(
    input_files: Sequence[str | Path],
    temp_dir: str | Path,
    summary: InputSummary,
    cubic: bool = False,
    threads: int = 1,
    reader_threads: int = 1,
) -> int:
    """Runs phases 1 (ingest) and the leaf reprocess pass. Returns the leaf grid level."""
    grid = Grid(summary.bounds, summary.num_points, level=-1, cubic=cubic)
    store = TempVoxelStore(temp_dir)

    # Largest files first, same rationale as untwine's Epf::run(): with multiple
    # threads, this keeps the slowest file from being the last one started.
    sorted_files = sorted(
        input_files, key=lambda f: Path(f).stat().st_size, reverse=True
    )

    if reader_threads > 1:
        counts = [_file_point_count(f) for f in sorted_files]
        tasks = _plan_read_tasks(list(zip(sorted_files, counts)), reader_threads)
        logger.info(
            "Reading %d input file(s) as %d range(s) with %d reader thread(s)",
            len(sorted_files),
            len(tasks),
            reader_threads,
        )
        with ThreadPoolExecutor(max_workers=reader_threads) as pool:
            futures = [
                pool.submit(
                    _process_range,
                    f,
                    grid,
                    store,
                    summary.scale,
                    summary.offset,
                    start,
                    count,
                )
                for f, start, count in tasks
            ]
            # list() to force exceptions in worker threads to surface here.
            list(f.result() for f in futures)
    else:
        for f in sorted_files:
            logger.info("Processing %s", f)
            _process_file(f, grid, store, summary.scale, summary.offset)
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
