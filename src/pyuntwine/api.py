"""Public library entry point: ``pyuntwine.build(...)``."""

from __future__ import annotations

import logging
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from . import epf, pyramid, schema
from .copc_writer import CopcWriter

logger = logging.getLogger(__name__)


@dataclass
class BuildOptions:
    a_srs: str | None = None
    """Assign (override) the output spatial reference, e.g. ``"EPSG:32644"``."""
    cube: bool = True
    """Use a cubic (equal-sided) leaf grid, expanded from the data's bounds to the longest
    axis, rather than one that follows the data's native aspect ratio. This matches
    untwine's own CLI default (``--cube`` defaults to true there) and matters a lot for
    elongated inputs (e.g. a narrow flight-line/corridor survey): a non-cubic grid splits
    the short axes just as many times as the long one, which fragments the octree into far
    more, smaller nodes than necessary and noticeably bloats the compressed output."""
    seed: int | None = None
    """Seed for the LOD-sampling RNG, for reproducible builds."""
    temp_dir: str | None = None
    """Where to put intermediate per-voxel files. Defaults to a temp dir next to the output."""
    keep_temp_dir: bool = False
    """Keep the temp dir around after the build for debugging."""
    threads: int = 1
    """Number of worker threads for reprocessing oversized leaves in epf.py, and for
    processing all octree nodes at a given depth concurrently in pyramid.py (nodes at
    the same depth never depend on each other, only on the depth below). Defaults to
    1 (sequential) -- untwine's own CLI doesn't expose a thread count at all, so
    there's no "real" default to match. See also ``reader_threads``, which controls
    reading/ingesting input files specifically -- the two are independent."""
    reader_threads: int = 1
    """Number of worker threads for reading/ingesting input LAS/LAZ files in epf.py.
    Kept separate from ``threads`` because reading is I/O- and decompression-bound
    rather than CPU-bound like the pyramid build, so the right thread count for each
    isn't necessarily the same. A single large input file is split into
    ``reader_threads`` point-range chunks (each opened and seeked independently) so
    this still helps even when there's only one input file -- splitting *across*
    files alone would be a no-op in that (common) case."""


def _resolve_wkt(a_srs: str | None, fallback_wkt: str) -> str:
    if not a_srs:
        return fallback_wkt
    from pyproj import CRS

    return CRS.from_user_input(a_srs).to_wkt()


def build(
    input_files: Sequence[str | Path],
    output_path: str | Path,
    options: BuildOptions | None = None,
) -> None:
    """Builds a single-file COPC point cloud at ``output_path`` from one or more LAS/LAZ files.

    This is a pure-Python port of untwine's algorithm: input points are assigned to
    leaf octree voxels (epf.py), then merged bottom-up into the final octree with
    level-of-detail decimation at every level (pyramid.py), and written out as a COPC
    file via copclib (copc_writer.py).
    """
    options = options or BuildOptions()
    input_files = [str(f) for f in input_files]
    output_path = str(output_path)
    if not input_files:
        raise ValueError("No input files given.")

    logger.info("Scanning %d input file(s)", len(input_files))
    summary = epf.scan_inputs(input_files)
    if summary.num_points == 0:
        raise ValueError("Input files contain no points.")

    wkt = _resolve_wkt(options.a_srs, summary.srs_wkt)
    fmt_id = schema.point_format_id(summary.has_color, summary.has_nir)

    if options.cube:
        from .grid import cubify

        summary.bounds = cubify(summary.bounds)

    temp_dir = options.temp_dir or tempfile.mkdtemp(prefix="pyuntwine-")
    Path(temp_dir).mkdir(parents=True, exist_ok=True)
    try:
        logger.info(
            "Ingesting %d points into leaf voxels (temp dir: %s)",
            summary.num_points,
            temp_dir,
        )
        level = epf.run(
            input_files,
            temp_dir,
            summary,
            cubic=options.cube,
            threads=options.threads,
            reader_threads=options.reader_threads,
        )
        logger.info("Leaf grid level: %d", level)

        from .tempstore import TempVoxelStore

        store = TempVoxelStore(temp_dir)
        writer = CopcWriter(
            output_path,
            summary.bounds,
            summary.scale,
            summary.offset,
            fmt_id,
            wkt,
        )
        try:
            logger.info("Building octree pyramid")
            pyramid.run(
                store,
                schema.POINT_DTYPE,
                summary.bounds,
                writer,
                seed=options.seed,
                threads=options.threads,
            )
        finally:
            writer.close()
    finally:
        if not options.keep_temp_dir:
            shutil.rmtree(temp_dir, ignore_errors=True)

    logger.info("Wrote %s", output_path)
