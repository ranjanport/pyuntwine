"""Writes octree nodes out as a COPC (Cloud Optimized Point Cloud) LAZ file.

untwine hand-rolls the COPC container (chunk table, hierarchy EVLR, VLRs) in
bu/CopcSupport.cpp on top of lazperf. We instead delegate that binary-format work to
``copclib`` -- the same project's own C++/Python library for reading and writing COPC
-- and focus the port on the algorithm (epf.py, sampling.py, pyramid.py) rather than
re-deriving a LAZ chunk encoder. Points are packed into raw LAS point-record bytes
ourselves (schema.pack_records, mirroring untwine's fillPointBuf) and handed to
copclib uncompressed; copclib compresses and places each node.
"""

from __future__ import annotations

import threading

import numpy as np

try:
    import copclib
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "pyuntwine's COPC writer requires the 'copclib' package. Install it with "
        "`pip install copclib`."
    ) from exc

from . import schema
from .grid import Bounds
from .sampling import CELL_COUNT
from .voxelkey import VoxelKey


class CopcWriter:
    def __init__(
        self,
        path: str,
        bounds: Bounds,
        scale: tuple[float, float, float],
        offset: tuple[float, float, float],
        point_format_id: int,
        wkt: str = "",
    ):
        self.bounds = bounds
        self.scale = scale
        self.offset = offset
        self.point_format_id = point_format_id

        config = copclib.CopcConfigWriter(point_format_id, scale, offset, wkt or "")
        self._writer = copclib.FileWriter(path, config)

        # copclib does NOT fill these in on its own -- they default to (0, 0, 0) /
        # 0 / 0 and stay that way unless set explicitly, which produces a file that
        # PDAL's generic point reader will still happily read (it just walks the
        # chunk table) but that silently fails to render in anything using the COPC
        # spatial index (e.g. QGIS's point cloud provider), since every node's
        # computed bounding box collapses to a degenerate point at the origin.
        # untwine computes these from the same (possibly cubified) bounds used to
        # build the octree -- see bu/CopcSupport.cpp::writeHeader().
        info = self._writer.copc_config.copc_info
        info.center_x = (bounds.maxx + bounds.minx) / 2
        info.center_y = (bounds.maxy + bounds.miny) / 2
        info.center_z = (bounds.maxz + bounds.minz) / 2
        info.halfsize = (bounds.maxx - bounds.minx) / 2
        info.spacing = 2 * info.halfsize / CELL_COUNT

        self._point_count = 0
        self._points_by_return = [0] * 15
        self._min = [float("inf")] * 3
        self._max = [float("-inf")] * 3
        # Guards everything below: with --threads > 1, pyramid.py runs
        # _process_parent for every node at a given octree depth concurrently, and
        # they all call add_node() on this one writer/one output file. The sort and
        # byte-packing above are pure numpy and run unlocked (releasing the GIL, so
        # they genuinely overlap across threads); only the actual stats update and
        # copclib write -- both cheap relative to that -- are serialized.
        self._lock = threading.Lock()

    def add_node(self, key: VoxelKey, points: np.ndarray) -> None:
        n = len(points)
        if n == 0:
            # copclib has no notion of a zero-point placeholder node (unlike
            # untwine's own COPC writer); callers must never ask for one, since an
            # empty node here would either crash (copclib rejects empty data) or,
            # worse, silently vanish and orphan any real descendants written under
            # this key. If this fires, it's a bug in the octree build, not here.
            raise RuntimeError(f"Refusing to write an empty COPC node for {key}.")

        # untwine sorts each node's points by GPS time before compressing
        # (bu/Processor.cpp::sortChunk, called from createChunk). LAZ's per-field
        # predictive coding (X/Y/Z, intensity, scan angle, ...) compresses an ordered,
        # temporally-coherent run of points far better than an arbitrary one -- this
        # is the single biggest lever on output size, independent of how good the
        # octree structure itself is.
        order = np.argsort(points["GpsTime"], kind="stable")
        points = points[order]
        raw = schema.pack_records(points, self.scale, self.offset, self.point_format_id)
        copc_key = copclib.VoxelKey(key.d, key.x, key.y, key.z)

        with self._lock:
            self._update_stats(points)
            self._writer.AddNode(
                copc_key, copclib.VectorChar(raw), copclib.VoxelKey(0, 0, 0, 0)
            )

    def _update_stats(self, points: np.ndarray) -> None:
        self._point_count += len(points)
        for axis, name in enumerate(("X", "Y", "Z")):
            col = points[name]
            self._min[axis] = min(self._min[axis], float(col.min()))
            self._max[axis] = max(self._max[axis], float(col.max()))
        returns, counts = np.unique(
            np.clip(points["ReturnNumber"], 1, 15), return_counts=True
        )
        for r, c in zip(returns, counts):
            self._points_by_return[int(r) - 1] += int(c)

    def close(self) -> None:
        header = self._writer.copc_config.las_header
        if self._point_count:
            header.min = copclib.Vector3(*self._min)
            header.max = copclib.Vector3(*self._max)
            header.points_by_return = self._points_by_return
        self._writer.Close()
