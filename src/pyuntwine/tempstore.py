"""On-disk per-octree-leaf point buffers.

untwine's epf stage (epf/BufferCache.{hpp,cpp}, epf/Writer.{hpp,cpp}) uses a pool of
fixed-size memory buffers and worker threads to flush full buffers to per-voxel temp
files, bounding both memory and open-file-descriptor use. We get the same two bounds
more simply: points are appended straight to disk through a small LRU cache of open
file handles, and buffering in memory is unnecessary since numpy lets us append whole
chunks at once.
"""

from __future__ import annotations

import os
import re
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np

from .voxelkey import VoxelKey

_FILE_RE = re.compile(r"^(\d+)-(\d+)-(\d+)-(\d+)\.bin$")

# Matches untwine's limit on simultaneously-open output files (epf/EpfTypes.hpp
# NumWriters/MaxBuffers govern the same concern there).
DEFAULT_MAX_OPEN_FILES = 512


class TempVoxelStore:
    """Appends point records to ``<tempdir>/<level>-<x>-<y>-<z>.bin`` files."""

    def __init__(
        self, directory: str | Path, max_open_files: int = DEFAULT_MAX_OPEN_FILES
    ):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._max_open = max_open_files
        self._handles: "OrderedDict[VoxelKey, object]" = OrderedDict()
        # Guards _handles: with --threads > 1, epf.py processes multiple input files
        # (or reprocess tasks) concurrently, and they all share this one store.
        self._lock = threading.Lock()

    def _path(self, key: VoxelKey) -> Path:
        return self.directory / f"{key}.bin"

    def _handle(self, key: VoxelKey):
        h = self._handles.get(key)
        if h is not None:
            self._handles.move_to_end(key)
            return h
        if len(self._handles) >= self._max_open:
            _, old = self._handles.popitem(last=False)
            old.close()
        h = open(self._path(key), "ab")
        self._handles[key] = h
        return h

    def append(self, key: VoxelKey, arr: np.ndarray) -> None:
        if len(arr) == 0:
            return
        with self._lock:
            self._handle(key).write(arr.tobytes())

    def append_many(self, keys: np.ndarray, arr: np.ndarray, level: int) -> None:
        """Group ``arr`` by the (x, y, z) rows of ``keys`` and append each group."""
        order = np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))
        sorted_keys = keys[order]
        sorted_arr = arr[order]
        boundaries = (
            np.nonzero(np.any(np.diff(sorted_keys, axis=0) != 0, axis=1))[0] + 1
        )
        starts = np.concatenate(([0], boundaries))
        ends = np.concatenate((boundaries, [len(sorted_arr)]))
        for start, end in zip(starts, ends):
            xi, yi, zi = sorted_keys[start]
            self.append(
                VoxelKey(level, int(xi), int(yi), int(zi)), sorted_arr[start:end]
            )

    def close_all(self) -> None:
        with self._lock:
            for h in self._handles.values():
                h.close()
            self._handles.clear()

    def delete(self, key: VoxelKey) -> None:
        path = self._path(key)
        if path.exists():
            path.unlink()

    def leaf_files(self, point_size: int) -> list[tuple[VoxelKey, Path, int]]:
        """List all ``*.bin`` files currently in the temp dir, with their point counts."""
        out = []
        for name in os.listdir(self.directory):
            m = _FILE_RE.match(name)
            if not m:
                continue
            d, x, y, z = (int(g) for g in m.groups())
            path = self.directory / name
            size = path.stat().st_size
            out.append((VoxelKey(d, x, y, z), path, size // point_size))
        return out


def read_points(path: Path, dtype: np.dtype) -> np.ndarray:
    return np.fromfile(path, dtype=dtype)
