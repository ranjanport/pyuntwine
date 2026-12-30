"""Phase 2 ("bu"): bottom-up octree merge into the final COPC node set.

Ported from untwine's bu/PyramidManager.cpp, bu/Processor.cpp and bu/BuPyramid.cpp.
Starting from the leaf voxel files produced by epf.py (which may sit at different
depths, since oversized leaves get reprocessed deeper), this walks every leaf's
ancestor chain up to the root, decimating points one octree level at a time via
sampling.sample(), and hands each node's final point set to a writer.

Memory model: an OctantInfo never holds point data in memory between calls -- only
file paths and cheap size hints (from stat(), not from reading). A node's points are
read from disk only while that one node is actively being processed, and whatever
isn't written out as a finished COPC node gets written back to a new temp file for
the next level up, exactly like untwine's own writeBinOutput(). This mirrors how
untwine's C++ Processor::run() works (it reads a FileInfo's bytes on demand and
discards them once done, rather than keeping a whole octree level resident), and is
what keeps peak memory bounded by "a few nodes' worth of points" rather than "the
whole input" -- without it, pyramid.run() used to load every leaf file into memory
up front, which OOMs on large enough inputs.
"""

from __future__ import annotations

import itertools
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from . import sampling
from . import schema
from .grid import Bounds
from .tempstore import TempVoxelStore, read_points
from .voxelkey import ROOT, VoxelKey

logger = logging.getLogger(__name__)

# untwine: bu/Processor.cpp
MINIMUM_POINTS = 100
MINIMUM_TOTAL_POINTS = 1500


class NodeWriter(Protocol):
    def add_node(self, key: VoxelKey, points: np.ndarray) -> None: ...


@dataclass
class OctantInfo:
    key: VoxelKey
    source_paths: list[Path] = field(default_factory=list)
    point_counts: list[int] = field(default_factory=list)
    must_write: bool = False

    def num_points(self) -> int:
        return sum(self.point_counts)

    def has_points(self) -> bool:
        return self.num_points() > 0


def _build_merge_plan(
    leaf_keys: list[VoxelKey],
) -> tuple[list[VoxelKey], set[VoxelKey]]:
    """Returns (parents_to_process, needed_empty_placeholders), matching BuPyramid::queueWork()."""
    needed: set[VoxelKey] = set()
    parents_to_process: set[VoxelKey] = set()

    for leaf in leaf_keys:
        k = leaf
        while k != ROOT:
            k = k.parent()
            parents_to_process.add(k)
            needed.update(k.children())

    for leaf in leaf_keys:
        k = leaf
        while k != ROOT:
            needed.discard(k)
            k = k.parent()

    # Deepest parents first so a parent's children are always already resolved.
    ordered = sorted(parents_to_process, key=lambda k: -k.d)
    return ordered, needed


def _read_all(info: OctantInfo, point_dtype: np.dtype) -> np.ndarray:
    """Reads and concatenates every source file for one octant, as a single array.

    Only ever called for one node's children at a time, so this never holds more
    than that one node's own data in memory, regardless of total dataset size.
    """
    if not info.source_paths:
        return np.empty(0, dtype=point_dtype)
    if len(info.source_paths) == 1:
        return read_points(info.source_paths[0], point_dtype)
    return np.concatenate([read_points(p, point_dtype) for p in info.source_paths])


def _write_temp(directory: Path, key: VoxelKey, arr: np.ndarray) -> Path:
    """Writes one node's bubbled-up points to <directory>/<key>.bin.

    Safe to call concurrently for different keys: a pk produced here can never
    collide with another live file, since any original leaf file at this exact key
    would have had to be deleted first (oversized-leaf reprocessing in epf.py
    deletes the original file before writing its deeper children), and no two
    *different* pk's computed during this merge ever share a key either (each
    VoxelKey has exactly one parent).
    """
    path = directory / f"{key}.bin"
    arr.tofile(path)
    return path


def _delete_all(paths: list[Path]) -> None:
    for p in paths:
        try:
            os.remove(p)
        except OSError:
            pass


def _process_parent(
    pk: VoxelKey,
    children: list[OctantInfo],
    bounds: Bounds,
    writer: NodeWriter,
    rng: np.random.Generator,
    temp_dir: Path,
    point_dtype: np.dtype,
) -> OctantInfo:
    if not any(c.has_points() for c in children):
        return OctantInfo(pk)

    # Collected up front so every input file gets cleaned up exactly once at the
    # end, regardless of whether it ends up hoisted, sampled, or (for an empty
    # placeholder child) never touched at all.
    all_input_paths = [p for c in children for p in c.source_paths]

    # untwine computes both hoist thresholds against the *original* per-child point
    # counts -- counting after the fact (once some children have already been
    # emptied by hoisting) would under-count the total and over-trigger the
    # "hoist everything" branch below, silently skipping LOD decimation.
    original_counts = [c.num_points() for c in children]
    total_points = sum(original_counts)

    # Small children (and small totals) are hoisted to the parent unsampled rather
    # than spending a whole octree level decimating a handful of points. A child
    # already flagged must_write (a deeper descendant needs a path down through it)
    # is never hoisted: copclib's COPC writer -- unlike untwine's hand-rolled one --
    # cannot emit a zero-point placeholder chunk to keep such a node connected, so
    # it must instead go through real sampling below, which is guaranteed to leave
    # it with a real (non-empty) node.
    hoisted_paths: list[Path] = []
    hoisted_direction = [False] * 8

    def _hoist(i: int) -> None:
        hoisted_paths.extend(children[i].source_paths)
        children[i].source_paths = []
        hoisted_direction[i] = True

    for i, c in enumerate(children):
        if not c.must_write and original_counts[i] < MINIMUM_POINTS:
            _hoist(i)

    if total_points < MINIMUM_TOTAL_POINTS:
        for i, c in enumerate(children):
            if not c.must_write and not hoisted_direction[i]:
                _hoist(i)

    # Only now do we actually read anything off disk -- and only for children that
    # are going through real sampling, one combined array per direction.
    sources_by_direction = {
        i: [_read_all(c, point_dtype)] for i, c in enumerate(children) if c.source_paths
    }

    if sources_by_direction:
        accepted, accepted_owner, rejected_by_direction = sampling.sample(
            sources_by_direction, pk, bounds, rng
        )
    else:
        accepted = np.empty(0, dtype=schema.POINT_DTYPE)
        accepted_owner = np.empty(0, dtype=np.int8)
        rejected_by_direction = {}

    hoisted_arr = (
        np.concatenate([read_points(p, point_dtype) for p in hoisted_paths])
        if hoisted_paths
        else np.empty(0, dtype=point_dtype)
    )

    # Any non-hoisted child must be written here (its node content is whatever pk
    # rejected for it, which may legitimately be empty for everyone *except* this
    # child); reclaim one of its accepted points in that case so the node is never
    # actually empty -- see the must_write/_hoist note above for why that matters.
    keep_accepted = np.ones(len(accepted), dtype=bool)
    result = OctantInfo(pk)
    representative: np.ndarray | None = None

    for i, child in enumerate(children):
        if hoisted_direction[i]:
            continue
        content = rejected_by_direction.get(i, np.empty(0, dtype=schema.POINT_DTYPE))
        if len(content) == 0:
            candidates = np.nonzero((accepted_owner == i) & keep_accepted)[0]
            if len(candidates):
                idx = candidates[0]
                keep_accepted[idx] = False
                content = accepted[idx : idx + 1]
        if len(content) == 0:
            # This child never had any points to begin with (an empty placeholder
            # that only existed so every parent has exactly 8 children) -- nothing
            # to write and nothing downstream depends on it.
            continue
        writer.add_node(child.key, content)
        result.must_write = True
        representative = content[:1]

    accepted = accepted[keep_accepted]
    own_parts = [p for p in (accepted, hoisted_arr) if len(p)]

    if pk != ROOT and result.must_write and not own_parts:
        # Everything pk had either went straight into a child's node or was never
        # pk's own to begin with -- pk's own bubble-up pool is empty even though it
        # must still show up as a node one level further up (must_write=True). Since
        # copclib can't represent that with a zero-point placeholder, duplicate one
        # point we just wrote into a child so pk itself still has something to offer
        # when its own parent processes it. This is the only place a point can end
        # up counted at two octree levels, and only for pathologically sparse,
        # deeply isolated branches.
        own_parts = [representative]

    if pk == ROOT:
        if not own_parts:
            # Only reachable if every single point bubbling up to the root got
            # reclaimed by a child's borrow-back above -- i.e. a pathologically
            # tiny dataset spread across many octants. Fail loudly rather than
            # silently write a COPC file with no root node.
            raise RuntimeError(
                "Root node ended up with zero points after decimation; "
                "this should not happen for a non-trivial point cloud."
            )
        writer.add_node(
            pk, np.concatenate(own_parts) if len(own_parts) > 1 else own_parts[0]
        )
    elif own_parts:
        own_arr = np.concatenate(own_parts) if len(own_parts) > 1 else own_parts[0]
        path = _write_temp(temp_dir, pk, own_arr)
        result.source_paths = [path]
        result.point_counts = [len(own_arr)]

    # Every input file has now been either hoisted-and-merged, sampled, or written
    # straight into a child's node -- none of them are needed again.
    _delete_all(all_input_paths)

    return result


def run(
    store: TempVoxelStore,
    point_dtype: np.dtype,
    bounds: Bounds,
    writer: NodeWriter,
    seed: int | None = None,
    threads: int = 1,
) -> None:
    leaf_files = store.leaf_files(point_dtype.itemsize)
    if not leaf_files:
        raise RuntimeError("No temporary leaf files to build a pyramid from.")

    # Deliberately NOT reading any point data here -- only file paths and
    # stat()-based counts. Actual point data is read lazily, one node's worth at a
    # time, inside _process_parent.
    completes: dict[VoxelKey, OctantInfo] = {}
    for key, path, n in leaf_files:
        completes[key] = OctantInfo(key, source_paths=[path], point_counts=[n])

    parents_to_process, needed = _build_merge_plan(list(completes.keys()))
    for key in needed:
        completes[key] = OctantInfo(key)

    # Nodes at the same octree depth never depend on each other -- only on the
    # (already-resolved) depth below -- so each depth is a safe unit of parallelism.
    # parents_to_process is already sorted deepest-first, so same-depth runs are
    # contiguous and groupby's lazy grouping lines up correctly.
    seed_seq = np.random.SeedSequence(seed)
    child_seeds = iter(seed_seq.spawn(len(parents_to_process)))
    temp_dir = store.directory

    if threads > 1:
        with ThreadPoolExecutor(max_workers=threads) as pool:
            for _depth, group in itertools.groupby(
                parents_to_process, key=lambda k: k.d
            ):
                wave = list(group)
                futures = []
                for pk in wave:
                    children = [completes.pop(pk.child(i)) for i in range(8)]
                    rng = np.random.default_rng(next(child_seeds))
                    futures.append(
                        pool.submit(
                            _process_parent,
                            pk,
                            children,
                            bounds,
                            writer,
                            rng,
                            temp_dir,
                            point_dtype,
                        )
                    )
                for pk, fut in zip(wave, futures):
                    completes[pk] = fut.result()
                logger.debug("Processed depth %s (%d nodes)", _depth, len(wave))
    else:
        for pk in parents_to_process:
            children = [completes.pop(pk.child(i)) for i in range(8)]
            rng = np.random.default_rng(next(child_seeds))
            completes[pk] = _process_parent(
                pk, children, bounds, writer, rng, temp_dir, point_dtype
            )
            logger.debug("Processed %s", pk)
