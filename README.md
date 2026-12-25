# pyuntwine

A pure-Python port of [untwine](https://github.com/hobuinc/untwine): builds a
[COPC](https://copc.io) (Cloud Optimized Point Cloud) octree from one or more
LAS/LAZ files, usable as a library -- no compiled `untwine`/PDAL binary required.

untwine's octree-build *algorithm* (leaf assignment, level-of-detail decimation,
octree merge) is ported faithfully from its C++ sources. The COPC binary container
itself (LAZ chunk compression, chunk table, hierarchy page) is **not** reimplemented
from scratch -- that's delegated to [`copclib`](https://pypi.org/project/copclib/),
the reference C++/Python library for exactly that, published by the same org (Hobu)
that maintains untwine. See [Architecture](#architecture) for why, and
[Known limitations](#known-limitations) for what that trade-off costs.

---

## User guide

### Install

```bash
pip install pyuntwine
# or, inside this workspace:
uv sync
```

### Quick start -- as a library

```python
import pyuntwine

pyuntwine.build(
    ["input1.laz", "input2.laz"],
    "output.copc.laz",
    pyuntwine.BuildOptions(a_srs="EPSG:32644"),
)
```

### Quick start -- CLI

```bash
pyuntwine -i input.laz -o output.copc.laz --a_srs EPSG:32644 --threads 8 -v
```

| flag | meaning |
|---|---|
| `-i / --input` | Input LAS/LAZ file or directory (repeatable; a directory expands to its `*.laz`/`*.las` files) |
| `-o / --output` | Output `.copc.laz` path |
| `--a_srs` | Assign/override the output CRS, e.g. `EPSG:32644` |
| `--cube` / `--no-cube` | Cubic vs native-aspect-ratio leaf grid (default: cubic, see below) |
| `--seed` | RNG seed for the LOD sampling pass, for reproducible builds |
| `--threads N` | Worker threads (default: 1 / sequential) |
| `-v / --verbose` | Progress logging |

### `BuildOptions` reference (library API)

| field | default | meaning |
|---|---|---|
| `a_srs` | `None` | Assign/override the output CRS (any string `pyproj.CRS.from_user_input` accepts) |
| `cube` | `True` | Expand the bounding box to a cube (longest axis) before gridding. **Matters a lot** for elongated inputs -- see the cube pitfall below. Matches untwine's own CLI default. |
| `seed` | `None` | RNG seed for LOD sampling. Each octree node gets its own independent, deterministic sub-stream (via `numpy.random.SeedSequence.spawn`), so results don't depend on `threads`. |
| `temp_dir` | `None` (auto) | Where per-leaf-voxel intermediate files go. Set `keep_temp_dir=True` to inspect them after a build. |
| `keep_temp_dir` | `False` | Keep the temp dir instead of deleting it on completion/error -- useful for debugging the ingest phase. |
| `threads` | `1` | See [Threading](#threading) below. |

### The cube pitfall (read this if your output is much bigger than expected)

If your point cloud is **elongated** -- a narrow flight-line/corridor survey is the
common case, where one axis can be 50-150x longer than another -- building with
`cube=False` will split the short axes exactly as many times as the long one. That
fragments the octree into vastly more, much smaller nodes than necessary, which in
turn compresses far worse (LAZ's per-chunk predictive coding needs a reasonably
sized, coherent run of points to do well). Leave `cube=True` (the default) unless you
have a specific reason not to.

### Troubleshooting: "it opens in PDAL / `pdal info` but not in QGIS (or another COPC-aware viewer)"

This happened to us and is worth knowing about: `copclib.FileWriter` does **not**
auto-populate the COPC info VLR's `center_x/y/z` / `halfsize` / `spacing` fields --
they default to zero and silently stay zero unless set explicitly. A generic reader
that just walks the LAZ chunk table (as `pdal info`/`translate` does) won't notice.
A reader that uses COPC's spatial index to place nodes in the world (QGIS's point
cloud provider, Potree, CloudCompare's COPC loader) will compute every node's
bounding box as a degenerate point at the origin and render nothing. `copc_writer.py`
sets these explicitly from the build bounds; if you ever see this symptom again after
modifying the writer, check that fix is still in place first.

### Output format notes

- Single-file COPC only (see [Known limitations](#known-limitations)).
- Point format is chosen automatically: 6 (no color), 7 (RGB), or 8 (RGB + NIR),
  based on whether any input file has color/NIR dimensions.
- Carried-through dimensions: X/Y/Z, intensity, return number/count, classification,
  classification flags (synthetic/key point/withheld/overlap), scan direction flag,
  edge of flight line, scanner channel, user data, scan angle, point source ID, GPS
  time, RGB, NIR. Custom/extra dimensions are **not** carried through (v1 limitation).
- Point-count is exactly conserved: every input point ends up in exactly one octree
  node (verified in every test run against `sum(node.point_count for node in all_nodes)`).

---

## Developer guide

### Architecture

The build is two phases, matching untwine's own `epf`/`bu` split, plus a container
writer:

```
schema.py, voxelkey.py, grid.py      -- shared types (point dtype, octree keys, leaf grid)
        |
epf.py            -- phase 1 ("epf"): ingest -> per-leaf-voxel temp files on disk
        |
sampling.py       -- the per-node LOD decimation step, used by:
pyramid.py        -- phase 2 ("bu"): bottom-up octree merge, calls sampling.py,
                     hands each finished node's points to a NodeWriter
        |
copc_writer.py    -- the NodeWriter: packs raw LAS point-record bytes and hands
                     them to copclib, which compresses and writes the COPC container
        |
api.py, cli.py    -- public entry points (`pyuntwine.build()`, the `pyuntwine` CLI)
```

Rough mapping to the upstream C++ sources (useful when cross-referencing behavior):

| pyuntwine | untwine C++ |
|---|---|
| `voxelkey.py` | `untwine/VoxelKey.hpp` |
| `grid.py` | `epf/Grid.{hpp,cpp}`, `epf/Reprocessor.cpp`, `prep/FilePrep.cpp::determineBounds()` |
| `epf.py` | `epf/Epf.cpp`, `epf/FileProcessor.cpp` |
| `tempstore.py` | `epf/BufferCache.{hpp,cpp}`, `epf/Writer.{hpp,cpp}` (simplified -- see below) |
| `sampling.py` | `bu/VoxelInfo.hpp`, the `sample()` half of `bu/Processor.cpp` |
| `pyramid.py` | `bu/PyramidManager.cpp`, `bu/BuPyramid.cpp`, the rest of `bu/Processor.cpp` |
| `copc_writer.py` | `bu/CopcSupport.cpp` (but see below -- this one's a deliberate rewrite, not a port) |

### Deliberate deviations from the C++ original

These are the places where this port does *not* do what the C++ does line-for-line,
and why:

1. **No zero-point placeholder nodes.** untwine's hierarchy format allows a node
   entry with `pointCount == 0` (offset/size also 0) purely to keep an ancestor
   chain connected when a node has nothing of its own to write but a descendant
   still needs a path down to it. `copclib.FileWriter.AddNode` rejects empty point
   data outright -- there's no equivalent. `pyramid.py`'s `_process_parent` works
   around this: a child already flagged `must_write` is never hoisted (hoisting
   would empty it out with nothing to reclaim), and if its own decimation pass would
   otherwise leave it with zero points, one point is reclaimed back from what would
   have been promoted to the parent (or, failing that, duplicated from whatever was
   just written into one of *its* children). This is the single trickiest piece of
   this port -- if you touch the hoist/`must_write`/reclaim logic, re-verify tree
   connectivity (see [Validating changes](#validating-changes)) before anything else.
2. **In-memory, not a buffer-pool/thread-queue pipeline.** `epf/BufferCache.cpp` and
   `epf/Writer.cpp` exist in C++ to bound memory and open-file-descriptor count
   across a producer/consumer thread pool. `tempstore.py` gets the same two bounds
   more simply (numpy lets you append whole chunks at once; a small LRU cache of
   open file handles bounds descriptors) without needing the C++ version's
   machinery. The trade-off: `pyramid.py` loads *all* leaf files into memory at once
   for the merge phase, rather than streaming through a bounded buffer pool -- fine
   for the dataset sizes this has been tested against, but a real scaling limit for
   anything leaf-voxel-count-wise enormous (see [Known limitations](#known-limitations)).
3. **GPS-time sort, ported but easy to miss.** `bu/Processor.cpp::sortChunk()`
   sorts each node's points by GPS time immediately before compressing. This was
   missed in an early version of this port and was responsible for a ~25-30%
   compression regression vs. real untwine on real (non-random) survey data --
   LAZ's delta coding benefits enormously from a temporally/spatially coherent point
   order; uniformly random synthetic test data mostly hides this, which is why it
   slipped through initial validation. `copc_writer.py::add_node` does the sort now.
4. **Cube bounds expansion lives in `grid.cubify()`, called from `api.build()`**, not
   inside `Grid` itself -- matching where untwine actually does it
   (`prep/FilePrep.cpp::determineBounds()`, *before* `Grid` is ever constructed), not
   where you might expect it (`Grid::calcLevel`'s `cubic` parameter only affects a
   point-count-per-level heuristic; it was never what made `--cube` reshape anything).
5. **COPC info VLR fields set explicitly.** See the troubleshooting note above --
   `copc_writer.py.__init__` sets `center_x/y/z`, `halfsize`, `spacing` from the
   build bounds, mirroring `bu/CopcSupport.cpp::writeHeader()`'s math, because
   `copclib` does not do this on its own.

### Threading

`threads` adds thread-level parallelism within one process (not multi-process or
distributed):

- **`epf.py`**: multiple input files, and the oversized-leaf reprocessing pass, run
  across a `ThreadPoolExecutor`. `tempstore.TempVoxelStore` is lock-protected since
  every worker shares it.
- **`pyramid.py`**: all octree nodes at the same depth are processed concurrently --
  they only depend on the depth below, which is already resolved by the time a wave
  starts. Each node gets its own RNG sub-stream from `SeedSequence.spawn()`, so
  output is identical regardless of `threads` or scheduling order.
- **`copc_writer.py`**: the actual write has to be serialized (one output file, one
  underlying `copclib.FileWriter`) -- but the expensive numpy work (GPS-time sort,
  byte-packing) happens *outside* that lock, so the lock doesn't eat the parallelism
  gained in `pyramid.py`. Only the brief stats-update + `AddNode` call is serialized.

There's no "correct" default to match -- untwine's own CLI doesn't expose a thread
count at all (it hardcodes its internal pool sizes). `threads=1` is the default here
so behavior is maximally predictable out of the box.

### Validating changes

There's no automated test suite yet (see [Known limitations](#known-limitations)).
The approach used throughout this port's development, roughly in order of how much
confidence each step buys you:

1. **Structural self-consistency**, via `copclib.FileReader`: open the output,
   `GetAllNodes()`, and check (a) `sum(n.point_count for n in nodes) ==
   header.point_count` (no points gained or lost) and (b) every non-root node's
   `key.GetParent()` is also present in the node set (no orphaned subtrees --
   this is the check that would have caught the `must_write` bug above).
2. **Independent reader**, via the PDAL CLI (`pdal info --summary file.copc.laz`,
   reader `readers.copc`): catches anything `copclib`'s own round-trip would miss
   just by construction (it wrote the file, of course it can read it back).
3. **Cross-check against real untwine**, if `bin/untwine` (or any build of the
   upstream C++ project) is available: build the *same* input with both, then
   compare via `copclib` -- node count, nodes-per-depth histogram, and
   bytes-per-point are the three numbers that actually catch regressions. A
   structurally-identical node count/depth histogram with a large bytes/point gap
   points at compression (see deviation #3 above); a wildly different node count at
   gridding/structure (see deviation #4 above).
4. **Representative test data matters more than volume.** A few million uniformly
   random synthetic points will NOT catch a compression regression (see deviation
   #3) or most structural issues tied to aspect ratio (see deviation #4) -- those
   only show up with either real survey data or synthetic data deliberately shaped
   like it (a long, thin "corridor", a dense cluster plus sparse isolated outliers
   to force the hoist/reprocess paths, etc).

### Known limitations

- **COPC output only** -- no multi-file EPT directory output (untwine supports
  both; this port only targets the single-file COPC path).
- **No extra/custom dimension passthrough** -- only the fixed set of common LAS
  dimensions listed above is carried through.
- **Single-process, in-memory pyramid build** -- see deviation #2 above. Leaf voxels
  are capped at ~100k points each (`grid.MAX_POINTS_PER_NODE`), but all of them are
  held in memory at once during the merge phase. `threads` parallelizes CPU work
  within that one process; it does not change this memory bound.
- **No automated tests** -- see [Validating changes](#validating-changes) for the
  manual methodology to use until that changes.

### Contributing

If you're porting more of untwine's behavior (extra dims, EPT output, etc.), start
by reading the matching C++ file from the table above -- the Untwine source tree
this was ported from is a normal reference, not something exotic (clone
`github.com/hobuinc/untwine`, tag `1.5.1` is what this was ported against). Keep
new behavior aligned with [Validating changes](#validating-changes) rather than
just "it imports and doesn't crash" -- most of the real bugs found during this
port's development were silent (wrong file size, wrong rendering) rather than
exceptions.

---

## License

GPL-3.0-or-later, same as upstream untwine (see `LICENSE`).
