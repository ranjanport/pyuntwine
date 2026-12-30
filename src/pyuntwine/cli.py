"""Command-line interface mirroring untwine's ``-i/-o/--a_srs/...`` flags."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .api import BuildOptions, build


def _expand_inputs(inputs: list[str]) -> list[str]:
    files: list[str] = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            files.extend(
                str(f) for f in sorted(p.glob("*.laz")) + sorted(p.glob("*.las"))
            )
        else:
            files.append(item)
    return files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pyuntwine", description="Build a COPC point cloud from LAS/LAZ files."
    )
    parser.add_argument(
        "-i",
        "--input",
        dest="inputs",
        action="append",
        required=True,
        help="Input LAS/LAZ file or directory (repeatable).",
    )
    parser.add_argument("-o", "--output", required=True, help="Output .copc.laz path.")
    parser.add_argument(
        "--a_srs", default=None, help="Assign an output SRS, e.g. EPSG:32644."
    )
    parser.add_argument(
        "--cube",
        dest="cube",
        action="store_true",
        default=True,
        help="Use a cubic leaf grid (default, matches untwine's own CLI default).",
    )
    parser.add_argument(
        "--no-cube",
        dest="cube",
        action="store_false",
        help="Use a non-cubic grid that follows the data's native aspect ratio instead.",
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="RNG seed for LOD sampling."
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        metavar="N",
        help="Worker threads for reprocessing oversized leaves and building the "
        "octree pyramid (default: 1, sequential). Nodes at the same octree depth "
        "are processed concurrently; the final COPC write is still serialized. "
        "Independent of --reader-thread.",
    )
    parser.add_argument(
        "--reader-thread",
        dest="reader_threads",
        type=int,
        default=1,
        metavar="N",
        help="Worker threads for reading/ingesting input LAS/LAZ files (default: 1, "
        "sequential). A single large file is split into N point-range chunks, each "
        "read with its own independent decompressor, so this helps even with just "
        "one input file. Independent of --threads.",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    if args.threads < 1:
        parser.error("--threads must be >= 1")
    if args.reader_threads < 1:
        parser.error("--reader-thread must be >= 1")

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    build(
        _expand_inputs(args.inputs),
        args.output,
        BuildOptions(
            a_srs=args.a_srs,
            cube=args.cube,
            seed=args.seed,
            threads=args.threads,
            reader_threads=args.reader_threads,
        ),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
