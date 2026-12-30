"""Point representation used throughout the build, and conversion to/from on-disk formats.

Input points (any LAS/LAZ point format) are normalized into a single structured numpy
dtype carrying real-world (already-quantized) X/Y/Z plus the dimensions untwine keeps.
Output points are packed into the raw LAS point-record layout for COPC point formats
6 (no color), 7 (color) or 8 (color + NIR) -- see untwine's bu/Processor.cpp fillPointBuf().
"""

from __future__ import annotations

import numpy as np

# Scan angle in LAS point formats >= 6 is stored as a raw int16 in units of 0.006 degrees.
SCAN_ANGLE_UNIT = 0.006

# Intermediate, in-memory/on-disk representation. Used for both leaf temp files and
# in-flight octree node buffers.
POINT_DTYPE = np.dtype(
    [
        ("X", "<f8"),
        ("Y", "<f8"),
        ("Z", "<f8"),
        ("Intensity", "<u2"),
        ("ReturnNumber", "u1"),
        ("NumberOfReturns", "u1"),
        ("Classification", "u1"),
        ("Synthetic", "u1"),
        ("KeyPoint", "u1"),
        ("Withheld", "u1"),
        ("Overlap", "u1"),
        ("ScanDirectionFlag", "u1"),
        ("EdgeOfFlightLine", "u1"),
        ("ScannerChannel", "u1"),
        ("UserData", "u1"),
        ("ScanAngle", "<i2"),
        ("PointSourceId", "<u2"),
        ("GpsTime", "<f8"),
        ("Red", "<u2"),
        ("Green", "<u2"),
        ("Blue", "<u2"),
        ("Nir", "<u2"),
    ]
)


def point_format_id(has_color: bool, has_nir: bool) -> int:
    if has_nir:
        return 8
    if has_color:
        return 7
    return 6


def _get(points, name: str, dtype, default=0) -> np.ndarray:
    n = len(points)
    if name in points.point_format.dimension_names:
        return np.asarray(getattr(points, name), dtype=dtype)
    return np.full(n, default, dtype=dtype)


def from_laspy(points) -> np.ndarray:
    """Convert a laspy ``PackedPointRecord``/``ScaleAwarePointRecord`` chunk to ``POINT_DTYPE``."""
    n = len(points)
    arr = np.zeros(n, dtype=POINT_DTYPE)

    arr["X"] = np.asarray(points.x, dtype=np.float64)
    arr["Y"] = np.asarray(points.y, dtype=np.float64)
    arr["Z"] = np.asarray(points.z, dtype=np.float64)
    arr["Intensity"] = _get(points, "intensity", "<u2")
    arr["ReturnNumber"] = _get(points, "return_number", "u1")
    arr["NumberOfReturns"] = _get(points, "number_of_returns", "u1")
    arr["Classification"] = np.clip(_get(points, "classification", "<u2"), 0, 255)
    arr["Synthetic"] = _get(points, "synthetic", "u1")
    arr["KeyPoint"] = _get(points, "key_point", "u1")
    arr["Withheld"] = _get(points, "withheld", "u1")
    arr["Overlap"] = _get(points, "overlap", "u1")
    arr["ScanDirectionFlag"] = _get(points, "scan_direction_flag", "u1")
    arr["EdgeOfFlightLine"] = _get(points, "edge_of_flight_line", "u1")
    arr["ScannerChannel"] = _get(points, "scanner_channel", "u1")
    arr["UserData"] = _get(points, "user_data", "u1")
    arr["PointSourceId"] = _get(points, "point_source_id", "<u2")
    arr["GpsTime"] = _get(points, "gps_time", "<f8")

    if "scan_angle" in points.point_format.dimension_names:
        arr["ScanAngle"] = np.asarray(points.scan_angle, dtype="<i2")
    else:
        rank = _get(points, "scan_angle_rank", "<f8")
        arr["ScanAngle"] = np.round(rank / SCAN_ANGLE_UNIT).astype("<i2")

    arr["Red"] = _get(points, "red", "<u2")
    arr["Green"] = _get(points, "green", "<u2")
    arr["Blue"] = _get(points, "blue", "<u2")
    arr["Nir"] = _get(points, "nir", "<u2")

    return arr


def quantize(
    arr: np.ndarray,
    scale: tuple[float, float, float],
    offset: tuple[float, float, float],
) -> None:
    """Snap X/Y/Z to the values that will actually be written to the output file.

    This must happen before computing octree voxel keys so that sampling decisions are
    made on the same coordinates that end up on disk (matches untwine's Point::quantize).
    """
    arr["X"] = np.round((arr["X"] - offset[0]) / scale[0]) * scale[0] + offset[0]
    arr["Y"] = np.round((arr["Y"] - offset[1]) / scale[1]) * scale[1] + offset[1]
    arr["Z"] = np.round((arr["Z"] - offset[2]) / scale[2]) * scale[2] + offset[2]


_BASE_FIELDS = [
    ("X", "<i4"),
    ("Y", "<i4"),
    ("Z", "<i4"),
    ("Intensity", "<u2"),
    ("Bits", "u1"),
    ("Flags", "u1"),
    ("Classification", "u1"),
    ("UserData", "u1"),
    ("ScanAngle", "<i2"),
    ("PointSourceId", "<u2"),
    ("GpsTime", "<f8"),
]
_COLOR_FIELDS = [("Red", "<u2"), ("Green", "<u2"), ("Blue", "<u2")]
_NIR_FIELDS = [("Nir", "<u2")]


def record_dtype(fmt_id: int) -> np.dtype:
    fields = list(_BASE_FIELDS)
    if fmt_id in (7, 8):
        fields += _COLOR_FIELDS
    if fmt_id == 8:
        fields += _NIR_FIELDS
    return np.dtype(fields)


def pack_records(
    arr: np.ndarray,
    scale: tuple[float, float, float],
    offset: tuple[float, float, float],
    fmt_id: int,
) -> np.ndarray:
    """Pack ``POINT_DTYPE`` rows into raw LAS point-record bytes (as an int8 view).

    Mirrors untwine's bu/Processor.cpp fillPointBuf().
    """
    n = len(arr)
    rec = np.zeros(n, dtype=record_dtype(fmt_id))

    rec["X"] = np.round((arr["X"] - offset[0]) / scale[0])
    rec["Y"] = np.round((arr["Y"] - offset[1]) / scale[1])
    rec["Z"] = np.round((arr["Z"] - offset[2]) / scale[2])

    rec["Intensity"] = arr["Intensity"]
    rec["Bits"] = (arr["ReturnNumber"] & 0xF) | ((arr["NumberOfReturns"] & 0xF) << 4)
    rec["Flags"] = (
        (arr["Synthetic"] & 0x1)
        | ((arr["KeyPoint"] & 0x1) << 1)
        | ((arr["Withheld"] & 0x1) << 2)
        | ((arr["Overlap"] & 0x1) << 3)
        | ((arr["ScannerChannel"] & 0x3) << 4)
        | ((arr["ScanDirectionFlag"] & 0x1) << 6)
        | ((arr["EdgeOfFlightLine"] & 0x1) << 7)
    )
    rec["Classification"] = arr["Classification"]
    rec["UserData"] = arr["UserData"]
    rec["ScanAngle"] = arr["ScanAngle"]
    rec["PointSourceId"] = arr["PointSourceId"]
    rec["GpsTime"] = arr["GpsTime"]

    if fmt_id in (7, 8):
        rec["Red"] = arr["Red"]
        rec["Green"] = arr["Green"]
        rec["Blue"] = arr["Blue"]
    if fmt_id == 8:
        rec["Nir"] = arr["Nir"]

    return rec.view(np.int8)
