"""Octree voxel addressing, ported from untwine's VoxelKey.hpp."""

from __future__ import annotations

from typing import NamedTuple


class VoxelKey(NamedTuple):
    """An octree node address: depth ``d`` and integer grid position ``x, y, z``."""

    d: int
    x: int
    y: int
    z: int

    def child(self, direction: int) -> "VoxelKey":
        return VoxelKey(
            self.d + 1,
            (self.x << 1) | (direction & 0x1),
            (self.y << 1) | ((direction >> 1) & 0x1),
            (self.z << 1) | ((direction >> 2) & 0x1),
        )

    def children(self) -> tuple["VoxelKey", ...]:
        return tuple(self.child(i) for i in range(8))

    def parent(self) -> "VoxelKey":
        return VoxelKey(max(self.d - 1, 0), self.x >> 1, self.y >> 1, self.z >> 1)

    def __str__(self) -> str:
        return f"{self.d}-{self.x}-{self.y}-{self.z}"

    @classmethod
    def from_string(cls, s: str) -> "VoxelKey":
        d, x, y, z = (int(v) for v in s.split("-"))
        return cls(d, x, y, z)


ROOT = VoxelKey(0, 0, 0, 0)
