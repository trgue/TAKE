"""Boundary-aware Thermal Topology Pattern (BTTP) descriptors."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

try:
    from scipy import ndimage
except ImportError:  # pragma: no cover - exercised only in minimal core installs
    ndimage = None


PORT_NAMES = ("W", "E", "N", "S")
PATTERN_NAMES = ("U", "H", "V", "L", "X", "T", "I", "M")
FOUR_CONNECTED_STRUCTURE = np.array(
    [[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8
)


def canonical_pattern_label(pattern: str) -> str:
    """Merge direction-equivalent straight labels at the dataset-label layer."""
    return "S" if pattern in ("H", "V", "HV") else pattern


@dataclass(frozen=True)
class PatternSummary:
    """Minimum topology and prior information used during refinement."""

    orientation: np.ndarray
    metal_fraction: float
    voigt: float
    reuss: float
    prior_conductivity: np.ndarray
    pattern: str
    pattern_distance: float


@dataclass(frozen=True)
class TopologySummary:
    """Geometry-only fields needed by the current adaptive partitioner."""

    connectivity: np.ndarray
    boundary_coverage: np.ndarray
    metal_fraction: float
    pattern: str


@dataclass(frozen=True)
class CompactBTTPDescriptor:
    """Only the eight BTTP features and prior used by the compact predictor."""

    connectivity: np.ndarray
    voigt: float
    reuss: float
    prior_conductivity: np.ndarray

    def vector(self) -> np.ndarray:
        upper = self.connectivity[np.triu_indices(4, k=1)]
        return np.concatenate(
            [
                upper.astype(float),
                np.asarray(
                    [
                        np.log(max(self.voigt, 1e-30)),
                        np.log(max(self.reuss, 1e-30)),
                    ],
                    dtype=float,
                ),
            ]
        )


@dataclass(frozen=True)
class BTTPDescriptor:
    connectivity: np.ndarray
    boundary_coverage: np.ndarray
    orientation: np.ndarray
    metal_fraction: float
    interface_density: float
    component_count: int
    island_count: int
    voigt: float
    reuss: float
    prior_conductivity: np.ndarray
    pattern: str
    pattern_distance: float

    def vector(self) -> np.ndarray:
        upper = self.connectivity[np.triu_indices(4, k=1)]
        return np.concatenate(
            [
                upper.astype(float),
                self.boundary_coverage.astype(float),
                self.orientation[np.triu_indices(2)].astype(float),
                np.array(
                    [
                        self.metal_fraction,
                        self.interface_density,
                        float(self.component_count),
                        float(self.island_count),
                        np.log(max(self.voigt, 1e-30)),
                        np.log(max(self.reuss, 1e-30)),
                    ]
                ),
            ]
        )


@dataclass(frozen=True)
class PatternDictionary:
    names: tuple[str, ...]
    centers: np.ndarray
    mean: np.ndarray
    scale: np.ndarray

    def classify(self, descriptor: BTTPDescriptor) -> tuple[str, float]:
        vector = (descriptor.vector() - self.mean) / self.scale
        distances = np.linalg.norm(
            self.centers - vector[None, :], axis=1
        ) / np.sqrt(vector.size)
        index = int(np.argmin(distances))
        return self.names[index], float(distances[index])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            names=np.asarray(self.names),
            centers=self.centers,
            mean=self.mean,
            scale=self.scale,
        )

    @classmethod
    def load(cls, path: Path) -> "PatternDictionary":
        with np.load(path) as values:
            return cls(
                names=tuple(str(name) for name in values["names"]),
                centers=values["centers"],
                mean=values["mean"],
                scale=values["scale"],
            )


def _components(mask: np.ndarray) -> list[np.ndarray]:
    ny, nx = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    found: list[np.ndarray] = []
    for row, col in zip(*np.nonzero(mask & ~visited)):
        if visited[row, col]:
            continue
        stack = [(int(row), int(col))]
        visited[row, col] = True
        pixels: list[tuple[int, int]] = []
        while stack:
            y, x = stack.pop()
            pixels.append((y, x))
            for yy, xx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if (
                    0 <= yy < ny
                    and 0 <= xx < nx
                    and mask[yy, xx]
                    and not visited[yy, xx]
                ):
                    visited[yy, xx] = True
                    stack.append((yy, xx))
        found.append(np.asarray(pixels, dtype=int))
    return found


def _ports(component: np.ndarray, shape: tuple[int, int]) -> set[int]:
    ny, nx = shape
    result: set[int] = set()
    if np.any(component[:, 1] == 0):
        result.add(0)
    if np.any(component[:, 1] == nx - 1):
        result.add(1)
    if np.any(component[:, 0] == 0):
        result.add(2)
    if np.any(component[:, 0] == ny - 1):
        result.add(3)
    return result


def _component_ports_python(
    mask: np.ndarray,
) -> tuple[int, list[set[int]]]:
    """Fallback four-connected search that stores only component ports."""
    ny, nx = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    port_sets: list[set[int]] = []
    for row, col in zip(*np.nonzero(mask)):
        if visited[row, col]:
            continue
        stack = [(int(row), int(col))]
        visited[row, col] = True
        ports: set[int] = set()
        while stack:
            y, x = stack.pop()
            if x == 0:
                ports.add(0)
            if x == nx - 1:
                ports.add(1)
            if y == 0:
                ports.add(2)
            if y == ny - 1:
                ports.add(3)
            for yy, xx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if (
                    0 <= yy < ny
                    and 0 <= xx < nx
                    and mask[yy, xx]
                    and not visited[yy, xx]
                ):
                    visited[yy, xx] = True
                    stack.append((yy, xx))
        port_sets.append(ports)
    return len(port_sets), port_sets


@lru_cache(maxsize=32)
def _boundary_port_values(shape: tuple[int, int]) -> np.ndarray:
    ny, nx = shape
    return np.concatenate(
        (
            np.full(ny, 1, dtype=np.uint8),
            np.full(ny, 2, dtype=np.uint8),
            np.full(nx, 4, dtype=np.uint8),
            np.full(nx, 8, dtype=np.uint8),
        )
    )


def _component_ports_nonuniform(
    mask: np.ndarray,
) -> tuple[int, list[set[int]]]:
    """Component ports for a mask already known to be nonuniform."""
    if ndimage is None:
        return _component_ports_python(mask)

    labels, component_count = ndimage.label(
        mask, structure=FOUR_CONNECTED_STRUCTURE
    )
    port_bits = np.zeros(int(component_count) + 1, dtype=np.uint8)
    boundary_labels = np.concatenate(
        (labels[:, 0], labels[:, -1], labels[0, :], labels[-1, :])
    )
    np.bitwise_or.at(
        port_bits, boundary_labels, _boundary_port_values(mask.shape)
    )
    port_bits[0] = 0  # background
    port_sets = [
        {
            port
            for port, bit in enumerate((1, 2, 4, 8))
            if bits & bit
        }
        for bits in port_bits[1:]
    ]
    return int(component_count), port_sets


def _component_ports(
    mask: np.ndarray,
) -> tuple[int, list[set[int]]]:
    """Return component count and boundary ports without materializing pixels."""
    if not np.any(mask):
        return 0, []
    if np.all(mask):
        return 1, [{0, 1, 2, 3}]
    return _component_ports_nonuniform(mask)


def _orientation_tensor(mask: np.ndarray) -> np.ndarray:
    gy, gx = np.gradient(mask.astype(float))
    magnitude = np.hypot(gx, gy)
    valid = magnitude > 1e-12
    if not np.any(valid):
        return 0.5 * np.eye(2)
    # Interface tangent in Cartesian (x, y) coordinates.
    tx = -gy[valid] / magnitude[valid]
    ty = gx[valid] / magnitude[valid]
    tensor = np.array(
        [
            [np.mean(tx * tx), np.mean(tx * ty)],
            [np.mean(tx * ty), np.mean(ty * ty)],
        ]
    )
    return tensor / max(float(np.trace(tensor)), 1e-30)


def _orientation_diagonal(mask: np.ndarray) -> np.ndarray:
    """Return only the two orientation terms used by the analytical prior."""
    gy, gx = np.gradient(mask.astype(float))
    magnitude = np.hypot(gx, gy)
    valid = magnitude > 1e-12
    if not np.any(valid):
        return np.full(2, 0.5, dtype=float)
    tx = -gy[valid] / magnitude[valid]
    ty = gx[valid] / magnitude[valid]
    diagonal = np.asarray([np.mean(tx * tx), np.mean(ty * ty)], dtype=float)
    return diagonal / max(float(np.sum(diagonal)), 1e-30)


def _classify(
    port_sets: list[set[int]], fraction: float, uniform_tolerance: float = 0.01
) -> tuple[str, float]:
    if fraction <= uniform_tolerance or fraction >= 1.0 - uniform_tolerance:
        return "U", min(fraction, 1.0 - fraction)
    # A canonical BTTP cell represents exactly one connected conductor.
    # Islands matter even when they do not touch a boundary: an L-shaped
    # route plus an isolated via is a mixed topology, not an L pattern.
    if len(port_sets) != 1:
        return "M", min(1.0, 0.2 * max(len(port_sets) - 1, 1))
    ports = port_sets[0]
    # Zero-port islands and one-port dead ends are both non-spanning I cells.
    # The boundary port masks still let the CNN distinguish these subtypes.
    if len(ports) <= 1:
        return "I", 0.0
    if len(ports) == 4:
        return "X", 0.0
    if len(ports) == 3:
        return "T", 0.0
    if len(ports) == 2:
        if ports in ({0, 1}, {2, 3}):
            return ("H" if ports == {0, 1} else "V"), 0.0
        return "L", 0.0
    raise RuntimeError("unreachable BTTP port count")


def _topology_fields(
    binary: np.ndarray,
) -> tuple[int, list[set[int]], float]:
    component_count, port_sets = _component_ports(binary)
    return component_count, port_sets, float(np.mean(binary))


def _connectivity(port_sets: list[set[int]]) -> np.ndarray:
    connectivity = np.eye(4, dtype=bool)
    for ports in port_sets:
        for left in ports:
            for right in ports:
                connectivity[left, right] = True
    return connectivity


def analyze_topology(mask: np.ndarray, *, uniform_tolerance: float = 0.01) -> TopologySummary:
    """Compute only the geometry fields used by adaptive refinement."""
    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 2 or min(binary.shape) < 2:
        raise ValueError("mask must be a two-dimensional array")
    fraction = float(np.count_nonzero(binary) / binary.size)
    if fraction <= 0.0:
        return TopologySummary(
            connectivity=np.eye(4, dtype=bool),
            boundary_coverage=np.zeros(4, dtype=float),
            metal_fraction=0.0,
            pattern="U",
        )
    if fraction >= 1.0:
        return TopologySummary(
            connectivity=np.ones((4, 4), dtype=bool),
            boundary_coverage=np.ones(4, dtype=float),
            metal_fraction=1.0,
            pattern="U",
        )
    _, port_sets = _component_ports_nonuniform(binary)
    ny, nx = binary.shape
    coverage = np.array(
        [
            np.count_nonzero(binary[:, 0]) / ny,
            np.count_nonzero(binary[:, -1]) / ny,
            np.count_nonzero(binary[0, :]) / nx,
            np.count_nonzero(binary[-1, :]) / nx,
        ],
        dtype=float,
    )
    pattern, _ = _classify(port_sets, fraction, uniform_tolerance)
    return TopologySummary(
        connectivity=_connectivity(port_sets),
        boundary_coverage=coverage,
        metal_fraction=fraction,
        pattern=pattern,
    )


def compact_descriptor(
    mask: np.ndarray,
    *,
    k_matrix: float = 1.0,
    k_metal: float = 401.0,
    mixed_port_occupancy: bool = False,
) -> CompactBTTPDescriptor:
    """Compute only the eight BTTP inputs and two-dimensional analytical prior."""
    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 2 or min(binary.shape) < 2:
        raise ValueError("mask must be a two-dimensional array")
    _, port_sets, fraction = _topology_fields(binary)
    if mixed_port_occupancy:
        pattern, _ = _classify(port_sets, fraction, uniform_tolerance=0.0)
        if pattern == "M":
            port_sets = [set().union(*port_sets)]
    orientation_diagonal = _orientation_diagonal(binary)
    voigt = fraction * k_metal + (1.0 - fraction) * k_matrix
    reuss = 1.0 / (
        fraction / max(k_metal, 1e-30)
        + (1.0 - fraction) / max(k_matrix, 1e-30)
    )
    prior = reuss + (voigt - reuss) * orientation_diagonal
    return CompactBTTPDescriptor(
        connectivity=_connectivity(port_sets),
        voigt=float(voigt),
        reuss=float(reuss),
        prior_conductivity=prior,
    )


def summarize_pattern(
    mask: np.ndarray,
    *,
    k_matrix: float = 1.0,
    k_metal: float = 401.0,
) -> PatternSummary:
    """Compute only topology and prior quantities needed for refinement."""
    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 2 or min(binary.shape) < 2:
        raise ValueError("mask must be a two-dimensional array")
    _, port_sets, fraction = _topology_fields(binary)
    orientation = _orientation_tensor(binary)
    voigt = fraction * k_metal + (1.0 - fraction) * k_matrix
    reuss = 1.0 / (
        fraction / max(k_metal, 1e-30)
        + (1.0 - fraction) / max(k_matrix, 1e-30)
    )
    # Only the axis-aligned terms are used by the resistance network.  The
    # orientation cross term remains a descriptor feature, never a target.
    prior = reuss + (voigt - reuss) * np.diag(orientation)
    pattern, distance = _classify(port_sets, fraction)
    return PatternSummary(
        orientation=orientation,
        metal_fraction=fraction,
        voigt=float(voigt),
        reuss=float(reuss),
        prior_conductivity=prior,
        pattern=pattern,
        pattern_distance=float(distance),
    )


def describe_pattern(
    mask: np.ndarray,
    *,
    k_matrix: float = 1.0,
    k_metal: float = 401.0,
) -> BTTPDescriptor:
    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 2 or min(binary.shape) < 2:
        raise ValueError("mask must be a two-dimensional array")
    summary = summarize_pattern(
        binary, k_matrix=k_matrix, k_metal=k_metal
    )
    component_count, port_sets, fraction = _topology_fields(binary)
    connectivity = _connectivity(port_sets)
    coverage = np.array(
        [
            np.mean(binary[:, 0]),
            np.mean(binary[:, -1]),
            np.mean(binary[0, :]),
            np.mean(binary[-1, :]),
        ],
        dtype=float,
    )
    fraction = summary.metal_fraction
    interface_count = (
        np.count_nonzero(binary[:, 1:] != binary[:, :-1])
        + np.count_nonzero(binary[1:, :] != binary[:-1, :])
    )
    interface_density = interface_count / float(2 * binary.size)
    islands = sum(not ports for ports in port_sets)
    return BTTPDescriptor(
        connectivity=connectivity,
        boundary_coverage=coverage,
        orientation=summary.orientation,
        metal_fraction=fraction,
        interface_density=float(interface_density),
        component_count=component_count,
        island_count=int(islands),
        voigt=summary.voigt,
        reuss=summary.reuss,
        prior_conductivity=summary.prior_conductivity,
        pattern=summary.pattern,
        pattern_distance=summary.pattern_distance,
    )
