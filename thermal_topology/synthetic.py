"""Deterministic parameterized generators for thermal topology patterns."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


PATTERNS = ("U", "H", "V", "L", "X", "T", "I", "M")


@dataclass(frozen=True)
class SyntheticSample:
    mask: np.ndarray
    pattern: str
    parent_id: str
    seed: int
    physical_size: tuple[float, float]
    k_matrix: float
    k_metal: float

    @property
    def conductivity(self) -> np.ndarray:
        return np.where(self.mask, self.k_metal, self.k_matrix)


def _line(
    mask: np.ndarray,
    start: tuple[float, float],
    end: tuple[float, float],
    width: float,
) -> None:
    ny, nx = mask.shape
    y, x = np.mgrid[(0.5 / ny):(1.0):(1.0 / ny),
                    (0.5 / nx):(1.0):(1.0 / nx)]
    ax, ay = start
    bx, by = end
    dx, dy = bx - ax, by - ay
    length2 = max(dx * dx + dy * dy, 1e-30)
    t = np.clip(((x - ax) * dx + (y - ay) * dy) / length2, 0.0, 1.0)
    distance2 = (x - (ax + t * dx)) ** 2 + (y - (ay + t * dy)) ** 2
    mask |= distance2 <= (0.5 * width) ** 2


def d4_transform(array: np.ndarray, index: int) -> np.ndarray:
    """Apply one of four rotations, optionally followed by a reflection."""
    if not 0 <= index < 8:
        raise ValueError("D4 transform index must be in [0, 7]")
    transformed = np.rot90(array, index % 4)
    if index >= 4:
        transformed = np.fliplr(transformed)
    return np.ascontiguousarray(transformed)


def canonicalize_d4(mask: np.ndarray) -> tuple[np.ndarray, int]:
    variants = [(d4_transform(mask, i).tobytes(), i) for i in range(8)]
    _, index = min(variants, key=lambda item: item[0])
    return d4_transform(mask, index), index


def generate_pattern(
    pattern: str,
    *,
    resolution: int = 64,
    seed: int = 0,
    parent_id: str | None = None,
    augment_d4: bool = True,
    k_matrix: float = 1.0,
    k_metal: float = 401.0,
) -> SyntheticSample:
    pattern = pattern.upper()
    if pattern not in PATTERNS:
        raise ValueError(f"unknown pattern {pattern!r}")
    if resolution < 16:
        raise ValueError("resolution must be at least 16")
    rng = np.random.default_rng(seed)
    width = float(rng.uniform(0.08, 0.24))
    offset = float(rng.uniform(-0.18, 0.18))
    mask = np.zeros((resolution, resolution), dtype=bool)

    if pattern == "U":
        if rng.random() > 0.5:
            mask[:] = True
    elif pattern == "H":
        _line(mask, (0.0, 0.5 + offset), (1.0, 0.5 + offset), width)
    elif pattern == "V":
        _line(mask, (0.5 + offset, 0.0), (0.5 + offset, 1.0), width)
    elif pattern == "L":
        corner = (0.5 + offset, 0.5 - offset)
        _line(mask, (0.0, corner[1]), corner, width)
        _line(mask, corner, (corner[0], 0.0), width)
    elif pattern == "X":
        _line(mask, (0.0, 0.5 + offset), (1.0, 0.5 + offset), width)
        _line(mask, (0.5 - offset, 0.0), (0.5 - offset, 1.0), width)
    elif pattern == "T":
        junction = (0.5 + offset, 0.5 - offset)
        _line(mask, (0.0, junction[1]), (1.0, junction[1]), width)
        _line(mask, junction, (junction[0], 0.0), width)
    elif pattern == "I":
        radius = float(rng.uniform(0.10, 0.25))
        y, x = np.mgrid[:resolution, :resolution]
        cx = resolution * (0.5 + offset * 0.5)
        cy = resolution * (0.5 - offset * 0.5)
        mask |= (x - cx) ** 2 + (y - cy) ** 2 <= (radius * resolution) ** 2
    else:
        for _ in range(int(rng.integers(2, 5))):
            start = tuple(rng.uniform(-0.1, 1.1, size=2))
            end = tuple(rng.uniform(-0.1, 1.1, size=2))
            _line(mask, start, end, float(rng.uniform(0.05, 0.16)))

    if augment_d4:
        mask = d4_transform(mask, int(rng.integers(0, 8)))
    aspect = float(np.exp(rng.uniform(-0.35, 0.35)))
    return SyntheticSample(
        mask=mask,
        pattern=pattern,
        parent_id=parent_id or f"synthetic-{seed:08d}",
        seed=seed,
        physical_size=(aspect, 1.0),
        k_matrix=float(k_matrix),
        k_metal=float(k_metal),
    )
