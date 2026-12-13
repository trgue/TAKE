"""Network feature construction from material masks and conductivity fields."""

from __future__ import annotations

import numpy as np

try:
    from scipy.ndimage import distance_transform_cdt
except ImportError:  # Keep lightweight inference usable without SciPy.
    distance_transform_cdt = None


def resize_nearest(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    rows = np.minimum(
        (np.arange(shape[0]) * mask.shape[0] / shape[0]).astype(int),
        mask.shape[0] - 1,
    )
    cols = np.minimum(
        (np.arange(shape[1]) * mask.shape[1] / shape[1]).astype(int),
        mask.shape[1] - 1,
    )
    return mask[np.ix_(rows, cols)]


def _interface(mask: np.ndarray) -> np.ndarray:
    edge = np.zeros_like(mask, dtype=bool)
    edge[:, 1:] |= mask[:, 1:] != mask[:, :-1]
    edge[:, :-1] |= mask[:, 1:] != mask[:, :-1]
    edge[1:, :] |= mask[1:, :] != mask[:-1, :]
    edge[:-1, :] |= mask[1:, :] != mask[:-1, :]
    return edge


def _distance_to_true(source: np.ndarray) -> np.ndarray:
    """Approximate Manhattan distance with two raster scans."""
    ny, nx = source.shape
    if not np.any(source):
        return np.full((ny, nx), ny + nx, dtype=np.float32)
    if distance_transform_cdt is not None:
        return distance_transform_cdt(~source, metric="taxicab").astype(
            np.float32, copy=False
        )
    distance = np.full((ny, nx), ny + nx, dtype=np.float32)
    distance[source] = 0.0
    for y in range(ny):
        for x in range(nx):
            if y:
                distance[y, x] = min(distance[y, x], distance[y - 1, x] + 1)
            if x:
                distance[y, x] = min(distance[y, x], distance[y, x - 1] + 1)
    for y in range(ny - 1, -1, -1):
        for x in range(nx - 1, -1, -1):
            if y + 1 < ny:
                distance[y, x] = min(distance[y, x], distance[y + 1, x] + 1)
            if x + 1 < nx:
                distance[y, x] = min(distance[y, x], distance[y, x + 1] + 1)
    return distance


def _skeleton_proxy(mask: np.ndarray) -> np.ndarray:
    if not np.any(mask) or np.all(mask):
        return np.zeros_like(mask, dtype=np.float32)
    distance = _distance_to_true(~mask)
    padded = np.pad(distance, 1, mode="edge")
    maximum = np.ones_like(mask, dtype=bool)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        neighbour = padded[
            1 + dy:1 + dy + mask.shape[0],
            1 + dx:1 + dx + mask.shape[1],
        ]
        maximum &= distance >= neighbour
    return (maximum & mask & (distance > 0)).astype(np.float32)


def make_image_features(mask: np.ndarray, conductivity: np.ndarray) -> np.ndarray:
    """Return ten channels: material, log-k, interface, skeleton and ports."""
    mask = np.asarray(mask, dtype=bool)
    conductivity = np.asarray(conductivity, dtype=np.float32)
    if mask.shape != conductivity.shape:
        raise ValueError("mask and conductivity must have identical shapes")
    boundary = _interface(mask)
    distance = _distance_to_true(boundary)
    distance /= max(float(max(mask.shape)), 1.0)
    log_k = np.log(np.maximum(conductivity, 1e-30))
    # Absolute scaling is retained so a CNN-only baseline can infer material
    # contrast without receiving the analytic prior.
    log_k = np.clip(log_k / np.log(1000.0), -2.0, 2.0)
    ports = np.zeros((4, *mask.shape), dtype=np.float32)
    ports[0, :, 0] = mask[:, 0]
    ports[1, :, -1] = mask[:, -1]
    ports[2, 0, :] = mask[0, :]
    ports[3, -1, :] = mask[-1, :]
    return np.concatenate(
        [
            mask[None].astype(np.float32),
            (~mask)[None].astype(np.float32),
            log_k[None].astype(np.float32),
            distance[None],
            boundary[None].astype(np.float32),
            _skeleton_proxy(mask)[None],
            ports,
        ],
        axis=0,
    )


def make_compact_interconnect_features(
    mask: np.ndarray, conductivity: np.ndarray
) -> np.ndarray:
    """Return six non-redundant channels for Manhattan interconnect layouts.

    The retained channels are the metal and matrix masks followed by the
    W/E/N/S boundary-port masks.  Interface distance, interface indicator,
    skeleton proxy and the image-space log-conductivity channel are omitted;
    conductivity contrast remains available through the descriptor bounds and
    the analytic prior.
    """
    mask = np.asarray(mask, dtype=bool)
    conductivity = np.asarray(conductivity, dtype=np.float32)
    if mask.shape != conductivity.shape:
        raise ValueError("mask and conductivity must have identical shapes")
    ports = np.zeros((4, *mask.shape), dtype=np.float32)
    ports[0, :, 0] = mask[:, 0]
    ports[1, :, -1] = mask[:, -1]
    ports[2, 0, :] = mask[0, :]
    ports[3, -1, :] = mask[-1, :]
    return np.concatenate(
        [
            mask[None].astype(np.float32),
            (~mask)[None].astype(np.float32),
            ports,
        ],
        axis=0,
    )


def make_compact_interconnect_features_with_log_conductivity(
    mask: np.ndarray, conductivity: np.ndarray
) -> np.ndarray:
    """Compact features plus the per-pixel normalized log conductivity.

    Channel order is metal mask, dielectric mask, log-k, then W/E/N/S ports.
    The log-k normalization matches :func:`make_image_features`.
    """
    base = make_compact_interconnect_features(mask, conductivity)
    log_k = np.log(np.maximum(np.asarray(conductivity, dtype=np.float32), 1e-30))
    log_k = np.clip(log_k / np.log(1000.0), -2.0, 2.0).astype(np.float32)
    return np.concatenate((base[:2], log_k[None], base[2:]), axis=0)
