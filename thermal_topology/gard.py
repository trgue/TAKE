"""Geometry-Adaptive Recursive Decomposition (GARD) for layout masks."""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .bttp import analyze_topology, canonical_pattern_label
from .features import resize_nearest

_TOPOLOGY_WORKER_MASKS: np.ndarray | None = None


def children(bounds: tuple[int, int, int, int]) -> list[tuple[int, int, int, int]]:
    x0, x1, y0, y1 = bounds
    xm, ym = (x0 + x1) // 2, (y0 + y1) // 2
    return [
        (x0, xm, y0, ym),
        (xm, x1, y0, ym),
        (x0, xm, ym, y1),
        (xm, x1, ym, y1),
    ]


def _init_topology_worker(masks: np.ndarray) -> None:
    global _TOPOLOGY_WORKER_MASKS
    _TOPOLOGY_WORKER_MASKS = masks


def _analyze_geometry_node(
    task: tuple[int, tuple[int, int, int, int], int, int, float],
    masks: np.ndarray | None = None,
) -> dict[str, object]:
    """Build both native- and model-resolution geometry for one node."""
    if masks is None:
        masks = _TOPOLOGY_WORKER_MASKS
    if masks is None:
        raise RuntimeError("topology worker masks were not initialized")
    root_index, bounds, depth, input_resolution, uniform_tolerance = task
    x0, x1, y0, y1 = bounds
    raw = masks[root_index, y0:y1, x0:x1]
    model_mask = resize_nearest(raw, (input_resolution, input_resolution))
    native_summary = analyze_topology(raw, uniform_tolerance=uniform_tolerance)
    model_summary = analyze_topology(model_mask, uniform_tolerance=uniform_tolerance)
    native_fill = float(native_summary.metal_fraction)
    model_fill = float(model_summary.metal_fraction)
    return {
        "root_index": root_index,
        "bounds": bounds,
        "depth": depth,
        "mask": model_mask,
        "occupancy": native_fill,
        "pattern": canonical_pattern_label(model_summary.pattern),
        "native_pattern": canonical_pattern_label(native_summary.pattern),
        "model_pattern": canonical_pattern_label(model_summary.pattern),
        "_native_summary": native_summary,
        "_model_summary": model_summary,
        "_native_fill": native_fill,
        "_model_fill": model_fill,
    }


def _analyze_geometry_nodes(
    tasks: list[tuple[int, tuple[int, int, int, int], int, int, float]],
    executor: ProcessPoolExecutor | None,
    masks: np.ndarray,
) -> list[dict[str, object]]:
    if executor is None:
        return [_analyze_geometry_node(task, masks) for task in tasks]
    return list(executor.map(_analyze_geometry_node, tasks, chunksize=32))


def _unbalanced_leaves(leaves: list[dict[str, object]]) -> set[int]:
    """Find coarse leaves sharing a positive-length edge with a finer leaf."""
    edges = defaultdict(lambda: ([], []))
    for index, leaf in enumerate(leaves):
        root = leaf["root_index"]
        x0, x1, y0, y1 = leaf["bounds"]
        edges[root, "x", x0][0].append((y0, y1, index))
        edges[root, "x", x1][1].append((y0, y1, index))
        edges[root, "y", y0][0].append((x0, x1, index))
        edges[root, "y", y1][1].append((x0, x1, index))
    coarse = set()
    for starts, ends in edges.values():
        starts.sort()
        ends.sort()
        i = j = 0
        while i < len(starts) and j < len(ends):
            a0, a1, a = starts[i]
            b0, b1, b = ends[j]
            if max(a0, b0) < min(a1, b1):
                difference = leaves[a]["depth"] - leaves[b]["depth"]
                if difference > 1:
                    coarse.add(b)
                elif difference < -1:
                    coarse.add(a)
            if a1 <= b1:
                i += 1
            if b1 <= a1:
                j += 1
    return coarse


def build_geometry_refined_tree(
    masks: np.ndarray,
    *,
    min_depth: int,
    max_depth: int,
    input_resolution: int,
    k_matrix: float,
    k_metal: float,
    fill_relative_tolerance: float = 0.15,
    fill_absolute_tolerance: float = 0.0025,
    boundary_t_coverage: float = 0.75,
    boundary_t_min_dominant_coverage: float = 0.25,
    boundary_t_dominance_ratio: float = 3.0,
    use_mixed_pattern: bool = True,
    use_pattern_change: bool = True,
    use_fill_change: bool = True,
    topology_workers: int = 1,
    min_child_pixels: int = 2,
    enforce_balance: bool = False,
    uniform_tolerance: float = 0.01,
    compare_oriented_patterns: bool = False,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Refine geometry that is unsafe to represent as one recognized pattern.

    The decision uses native and model-resolution geometry only.  It never
    inspects a checkpoint prediction or a Golden label, so the resulting mesh
    remains fixed before model evaluation.
    """
    if topology_workers < 1:
        raise ValueError("topology_workers must be positive")
    if min_child_pixels < 2 or not 0 <= min_depth <= max_depth:
        raise ValueError("invalid refinement depth or minimum child size")
    if masks.ndim != 3 or not len(masks) or min(masks.shape[1:]) // 2**min_depth < min_child_pixels:
        raise ValueError("initial cells must span the minimum child size")
    executor = (
        ProcessPoolExecutor(
            max_workers=topology_workers,
            initializer=_init_topology_worker,
            initargs=(masks,),
        )
        if topology_workers > 1
        else None
    )
    try:
        divisions = 2**min_depth
        initial_tasks = []
        for root_index, mask in enumerate(masks):
            height, width = mask.shape
            initial_tasks.extend(
                (
                    root_index,
                    (
                        column * width // divisions,
                        (column + 1) * width // divisions,
                        row * height // divisions,
                        (row + 1) * height // divisions,
                    ),
                    min_depth,
                    input_resolution,
                    uniform_tolerance,
                )
                for row in range(divisions)
                for column in range(divisions)
            )
        frontier = _analyze_geometry_nodes(initial_tasks, executor, masks)
        leaves: list[dict[str, object]] = []
        split_by_depth: dict[str, dict[str, object]] = {}
        for depth in range(min_depth, max_depth):
            child_tasks: list[
                tuple[int, tuple[int, int, int, int], int, int, float]
            ] = []
            reason_counts: Counter[str] = Counter()
            split_count = 0
            for node in frontier:
                root_index = int(node["root_index"])
                x0, x1, y0, y1 = node["bounds"]
                raw_shape = (y1 - y0, x1 - x0)
                model_mask = np.asarray(node["mask"])
                native = node["_native_summary"]
                model = node["_model_summary"]
                native_label = canonical_pattern_label(native.pattern)
                model_label = canonical_pattern_label(model.pattern)
                native_fill = float(node["_native_fill"])
                model_fill = float(node["_model_fill"])
                fill_tolerance = max(
                    fill_absolute_tolerance,
                    fill_relative_tolerance * max(native_fill, 0.01),
                )
                reasons: list[str] = []
                if use_mixed_pattern and (
                    native_label == "M" or model_label == "M"
                ):
                    reasons.append("mixed_pattern")
                if use_pattern_change and (
                    native_label != model_label
                    or (compare_oriented_patterns and native.pattern != model.pattern)
                ):
                    reasons.append("pattern_changed_by_resampling")
                if use_fill_change and abs(model_fill - native_fill) > fill_tolerance:
                    reasons.append("fill_changed_by_resampling")
                native_coverage = np.sort(native.boundary_coverage)[::-1]
                model_coverage = np.sort(model.boundary_coverage)[::-1]
                dominant_coverage = max(
                    float(native_coverage[0]), float(model_coverage[0])
                )
                dominance_ratio = max(
                    float(native_coverage[0])
                    / max(float(native_coverage[1]), 1.0 / min(raw_shape)),
                    float(model_coverage[0])
                    / max(float(model_coverage[1]), 1.0 / min(model_mask.shape)),
                )
                boundary_degenerate_t = (
                    native_label == "T" or model_label == "T"
                ) and (
                    dominant_coverage >= boundary_t_coverage
                    or (
                        dominant_coverage >= boundary_t_min_dominant_coverage
                        and dominance_ratio >= boundary_t_dominance_ratio
                    )
                )
                if boundary_degenerate_t:
                    reasons.append("boundary_degenerate_t")

                node.update(
                    {
                        "mask": model_mask,
                        "occupancy": native_fill,
                        "pattern": model_label,
                        "native_pattern": native_label,
                        "model_pattern": model_label,
                        "native_metal_fraction": native_fill,
                        "model_metal_fraction": model_fill,
                        "refinement_reasons": tuple(reasons),
                    }
                )
                if not reasons or min(raw_shape) < 2 * min_child_pixels:
                    leaves.append(node)
                    continue

                split_count += 1
                reason_counts.update(reasons)
                child_tasks.extend(
                    (root_index, bounds, depth + 1, input_resolution, uniform_tolerance)
                    for bounds in children(node["bounds"])
                )
            next_frontier = _analyze_geometry_nodes(child_tasks, executor, masks)
            split_by_depth[str(depth)] = {
                "frontier_nodes": len(frontier),
                "nodes_split": split_count,
                "children_created": len(next_frontier),
                "reason_counts": dict(reason_counts),
            }
            frontier = next_frontier
            print(
                f"depth {depth}: frontier={split_by_depth[str(depth)]['frontier_nodes']}, "
                f"split={split_count}, children={len(frontier)}, "
                f"reasons={dict(reason_counts)}",
                flush=True,
            )
        leaves.extend(frontier)
        balance_splits = 0
        if enforce_balance:
            while coarse := _unbalanced_leaves(leaves):
                balance_splits += len(coarse)
                tasks = [
                    (node["root_index"], bounds, node["depth"] + 1,
                     input_resolution, uniform_tolerance)
                    for index, node in enumerate(leaves) if index in coarse
                    for bounds in children(node["bounds"])
                ]
                leaves = [node for index, node in enumerate(leaves) if index not in coarse]
                leaves.extend(_analyze_geometry_nodes(tasks, executor, masks))
    finally:
        if executor is not None:
            executor.shutdown()

    # Record the native/model descriptions even when max_depth prevents any
    # further split, so the terminal audit exposes unresolved aliasing.
    for node in leaves:
        model_mask = np.asarray(node["mask"])
        native = node["_native_summary"]
        model = node["_model_summary"]
        native_label = canonical_pattern_label(native.pattern)
        model_label = canonical_pattern_label(model.pattern)
        node.update(
            {
                "mask": model_mask,
                "occupancy": float(node["_native_fill"]),
                "pattern": model_label,
                "native_pattern": native_label,
                "model_pattern": model_label,
                "native_metal_fraction": float(node["_native_fill"]),
                "model_metal_fraction": float(node["_model_fill"]),
            }
        )
    active = [node for node in leaves if 0.01 < float(node["occupancy"]) < 0.99]
    terminal_mismatches = sum(
        node.get("native_pattern") != node.get("model_pattern") for node in leaves
    )
    return leaves, {
        "policy": "geometry-only refinement with configurable M, resampling, "
        "fill, and boundary-degenerate T triggers; no prediction or Golden used",
        "enabled_triggers": {
            "mixed_pattern": use_mixed_pattern,
            "pattern_changed_by_resampling": use_pattern_change,
            "fill_changed_by_resampling": use_fill_change,
            "boundary_degenerate_t": True,
        },
        "parameters": {
            "fill_relative_tolerance": fill_relative_tolerance,
            "fill_absolute_tolerance": fill_absolute_tolerance,
            "boundary_t_coverage": boundary_t_coverage,
            "boundary_t_min_dominant_coverage": (
                boundary_t_min_dominant_coverage
            ),
            "boundary_t_dominance_ratio": boundary_t_dominance_ratio,
        },
        "split_by_depth": split_by_depth,
        "balance_splits": balance_splits,
        "terminal_leaves": len(leaves),
        "terminal_by_depth": dict(Counter(str(node["depth"]) for node in leaves)),
        "terminal_active": len(active),
        "terminal_active_by_pattern": dict(
            Counter(str(node["pattern"]) for node in active)
        ),
        "terminal_native_model_pattern_mismatches": terminal_mismatches,
    }
