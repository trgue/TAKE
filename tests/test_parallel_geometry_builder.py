from __future__ import annotations

import numpy as np

from thermal_topology.gard import build_geometry_refined_tree


def _key(node: dict[str, object]) -> tuple[object, ...]:
    return (
        tuple(node["bounds"]),
        int(node["depth"]),
        str(node["pattern"]),
        str(node["native_pattern"]),
        str(node["model_pattern"]),
        tuple(node.get("refinement_reasons", ())),
        float(node["occupancy"]),
    )


def test_parallel_geometry_builder_matches_serial() -> None:
    mask = np.zeros((256, 256), dtype=bool)
    mask[20:236, 38:48] = True
    mask[78:88, 16:230] = True
    mask[150:210, 144:202] = True
    mask[174:184, 80:240] = True

    options = dict(
        min_depth=2,
        max_depth=4,
        input_resolution=64,
        k_matrix=1.0,
        k_metal=401.0,
    )
    serial, serial_audit = build_geometry_refined_tree(
        mask[None, ...], **options, topology_workers=1
    )
    parallel, parallel_audit = build_geometry_refined_tree(
        mask[None, ...], **options, topology_workers=2
    )

    assert [_key(node) for node in serial] == [_key(node) for node in parallel]
    assert all(
        np.array_equal(left["mask"], right["mask"])
        for left, right in zip(serial, parallel)
    )
    assert serial_audit == parallel_audit
