import numpy as np
import pytest

from thermal_topology.layout import main


def test_partition_covers_every_layout_pixel_once(tmp_path) -> None:
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[4:57, 6:9] = 1
    mask[22:27, 4:60] = 1
    mask[48:, 48:] = 1
    mask_path = tmp_path / "layout.npy"
    mesh_path = tmp_path / "mesh.npz"
    np.save(mask_path, mask)
    main(["--mask", str(mask_path), "--output", str(mesh_path)])
    coverage = np.zeros_like(mask)
    with np.load(mesh_path) as mesh:
        assert set(mesh.files) == {"bounds", "depth", "pattern"}
        mesh_bounds = mesh["bounds"]
    for x0, x1, y0, y1 in mesh_bounds:
        coverage[y0:y1, x0:x1] += 1
    np.testing.assert_array_equal(coverage, 1)


def test_prediction_keeps_the_partition_and_returns_kx_ky(tmp_path) -> None:
    torch = pytest.importorskip("torch")
    from thermal_topology.selected_feature_predictor import (
        SelectedFeatureConfig,
        SelectedFeaturePredictor,
    )

    config = SelectedFeatureConfig(width=16)
    checkpoint = tmp_path / "take.pt"
    torch.save(
        {"config": vars(config), "model": SelectedFeaturePredictor(config).state_dict()},
        checkpoint,
    )
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[16:, 16:] = 1
    mask[:16, 4:8] = 1
    input_path = tmp_path / "layout.npz"
    np.savez(input_path, mask=mask)
    partition = tmp_path / "partition.npz"
    prediction = tmp_path / "prediction.npz"
    command = ["--mask", str(input_path), "--min-depth", "1", "--max-depth", "1"]
    main([*command, "--output", str(partition)])
    main([*command, "--output", str(prediction), "--checkpoint", str(checkpoint)])
    with np.load(partition) as mesh, np.load(prediction) as leaves:
        np.testing.assert_array_equal(mesh["bounds"], leaves["bounds"])
        conductivity = leaves["conductivity"]
        assert conductivity.shape == (4, 2)
        assert np.all(np.isfinite(conductivity) & (conductivity > 0))
        np.testing.assert_array_equal(conductivity[1:3], [[1, 1], [1, 1]])
        np.testing.assert_array_equal(conductivity[3], [401, 401])


def test_gard_balance_refines_edge_neighbors(tmp_path) -> None:
    rng = np.random.default_rng(7)
    mask = np.zeros((128, 128), dtype=np.uint8)
    mask[:64, :64] = rng.integers(0, 2, (64, 64))
    np.save(tmp_path / "layout.npy", mask)
    output = tmp_path / "mesh.npz"
    main(["--mask", str(tmp_path / "layout.npy"), "--output", str(output)])
    depth_map = np.full(mask.shape, -1, dtype=int)
    with np.load(output) as mesh:
        for (x0, x1, y0, y1), depth in zip(mesh["bounds"], mesh["depth"]):
            assert x1 - x0 >= 4 and y1 - y0 >= 4
            assert np.all(depth_map[y0:y1, x0:x1] == -1)
            depth_map[y0:y1, x0:x1] = depth
    assert depth_map[32, 63] >= 4
    assert depth_map[32, 64] >= 3
    assert np.all(depth_map >= 0)
    assert abs(np.diff(depth_map, axis=0)).max() <= 1
    assert abs(np.diff(depth_map, axis=1)).max() <= 1


def test_mixed_descriptor_encodes_joint_occupancy():
    from thermal_topology.bttp import compact_descriptor

    mask = np.zeros((32, 32), dtype=bool)
    mask[8, :12] = True
    mask[24, 20:] = True
    original = compact_descriptor(mask)
    paper = compact_descriptor(mask, mixed_port_occupancy=True)
    assert original.connectivity[0, 1] == 0
    assert paper.connectivity[0, 1] == 1
    np.testing.assert_array_equal(paper.prior_conductivity, original.prior_conductivity)
