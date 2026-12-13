import unittest

import numpy as np

from thermal_topology.bttp import (
    _component_ports,
    _components,
    _ports,
    analyze_topology,
    compact_descriptor,
    describe_pattern,
)
from thermal_topology.synthetic import canonicalize_d4, d4_transform, generate_pattern


class BTTPTests(unittest.TestCase):
    def test_fast_component_ports_match_coordinate_reference(self):
        rng = np.random.default_rng(20260818)
        masks = [
            np.zeros((8, 8), dtype=bool),
            np.ones((8, 8), dtype=bool),
            rng.random((16, 17)) > 0.72,
            rng.random((31, 29)) > 0.91,
        ]
        for mask in masks:
            with self.subTest(shape=mask.shape):
                expected_components = _components(mask)
                expected_ports = [
                    _ports(component, mask.shape)
                    for component in expected_components
                ]
                count, ports = _component_ports(mask)
                self.assertEqual(count, len(expected_components))
                self.assertEqual(
                    sorted(map(frozenset, ports)),
                    sorted(map(frozenset, expected_ports)),
                )

    def test_extra_island_makes_boundary_pattern_mixed(self) -> None:
        mask = np.zeros((64, 64), dtype=bool)
        mask[8:14, :32] = True
        mask[:14, 26:32] = True
        mask[48:54, 48:54] = True
        descriptor = describe_pattern(mask)
        self.assertEqual(descriptor.pattern, "M")
        self.assertEqual(descriptor.component_count, 2)
        self.assertEqual(descriptor.island_count, 1)

    def test_multiple_islands_are_mixed_but_one_island_is_i(self) -> None:
        mask = np.zeros((64, 64), dtype=bool)
        mask[16:24, 16:24] = True
        self.assertEqual(describe_pattern(mask).pattern, "I")
        mask[40:48, 40:48] = True
        self.assertEqual(describe_pattern(mask).pattern, "M")

    def test_one_port_dead_end_is_i(self) -> None:
        mask = np.zeros((64, 64), dtype=bool)
        mask[16:48, 24:] = True
        descriptor = describe_pattern(mask)
        self.assertEqual(descriptor.pattern, "I")
        self.assertEqual(descriptor.component_count, 1)

    def test_declared_base_patterns_are_recognized(self):
        for pattern in ("U", "H", "V", "L", "X", "T", "I"):
            with self.subTest(pattern=pattern):
                sample = generate_pattern(
                    pattern, resolution=48, seed=3, augment_d4=False
                )
                self.assertEqual(describe_pattern(sample.mask).pattern, pattern)

    def test_rotation_maps_horizontal_to_vertical(self):
        sample = generate_pattern("H", seed=2, augment_d4=False)
        rotated = d4_transform(sample.mask, 1)
        self.assertEqual(describe_pattern(rotated).pattern, "V")

    def test_canonicalization_is_d4_invariant(self):
        sample = generate_pattern("L", seed=5, augment_d4=False)
        canonical, _ = canonicalize_d4(sample.mask)
        for index in range(8):
            transformed, _ = canonicalize_d4(d4_transform(sample.mask, index))
            np.testing.assert_array_equal(transformed, canonical)

    def test_prior_is_positive_xy(self):
        sample = generate_pattern("M", seed=9)
        prior = describe_pattern(sample.mask).prior_conductivity
        self.assertEqual(prior.shape, (2,))
        self.assertTrue(np.all(prior > 0.0))

    def test_compact_descriptor_matches_selected_full_features(self):
        sample = generate_pattern("M", resolution=48, seed=13)
        full = describe_pattern(sample.mask, k_matrix=0.7, k_metal=401.0)
        compact = compact_descriptor(sample.mask, k_matrix=0.7, k_metal=401.0)
        np.testing.assert_allclose(
            compact.vector(), full.vector()[[0, 1, 2, 3, 4, 5, 17, 18]],
            rtol=0.0,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            compact.prior_conductivity, full.prior_conductivity,
            rtol=0.0,
            atol=1e-12,
        )

    def test_topology_summary_matches_full_geometry_fields(self):
        sample = generate_pattern("T", resolution=48, seed=17)
        full = describe_pattern(sample.mask)
        topology = analyze_topology(sample.mask)
        np.testing.assert_array_equal(topology.connectivity, full.connectivity)
        np.testing.assert_allclose(topology.boundary_coverage, full.boundary_coverage)
        self.assertEqual(topology.pattern, full.pattern)


if __name__ == "__main__":
    unittest.main()
