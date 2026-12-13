import numpy as np
import pytest

from thermal_topology.conductivity_metrics import layout_conductivity_metrics


def test_layout_metrics_jointly_weight_components_and_leaf_areas() -> None:
    reference = np.repeat([[3.0, 4.0]], 3, axis=0)
    prediction = reference + [[0, 0], [0.5, 0], [3, 4]]
    report = layout_conductivity_metrics(prediction, reference, [90, 9, 1])

    assert report["ATRE_percent"] == pytest.approx(1.9)
    assert report["P99_TRE_percent"] == pytest.approx(10)
    assert report["A_at_10_percent"] == pytest.approx(99)
