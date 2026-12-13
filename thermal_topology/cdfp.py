"""Prepare CDFP inputs, load compatible checkpoints and predict conductivity."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np

from .bttp import compact_descriptor
from .features import make_compact_interconnect_features_with_log_conductivity
from .selected_feature_predictor import ARCHITECTURE, SelectedFeatureConfig, torch

PAPER_DESCRIPTOR = "mixed_port_occupancy_v1"
LEGACY_DESCRIPTOR = "component_connectivity_v1"


def prepare_inputs(mask, k_matrix, k_metal, descriptor_schema=PAPER_DESCRIPTOR):
    """Return the stored image channels, eight BTTP features and x/y prior."""
    mask = np.asarray(mask, dtype=bool)
    descriptor = compact_descriptor(
        mask, k_matrix=k_matrix, k_metal=k_metal,
        mixed_port_occupancy=descriptor_schema == PAPER_DESCRIPTOR,
    )
    return (
        make_compact_interconnect_features_with_log_conductivity(
            mask, np.where(mask, k_metal, k_matrix)
        ),
        descriptor.vector().astype(np.float32),
        descriptor.prior_conductivity.astype(np.float32),
    )


def require_torch():
    if torch is None:
        raise ImportError("install thermal-topology[predict] for CDFP")


def load_checkpoint(path: Path, device: str):
    require_torch()
    from .selected_feature_predictor import SelectedFeaturePredictor

    payload = torch.load(path, map_location="cpu", weights_only=True)
    values = payload["config"]
    defaults = asdict(SelectedFeatureConfig())
    if (
        values.get("architecture") != ARCHITECTURE
        or values.get("output_semantics") != defaults["output_semantics"]
        or any(values.get(key, defaults[key]) != defaults[key] for key in (
            "image_channels", "descriptor_size", "conv_blocks",
            "use_analytical_prior", "single_material_mask",
            "use_material_conductivity_channel", "use_material_conductivity_only",
        ))
        or values.get("masked_descriptor_features")
    ):
        raise ValueError("expected a full CDFP checkpoint")
    schema = payload.get("descriptor_schema", LEGACY_DESCRIPTOR)
    if schema not in (PAPER_DESCRIPTOR, LEGACY_DESCRIPTOR):
        raise ValueError(f"unsupported CDFP descriptor schema: {schema!r}")
    model = SelectedFeaturePredictor(SelectedFeatureConfig(width=values.get("width", 48)))
    model.load_state_dict(payload["model"])
    return model.to(device).eval(), schema


def predict_leaves(leaves, checkpoints, *, k_matrix, k_metal, device, batch_size=128):
    """Evaluate native uniform leaves directly and batch the other leaves."""
    require_torch()
    loaded = [load_checkpoint(path, device) for path in checkpoints]
    if not loaded or batch_size < 1:
        raise ValueError("prediction requires a checkpoint and a positive batch size")
    schemas = {schema for _, schema in loaded}
    if len(schemas) != 1:
        raise ValueError("all ensemble checkpoints must use the same descriptor schema")
    schema = schemas.pop()
    result = np.empty((len(leaves), 2), dtype=np.float32)
    uncertainty = np.zeros(len(leaves), dtype=np.float32)
    mixed = []
    for index, leaf in enumerate(leaves):
        fraction = leaf["occupancy"]
        if fraction in (0.0, 1.0):
            result[index] = k_metal if fraction else k_matrix
        else:
            mixed.append(index)
    with torch.inference_mode():
        for start in range(0, len(mixed), batch_size):
            indices = mixed[start:start + batch_size]
            inputs = [
                prepare_inputs(leaves[index]["mask"], k_matrix, k_metal, schema)
                for index in indices
            ]
            tensors = [torch.from_numpy(np.stack(values)).to(device) for values in zip(*inputs)]
            predictions = torch.stack([model(*tensors)["conductivity"] for model, _ in loaded])
            mean = predictions.mean(dim=0)
            spread = torch.linalg.vector_norm(predictions - mean, dim=-1).mean(dim=0)
            result[indices] = mean.cpu().numpy()
            uncertainty[indices] = (spread / mean.norm(dim=-1).clamp_min(1e-8)).cpu().numpy()
    return result, uncertainty
