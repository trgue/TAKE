"""Train CDFP on user-supplied conductivity labels."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from .cdfp import PAPER_DESCRIPTOR, prepare_inputs, require_torch, torch
from .features import resize_nearest
from .selected_feature_predictor import SelectedFeatureConfig


class LabeledLeaves:
    def __init__(self, root: Path, split: str):
        with (root / "manifest.jsonl").open(encoding="utf-8") as stream:
            records = [json.loads(line) for line in stream if line.strip()]
        self.paths = [root / record["path"] for record in records if record["split"] == split]
        if not self.paths:
            raise ValueError(f"empty {split} split")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        with np.load(path, allow_pickle=False) as sample:
            mask = sample["mask"]
            phase = np.array([sample["k_matrix"].item(), sample["k_metal"].item()])
            target = np.asarray(sample["target_conductivity"], dtype=np.float32)
        if (
            mask.ndim != 2 or min(mask.shape) < 2 or not np.isin(mask, (0, 1)).all()
            or target.shape != (2,) or not np.isfinite(target).all() or np.any(target <= 0)
            or not np.isfinite(phase).all() or not 0 < phase[0] < phase[1]
        ):
            raise ValueError(f"invalid labeled leaf: {path}")
        image, descriptor, prior = prepare_inputs(resize_nearest(mask, (64, 64)), *phase)
        return image, descriptor, prior, target


def conductivity_loss(prediction, target):
    log_error = prediction.clamp_min(1e-8).log() - target.clamp_min(1e-8).log()
    relative_error = (prediction - target).abs() / target.clamp_min(1e-6)
    return (log_error.square() + 0.2 * relative_error).mean()


def train_model(dataset_dir, checkpoint, *, epochs=150, batch_size=128, device="cpu", seed=0):
    require_torch()
    from .selected_feature_predictor import SelectedFeaturePredictor

    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch size must be positive")
    torch.manual_seed(seed)
    config = SelectedFeatureConfig()
    model = SelectedFeaturePredictor(config).to(device)
    train = torch.utils.data.DataLoader(
        LabeledLeaves(dataset_dir, "train"), batch_size=batch_size, shuffle=True
    )
    validation = torch.utils.data.DataLoader(
        LabeledLeaves(dataset_dir, "validation"), batch_size=batch_size
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        for *inputs, target in train:
            optimizer.zero_grad(set_to_none=True)
            prediction = model(*(value.to(device) for value in inputs))["conductivity"]
            conductivity_loss(prediction, target.to(device)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        model.eval()
        total = 0.0
        with torch.inference_mode():
            for *inputs, target in validation:
                prediction = model(*(value.to(device) for value in inputs))["conductivity"]
                total += conductivity_loss(prediction, target.to(device)).item() * len(target)
        loss = total / len(validation.dataset)
        if loss < best:
            best = loss
            torch.save({
                "config": asdict(config), "model": model.state_dict(),
                "descriptor_schema": PAPER_DESCRIPTOR,
            }, checkpoint)
        print(f"epoch={epoch} validation_loss={loss:.8g}", flush=True)
    if not np.isfinite(best):
        raise RuntimeError("training produced no finite validation loss")
    return best


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    train_model(args.dataset, args.checkpoint, epochs=args.epochs,
                batch_size=args.batch_size, device=args.device, seed=args.seed)
