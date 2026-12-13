"""Partition a binary layout with GARD and optionally predict leaf conductivities."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .gard import build_geometry_refined_tree


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mask", type=Path, required=True, help="2D binary NPY or mask NPZ")
    parser.add_argument("--output", type=Path, required=True, help="output NPZ path")
    parser.add_argument("--min-depth", type=int, default=0)
    parser.add_argument("--max-depth", type=int, default=7)
    parser.add_argument("--input-resolution", type=int, default=64)
    parser.add_argument("--topology-workers", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--checkpoint", type=Path, action="append", help="trusted checkpoint")
    parser.add_argument("--k-matrix", type=float, default=1.0)
    parser.add_argument("--k-metal", type=float, default=401.0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    if args.mask.suffix.lower() == ".npz":
        with np.load(args.mask, allow_pickle=False) as archive:
            if "mask" not in archive:
                parser.error("input NPZ must contain a mask array")
            mask = archive["mask"]
    elif args.mask.suffix.lower() == ".npy":
        mask = np.load(args.mask, allow_pickle=False)
    else:
        parser.error("--mask requires a .npy or .npz file")
    if mask.ndim != 2 or not np.isin(mask, (0, 1)).all():
        parser.error("the layout must be a two-dimensional binary array")
    max_initial_depth = (min(mask.shape) // 4).bit_length() - 1
    if not 0 <= args.min_depth <= min(args.max_depth, max_initial_depth):
        parser.error("depths must be ordered and initial cells must span at least four pixels")
    if args.input_resolution < 4 or args.topology_workers < 1 or args.batch_size < 1:
        parser.error("input resolution must be at least four, with positive worker and batch counts")
    if not np.isfinite([args.k_matrix, args.k_metal]).all() or not 0 < args.k_matrix < args.k_metal:
        parser.error("require finite positive phase conductivities with k-metal greater than k-matrix")
    if args.output.suffix != ".npz":
        parser.error("--output must end in .npz")
    if args.output.resolve() == args.mask.resolve():
        parser.error("use a distinct output path")

    leaves, _ = build_geometry_refined_tree(
        np.asarray(mask, dtype=bool)[None],
        min_depth=args.min_depth,
        max_depth=args.max_depth,
        input_resolution=args.input_resolution,
        k_matrix=args.k_matrix,
        k_metal=args.k_metal,
        topology_workers=args.topology_workers,
        min_child_pixels=4,
        enforce_balance=True,
        uniform_tolerance=0.0,
        compare_oriented_patterns=True,
    )
    output = {
        "bounds": np.asarray([leaf["bounds"] for leaf in leaves]),
        "depth": np.asarray([leaf["depth"] for leaf in leaves]),
        "pattern": np.asarray([leaf["pattern"] for leaf in leaves]),
    }
    if args.checkpoint:
        from .cdfp import predict_leaves

        conductivity, uncertainty = predict_leaves(
            leaves, args.checkpoint, k_matrix=args.k_matrix, k_metal=args.k_metal,
            device=args.device, batch_size=args.batch_size,
        )
        output.update(conductivity=conductivity, uncertainty=uncertainty)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **output)
    print(f"Saved {len(leaves)} leaves to {args.output}")


if __name__ == "__main__":
    main()
