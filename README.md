# TAKE · GARD and CDFP

This repository contains the Geometry-Adaptive Recursive Decomposition (GARD)
and Compact Dual-Branch Fusion Predictor (CDFP) from
*Connectivity-Guided Adaptive Thermal Homogenization for Heterogeneous
Interconnects*. GARD partitions a binary interconnect layout using
Boundary-Aware Thermal Topology Patterns (BTTP). CDFP estimates each
terminal leaf's in-plane conductivity vector `(kx, ky)`.

## Install

With Python 3.10 or later:

```sh
python -m venv keff
source keff/bin/activate
python -m pip install .
```

Use `python -m pip install '.[predict]'` for checkpoint inference or
`python -m pip install '.[train]'` to train CDFP.
Alternatively, `python -m pip install -r requirements.txt` installs the
package with PyTorch for both CDFP inference and training.

## Partition and predict

Provide a 2D binary NPY array or an NPZ archive with a `mask` array.
Use 1 for metal and 0 for matrix. For a small example, generate a mask locally:

```sh
python -c 'import numpy as np; m = np.zeros((128, 128), dtype=np.uint8); m[32:96, :8] = 1; m[60:68, :] = 1; np.save("layout.npy", m)'
take-layout --mask layout.npy --output artifacts/leaves.npz
```

GARD defaults to depth 0–7, requires at least four native pixels per child
dimension, and balances edge-adjacent leaves to a depth difference of at most
one. CDFP uses 64 × 64 inputs by default. With your checkpoint, specify the
phase conductivities in W/(m·K):

```sh
take-layout --mask layout.npy --checkpoint artifacts/cdfp.pt \
  --k-matrix 1 --k-metal 401 --device cpu --output artifacts/predictions.npz
```

The output contains half-open pixel `bounds` in `(x0, x1, y0, y1)` order,
`depth`, and the resampled BTTP `pattern` (`S` combines horizontal and vertical
straight patterns). Prediction adds `conductivity` in `(kx, ky)` order and
relative ensemble `uncertainty`. Repeat `--checkpoint` for an ensemble.


```sh
python -m pip install '.[test,predict]'
python -m pytest -q
```

## License

[MIT](LICENSE).
