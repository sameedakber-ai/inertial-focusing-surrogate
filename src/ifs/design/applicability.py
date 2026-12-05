"""Domain-of-applicability check in the rotation-invariant feature space.

Features are mapped to the invariants of the local frame (Re_p, |g|, K11, K22,
K12; see ``ifs.models.equivariant``), standardised with training statistics,
and a point is "inside" if the distance to its k-th nearest training point is
at most a threshold. The threshold is the ``quantile`` of the same distance
for the validation points (never test data). Rotations and reflections of a
training point have the same invariants up to the sign of K12, so |K12| is
used.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial import cKDTree

from ifs.models.equivariant import EquivariantLift


def invariants(X: np.ndarray) -> np.ndarray:
    """(m, 5) invariants with |K12| from raw base features (m, >= 6)."""
    with torch.no_grad():
        inv = EquivariantLift.invariants(torch.as_tensor(X[:, :6], dtype=torch.float64)).numpy()
    inv[:, 4] = np.abs(inv[:, 4])
    return inv


@dataclass
class Applicability:
    tree: cKDTree
    mean: np.ndarray
    std: np.ndarray
    k: int
    threshold: float

    @classmethod
    def fit(cls, X_train: np.ndarray, X_val: np.ndarray, k: int, quantile: float) -> Applicability:
        Z = invariants(X_train)
        mean, std = Z.mean(0), Z.std(0)
        std = np.where(std > 0, std, 1.0)
        Zs = (Z - mean) / std
        tree = cKDTree(Zs)
        dv = tree.query((invariants(X_val) - mean) / std, k=k)[0]
        dv = dv[:, -1] if dv.ndim == 2 else dv
        return cls(tree, mean, std, k, float(np.quantile(dv, quantile)))

    def distance(self, X: np.ndarray) -> np.ndarray:
        """(m,) distance to the k-th nearest training point (standardised invariants)."""
        d = self.tree.query((invariants(X) - self.mean) / self.std, k=self.k)[0]
        return d[:, -1] if d.ndim == 2 else d

    def inside(self, X: np.ndarray) -> np.ndarray:
        return self.distance(X) <= self.threshold
