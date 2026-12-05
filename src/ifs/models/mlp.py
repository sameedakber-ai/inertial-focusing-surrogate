"""The Ward-Bond et al. (2026) network: a ReLU MLP 6 x 256 x 128 x 64 x 2.

Clean reimplementation of ``LiftFNN`` in github.com/jwardbond/MF-lift
(src/model.py, GPL-3.0); no code was copied. Inputs are min-max scaled to
[0, 1] with statistics of the training set only (as in their
``LiftDataModule``); targets are not scaled.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class MLP(nn.Module):
    """ReLU MLP with a linear output layer."""

    def __init__(self, n_in: int, hidden: list[int], n_out: int) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        layers.append(nn.Linear(prev, n_out))
        self.stack = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stack(x)


class MinMax:
    """Min-max scaler to [0, 1] fitted on training inputs (sklearn MinMaxScaler semantics)."""

    def __init__(self, X: np.ndarray) -> None:
        self.lo = X.min(axis=0)
        rng = X.max(axis=0) - self.lo
        self.range = np.where(rng > 0, rng, 1.0)

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return (X - self.lo) / self.range
