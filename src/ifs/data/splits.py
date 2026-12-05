"""Train / validation / test splits.

Two protocols:
- ``row_split``: split rows at random. Applied after augmentation this is the
  protocol described by Ward-Bond et al. (augment, then split 70/15/15); the
  rotated copies of one DNS point can then fall in different subsets.
- ``group_split``: split DNS points (``point_id``) at random and keep all
  augmented copies of a point in the same subset. Used for E1 to E4 so that
  in-distribution test errors are not optimistic.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _assign(n: int, fracs: tuple[float, float, float], rng: np.random.Generator) -> np.ndarray:
    """Labels 0/1/2 (train/val/test) for n items in the given fractions."""
    perm = rng.permutation(n)
    n_tr = round(fracs[0] * n)
    n_va = round(fracs[1] * n)
    lab = np.empty(n, dtype=np.int8)
    lab[perm[:n_tr]] = 0
    lab[perm[n_tr : n_tr + n_va]] = 1
    lab[perm[n_tr + n_va :]] = 2
    return lab


def row_split(df: pd.DataFrame, fracs: tuple[float, float, float], seed: int) -> np.ndarray:
    """(n,) labels 0/1/2 assigned per row."""
    return _assign(len(df), fracs, np.random.default_rng(seed))


def group_split(df: pd.DataFrame, fracs: tuple[float, float, float], seed: int) -> np.ndarray:
    """(n,) labels 0/1/2 assigned per ``point_id`` group."""
    ids = df["point_id"].to_numpy()
    uniq, inv = np.unique(ids, return_inverse=True)
    lab = _assign(len(uniq), fracs, np.random.default_rng(seed))
    return lab[inv]


def count_split(n: int, n_test: int, seed: int) -> np.ndarray:
    """(n,) labels 0 (train) or 2 (test) with exactly ``n_test`` test items."""
    perm = np.random.default_rng(seed).permutation(n)
    lab = np.zeros(n, dtype=np.int8)
    lab[perm[:n_test]] = 2
    return lab
