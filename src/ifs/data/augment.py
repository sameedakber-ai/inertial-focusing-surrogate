"""Rotation and reflection augmentation (Ward-Bond et al. 2026, Section 2.2).

Under an in-plane rotation by angle t (matrix R), the gradient g = (w_x, w_y)
becomes R g, the Hessian K = [[w_xx, w_xy], [w_xy, w_yy]] becomes R K R^T and
the lift vector C becomes R C; Re_p and the extra scalar features are
unchanged. A reflection about the x-axis (y -> -y) flips the signs of w_y,
w_xy and C_y. The 36-fold augmentation uses rotations by 0, 20, ..., 340
degrees, each with and without the reflection.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

GRAD = ("wx_n", "wy_n")
HESS = ("wxx_n", "wyy_n", "wxy_n")


def transform(
    g: np.ndarray, K: np.ndarray, c: np.ndarray, angle: float, reflect: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply an optional reflection about x, then a rotation by ``angle`` (rad).

    Args:
        g: (m, 2) gradient features.
        K: (m, 3) Hessian features (xx, yy, xy).
        c: (m, 2) lift vectors (or None-like zeros).

    Returns:
        Transformed (g, K, c) with the same shapes.
    """
    g = np.array(g, dtype=float, copy=True)
    K = np.array(K, dtype=float, copy=True)
    c = np.array(c, dtype=float, copy=True)
    if reflect:
        g[:, 1] *= -1
        K[:, 2] *= -1
        c[:, 1] *= -1
    co, si = np.cos(angle), np.sin(angle)
    R = np.array([[co, -si], [si, co]])
    g2 = g @ R.T
    c2 = c @ R.T
    M = np.stack([np.stack([K[:, 0], K[:, 2]], -1), np.stack([K[:, 2], K[:, 1]], -1)], -2)
    M2 = R @ M @ R.T
    K2 = np.column_stack([M2[:, 0, 0], M2[:, 1, 1], M2[:, 0, 1]])
    return g2, K2, c2


def augment(df: pd.DataFrame, n_rot: int, reflect: bool) -> pd.DataFrame:
    """Return ``n_rot * (2 if reflect else 1)`` transformed copies of every row.

    Adds columns ``aug_angle_deg`` and ``aug_reflect``; ``point_id`` is kept so
    splits can keep all copies of a point together.
    """
    parts = []
    g0 = df[list(GRAD)].to_numpy()
    K0 = df[list(HESS)].to_numpy()
    c0 = df[["clx", "cly"]].to_numpy()
    for refl in (False, True) if reflect else (False,):
        for k in range(n_rot):
            ang = 2 * np.pi * k / n_rot
            g, K, c = transform(g0, K0, c0, ang, refl)
            p = df.copy()
            p[list(GRAD)] = g
            p[list(HESS)] = K
            p[["clx", "cly"]] = c
            p["aug_angle_deg"] = np.degrees(ang)
            p["aug_reflect"] = refl
            parts.append(p)
    return pd.concat(parts, ignore_index=True)
