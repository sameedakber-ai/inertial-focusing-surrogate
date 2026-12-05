"""Geometry-free input features (Ward-Bond et al. 2026, eqn 7) and the extra
features tested in E2.

With w the undisturbed axial velocity at the particle centre, its derivatives
w_x, w_y, w_xx, w_yy, w_xy there, particle diameter a, density rho and
viscosity mu, the six base features are

    Re_p  = rho w a / mu           (particle Reynolds number, local velocity)
    wx_n  = w_x a / w,   wy_n  = w_y a / w
    wxx_n = w_xx a^2 / w, wyy_n = w_yy a^2 / w, wxy_n = w_xy a^2 / w

and the target is C_L = F_L / (rho w^2 a^2), a 2-vector in the cross-section.

Extra features (E2), all computable for any cross-section:
    beta_h = a / D_h                (blockage ratio on the hydraulic diameter D_h = 4A/P)
    Re_h   = rho U_mean D_h / mu    (channel Reynolds number on D_h and mean velocity)
    dwall_n = d_wall / a            (distance to the nearest wall over a; not geometry-free)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ifs.flow.duct_solver import DuctFlow

BASE = ("Re_p", "wx_n", "wy_n", "wxx_n", "wyy_n", "wxy_n")
EXTRA_HYD = ("beta_h", "Re_h")
EXTRA_WALL = ("dwall_n",)
TARGETS = ("clx", "cly")


def base_features(
    flow: DuctFlow, pts: np.ndarray, a: np.ndarray | float, rho: float, mu: float
) -> np.ndarray:
    """Base features at (m, 2) particle centres; returns (m, 6) in the order of BASE.

    ``flow`` must already be scaled to physical velocity.
    """
    e = flow.eval(pts)
    a = np.broadcast_to(np.asarray(a, dtype=float), (len(e["w"]),))
    w = e["w"]
    return np.column_stack(
        [
            rho * w * a / mu,
            e["wx"] * a / w,
            e["wy"] * a / w,
            e["wxx"] * a**2 / w,
            e["wyy"] * a**2 / w,
            e["wxy"] * a**2 / w,
        ]
    )


def local_velocity(flow: DuctFlow, pts: np.ndarray) -> np.ndarray:
    """Undisturbed velocity w at (m, 2) points, m/s."""
    return flow.eval(pts)["w"]


def hydraulic_features(
    flow: DuctFlow, pts: np.ndarray, a: np.ndarray | float, rho: float, mu: float
) -> np.ndarray:
    """(m, 3) array of beta_h, Re_h and dwall_n."""
    m = len(np.atleast_2d(pts))
    a = np.broadcast_to(np.asarray(a, dtype=float), (m,))
    dh = flow.poly.hydraulic_diameter
    u_mean = flow.scale * flow.flow_rate_scaled() / flow.poly.area
    return np.column_stack(
        [a / dh, np.full(m, rho * u_mean * dh / mu), flow.poly.wall_distance(pts) / a]
    )


def add_columns(df: pd.DataFrame, feats: np.ndarray, names: tuple[str, ...]) -> pd.DataFrame:
    out = df.copy()
    for i, n in enumerate(names):
        out[n] = feats[:, i]
    return out
