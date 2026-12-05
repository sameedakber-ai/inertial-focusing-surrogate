"""Load the Su et al. (2021) DNS lift databases and map them to physical coordinates.

Source: J. Su, X. Chen, Y. Zhu and G. Hu, Lab Chip 21 (2021) 2544-2556,
doi:10.1039/D1LC00225B, Electronic Supplementary Information, files
``lift_database_{rectangular,triangular,semicircular}.data``. These are the
rectangular (R), triangular (T) and semicircular (S) datasets used by
Ward-Bond et al. (2026); the trapezoidal set (P) of that work is not public.

Conventions of the source (ESI text and its MATLAB script):
- Positions are 2y/H along the short axis (rectangle) or the symmetry axis
  (triangle, semicircle) and 2z/H along the other in-plane axis; the origin is
  the channel centre (rectangle) or the centre of the symmetry axis.
- Rectangle: height H, width AR H. Triangle: isosceles, base = height = H,
  base at 2y/H = -1, apex at 2y/H = +1. Semicircle: radius H, flat wall at
  2y/H = -1.
- Re = rho U_m H / mu, with U_m the maximum velocity; kappa = a / H with a the
  particle diameter.
- Lift: F = C_L^Su rho U_m^2 a^4 / H^2 (components C_Ly along y, C_Lz along z).

Our coordinates: x = (z H / 2) horizontal, y = (y H / 2) vertical; C_Lx is the
source C_Lz and C_Ly the source C_Ly.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ifs.flow import geometry as geo

FILES = {
    "R": "lift_database_rectangular.data",
    "T": "lift_database_triangular.data",
    "S": "lift_database_semicircular.data",
}
GEOMETRY_NAMES = {"R": "rectangular", "T": "triangular", "S": "semicircular"}


def cross_section(geom: str, H: float, AR: float = 1.0) -> geo.Polygon:
    """Polygon of a source cross-section in our coordinates (metres).

    Args:
        geom: "R", "T" or "S".
        H: channel height (short side, triangle height, semicircle radius), m.
        AR: aspect ratio (rectangle only).
    """
    if geom == "R":
        return geo.rectangle(AR * H, H)
    if geom == "T":
        v = np.array([[-H / 2, -H / 2], [H / 2, -H / 2], [0.0, H / 2]])
        return geo.Polygon(v, "triangle")
    if geom == "S":
        p = geo.semicircle(2 * H)
        return p.shifted(0.0, -H / 2)
    raise ValueError(f"unknown geometry {geom}")


def load_su(raw_dir: Path, geom: str, H: float, rho: float, mu: float) -> pd.DataFrame:
    """Read one Su database into a table in physical units.

    Returns columns: geom, AR, Re_c, kappa, a [m], U_m [m/s], H [m], x, y [m],
    cl_su_x, cl_su_y (source lift coefficients, x = source z), point_id.
    """
    d = np.loadtxt(Path(raw_dir) / FILES[geom])
    if geom == "R":
        AR, Re, kappa, y2, z2, cly, clz = d.T
    else:
        Re, kappa, y2, z2, cly, clz = d.T
        AR = np.ones(len(d))
    df = pd.DataFrame(
        {
            "geom": geom,
            "AR": AR,
            "Re_c": Re,
            "kappa": kappa,
            "a": kappa * H,
            "U_m": Re * mu / (rho * H),
            "H": H,
            "x": z2 * H / 2,
            "y": y2 * H / 2,
            "cl_su_x": clz,
            "cl_su_y": cly,
        }
    )
    df["point_id"] = [f"{geom}{i:05d}" for i in range(len(df))]
    return df


def convert_lift(cl_su: np.ndarray, a: np.ndarray, U_m: np.ndarray, w: np.ndarray, H: float):
    """Convert Su lift coefficients to the Ward-Bond definition C_L = F / (rho w^2 a^2).

    Eqn (S1) of Ward-Bond et al.: C_L = C_L^Su a^2 U_m^2 / (w^2 H^2), with w
    the undisturbed velocity at the particle centre.
    """
    return cl_su * (a * U_m / (w * H))[:, None] ** 2
