"""Design spaces: unit-box parameters to cross-sections, with fabrication checks.

(a) rectangle: aspect ratio AR in [ar_min, ar_max]; height H0, width AR H0.
(b) trapezoid: bottom width W0, height H0, left and right side-wall angles
    phi_L, phi_R from the vertical in [-phi_max, phi_max] (positive leans outward).
(c) spline: K control radii in [r_min, r_max] at equal angles, periodic cubic
    spline in log-radius (star-shaped), scaled to a fixed area A0.

Fabrication constraints (checked, infeasible designs are penalised by the
objective): every wall-to-wall width at least ``min_feature`` (approximated by
twice the largest inscribed distance being at least ``min_inradius``), radius
of curvature of convex boundary parts at least ``min_curvature_radius``, and
the top wall of the trapezoid at least ``min_feature`` wide. Convexity is not
required.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ifs.config import Cfg
from ifs.flow import geometry as geo


@dataclass
class Design:
    poly: geo.Polygon
    params: dict[str, float]
    feasible: bool
    reason: str = ""


def dims(space: str, cfg: Cfg) -> int:
    return {"rectangle": 1, "trapezoid": 2, "spline": int(cfg.e4.spline_k)}[space]


def make(space: str, u: np.ndarray, cfg: Cfg) -> Design:
    e = cfg.e4
    H0 = cfg.e4.H0
    u = np.clip(np.asarray(u, dtype=float), 0, 1)
    if space == "rectangle":
        ar = e.ar_min + u[0] * (e.ar_max - e.ar_min)
        return Design(geo.rectangle(ar * H0, H0), {"AR": ar}, True)
    if space == "trapezoid":
        pl, pr = (-e.phi_max + 2 * e.phi_max * u[:2]) * np.pi / 180
        W0 = e.trap_bottom * H0
        v = np.array(
            [
                [-W0 / 2, 0.0],
                [W0 / 2, 0.0],
                [W0 / 2 + H0 * np.tan(pr), H0],
                [-W0 / 2 - H0 * np.tan(pl), H0],
            ]
        )
        top = v[2, 0] - v[3, 0]
        poly = geo.Polygon(v, "trapezoid")
        ok = top >= e.min_feature * H0
        return Design(
            poly,
            {"phi_L_deg": float(np.degrees(pl)), "phi_R_deg": float(np.degrees(pr))},
            bool(ok),
            "" if ok else "top wall narrower than the minimum feature",
        )
    if space == "spline":
        r = e.r_min + u * (e.r_max - e.r_min)
        p = geo.spline_shape(r, n=int(e.spline_vertices))
        p = p.scaled(np.sqrt(e.area / p.area) * H0)
        return _check_spline(p, r, cfg)
    raise ValueError(space)


def _check_spline(p: geo.Polygon, r: np.ndarray, cfg: Cfg) -> Design:
    e = cfg.e4
    H0 = e.H0
    v = p.vertices
    # radius of curvature from three consecutive vertices (positive on convex parts)
    a, b, c = np.roll(v, 1, 0), v, np.roll(v, -1, 0)
    cross = (b - a)[:, 0] * (c - b)[:, 1] - (b - a)[:, 1] * (c - b)[:, 0]
    la, lb, lc = (np.linalg.norm(x, axis=1) for x in (b - a, c - b, c - a))
    with np.errstate(divide="ignore", invalid="ignore"):
        radius = la * lb * lc / (2 * np.abs(cross))
    convex = cross > 0
    rmin = float(np.min(radius[convex])) if convex.any() else np.inf
    # inradius: largest wall distance over a grid of interior points
    xmin, xmax, ymin, ymax = p.bbox
    xs, ys = np.meshgrid(np.linspace(xmin, xmax, 60), np.linspace(ymin, ymax, 60))
    pts = np.column_stack([xs.ravel(), ys.ravel()])
    pts = pts[p.contains(pts)]
    inr = float(p.wall_distance(pts).max())
    reasons = []
    if rmin < e.min_curvature_radius * H0:
        reasons.append("corner radius below the minimum")
    if 2 * inr < e.min_feature * H0:
        reasons.append("too thin")
    params = {f"r{k}": float(x) for k, x in enumerate(r)}
    params["min_curvature_radius_um"] = rmin * 1e6
    params["inradius_um"] = inr * 1e6
    return Design(p, params, not reasons, "; ".join(reasons))
