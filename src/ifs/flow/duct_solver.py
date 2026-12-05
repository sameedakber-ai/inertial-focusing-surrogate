"""Fully developed laminar flow in a straight duct of arbitrary cross-section.

The axial velocity w(x, y) satisfies  mu (w_xx + w_yy) = dp/dz  with w = 0 on
the walls. We solve the scaled problem  w_xx + w_yy = -1  (w has units of
length^2; the physical velocity is (-dp/dz / mu) w) and rescale afterwards to
a requested maximum or mean velocity.

Discretisation: second-order finite differences on a uniform Cartesian grid
masked by the polygon. Nodes next to the wall use the Shortley-Weller
stencil: the arm towards the wall is shortened to the exact distance to the
wall, where w = 0. First and second derivatives on the grid use the same
(possibly shortened) arms; the mixed derivative uses the central 4-point
stencil where all four diagonal neighbours are inside. Grid fields are
extended outside the domain by nearest-interior values and interpolated with
cubic B-splines (``scipy.ndimage.map_coordinates``). Values within about two
grid spacings of a wall are therefore less accurate; the lift model is never
evaluated there because particle centres are kept at least half a particle
diameter from the walls.

Verification against analytic solutions is in ``ifs.experiments.e0_reproduce``
and ``tests/test_duct_solver.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy import ndimage
from scipy.optimize import minimize
from scipy.sparse.linalg import spsolve

from ifs.flow.geometry import Polygon

FIELDS = ("w", "wx", "wy", "wxx", "wyy", "wxy")
_MIN_ARM = 1e-6  # arms shorter than this fraction of h are clipped (conditioning)


@dataclass
class DuctFlow:
    """Solved duct flow on a masked grid.

    Attributes:
        poly: cross-section.
        h: grid spacing (length).
        x0, y0: coordinates of grid node (0, 0).
        mask: (ny, nx) bool, True inside.
        grid: dict of (ny, nx) arrays for each name in FIELDS, in scaled units
            (w in length^2, wx in length, second derivatives dimensionless),
            extended outside the mask.
        scale: multiplier converting scaled w to physical velocity (set by
            :meth:`set_max_velocity` or :meth:`set_mean_velocity`; 1 by default).
    """

    poly: Polygon
    h: float
    x0: float
    y0: float
    mask: np.ndarray
    grid: dict[str, np.ndarray]
    scale: float = 1.0

    def _coords(self, pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(pts, dtype=float))
        return np.vstack([(p[:, 1] - self.y0) / self.h, (p[:, 0] - self.x0) / self.h])

    def eval(self, pts: np.ndarray, scaled: bool = False) -> dict[str, np.ndarray]:
        """Velocity and derivatives at (m, 2) points.

        Returns a dict of (m,) arrays: w [velocity], wx, wy [velocity/length],
        wxx, wyy, wxy [velocity/length^2] in physical units (times ``scale``),
        or in scaled units if ``scaled``.
        """
        c = self._coords(pts)
        f = 1.0 if scaled else self.scale
        return {
            k: f * ndimage.map_coordinates(self._spline[k], c, order=3, prefilter=False)
            for k in FIELDS
        }

    def __post_init__(self) -> None:
        self._spline = {k: ndimage.spline_filter(v, order=3) for k, v in self.grid.items()}

    @property
    def interior_points(self) -> np.ndarray:
        """(m, 2) coordinates of the interior grid nodes."""
        iy, ix = np.nonzero(self.mask)
        return np.column_stack([self.x0 + ix * self.h, self.y0 + iy * self.h])

    def flow_rate_scaled(self) -> float:
        """Integral of scaled w over the cross-section (midpoint rule, O(h))."""
        return float(self.grid["w"][self.mask].sum() * self.h**2)

    def max_scaled(self) -> tuple[float, np.ndarray]:
        """Maximum of scaled w and its location (grid argmax polished by Nelder-Mead)."""
        w = np.where(self.mask, self.grid["w"], -np.inf)
        iy, ix = np.unravel_index(int(np.argmax(w)), w.shape)
        p0 = np.array([self.x0 + ix * self.h, self.y0 + iy * self.h])
        res = minimize(
            lambda p: -float(self.eval(p[None], scaled=True)["w"][0]),
            p0,
            method="Nelder-Mead",
            options={"xatol": 1e-4 * self.h, "fatol": 1e-14},
        )
        return -float(res.fun), np.asarray(res.x)

    def set_max_velocity(self, u_max: float) -> DuctFlow:
        """Scale so that the maximum velocity equals ``u_max``."""
        self.scale = u_max / self.max_scaled()[0]
        return self

    def set_mean_velocity(self, u_mean: float) -> DuctFlow:
        """Scale so that the mean velocity (flow rate / area) equals ``u_mean``."""
        self.scale = u_mean * self.poly.area / self.flow_rate_scaled()
        return self


def _arms(poly: Polygon, xs: np.ndarray, ys: np.ndarray, mask: np.ndarray, h: float):
    """Arm lengths to the next node or the wall in +x, -x, +y, -y; each (ny, nx)."""
    ny, nx = mask.shape
    arms = {}
    dirs = {"E": (0, 1), "W": (0, -1), "N": (1, 0), "S": (-1, 0)}
    vec = {"E": (1.0, 0.0), "W": (-1.0, 0.0), "N": (0.0, 1.0), "S": (0.0, -1.0)}
    pad = np.pad(mask, 1, constant_values=False)
    for k, (dy, dx) in dirs.items():
        nb = pad[1 + dy : 1 + dy + ny, 1 + dx : 1 + dx + nx]
        arm = np.full(mask.shape, h)
        need = mask & ~nb
        iy, ix = np.nonzero(need)
        if len(iy):
            pts = np.column_stack([xs[ix], ys[iy]])
            d = poly.ray_hits(pts, np.array(vec[k]))
            arm[iy, ix] = np.clip(d, _MIN_ARM * h, h)
        arms[k] = arm
    return arms


def solve(poly: Polygon, n_cells: int) -> DuctFlow:
    """Solve w_xx + w_yy = -1, w = 0 on the walls.

    Args:
        poly: cross-section.
        n_cells: number of grid cells across the larger side of the bounding box.

    Returns:
        A :class:`DuctFlow` with grid fields in scaled units.
    """
    xmin, xmax, ymin, ymax = poly.bbox
    h = max(xmax - xmin, ymax - ymin) / n_cells
    nx = round((xmax - xmin) / h) + 3
    ny = round((ymax - ymin) / h) + 3
    x0, y0 = xmin - h, ymin - h
    xs = x0 + h * np.arange(nx)
    ys = y0 + h * np.arange(ny)
    X, Y = np.meshgrid(xs, ys)
    mask = poly.contains(np.column_stack([X.ravel(), Y.ravel()])).reshape(ny, nx)
    # Nodes lying (numerically) on the wall are treated as wall nodes.
    on_wall = poly.wall_distance(np.column_stack([X[mask], Y[mask]])) < _MIN_ARM * h
    if on_wall.any():
        iy, ix = np.nonzero(mask)
        mask[iy[on_wall], ix[on_wall]] = False
    arms = _arms(poly, xs, ys, mask, h)

    idx = -np.ones(mask.shape, dtype=np.int64)
    n = int(mask.sum())
    idx[mask] = np.arange(n)
    iy, ix = np.nonzero(mask)
    hE, hW, hN, hS = (arms[k][iy, ix] for k in "EWNS")
    diag = -2.0 / (hE * hW) - 2.0 / (hN * hS)
    rows, cols, vals = [np.arange(n)], [np.arange(n)], [diag]
    for (dy, dx), coef in (
        ((0, 1), 2.0 / (hE * (hE + hW))),
        ((0, -1), 2.0 / (hW * (hE + hW))),
        ((1, 0), 2.0 / (hN * (hN + hS))),
        ((-1, 0), 2.0 / (hS * (hN + hS))),
    ):
        jy, jx = iy + dy, ix + dx
        inside = (jy >= 0) & (jy < mask.shape[0]) & (jx >= 0) & (jx < mask.shape[1])
        inside[inside] &= mask[jy[inside], jx[inside]]
        # a neighbour counts only if the arm is a full step
        full = np.isclose({(0, 1): hE, (0, -1): hW, (1, 0): hN, (-1, 0): hS}[(dy, dx)], h)
        use = inside & full
        rows.append(np.nonzero(use)[0])
        cols.append(idx[jy[use], jx[use]])
        vals.append(coef[use])
    A = sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)
    )
    sol = spsolve(A.tocsc(), -np.ones(n))
    W = np.zeros(mask.shape)
    W[mask] = sol
    grid = _derivatives(W, mask, arms, h)
    return DuctFlow(poly=poly, h=h, x0=x0, y0=y0, mask=mask, grid=grid)


def _shift(a: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Value of the neighbour at offset (dy, dx); zero outside the array."""
    out = np.zeros_like(a)
    ny, nx = a.shape
    ys = slice(max(dy, 0), ny + min(dy, 0))
    yd = slice(max(-dy, 0), ny + min(-dy, 0))
    xs = slice(max(dx, 0), nx + min(dx, 0))
    xd = slice(max(-dx, 0), nx + min(-dx, 0))
    out[yd, xd] = a[ys, xs]
    return out


def _derivatives(
    W: np.ndarray, mask: np.ndarray, arms: dict[str, np.ndarray], h: float
) -> dict[str, np.ndarray]:
    """Grid derivatives with Shortley-Weller arms; fields extended outside the mask."""

    def nb(dy: int, dx: int, arm: np.ndarray) -> np.ndarray:
        v = _shift(W, dy, dx)
        return np.where(np.isclose(arm, h), v, 0.0)  # wall value is 0

    hE, hW, hN, hS = arms["E"], arms["W"], arms["N"], arms["S"]
    uE, uW, uN, uS = nb(0, 1, hE), nb(0, -1, hW), nb(1, 0, hN), nb(-1, 0, hS)
    wx = (hW**2 * (uE - W) + hE**2 * (W - uW)) / (hE * hW * (hE + hW))
    wy = (hS**2 * (uN - W) + hN**2 * (W - uS)) / (hN * hS * (hN + hS))
    wxx = 2.0 * ((uE - W) / hE - (W - uW) / hW) / (hE + hW)
    wyy = 2.0 * ((uN - W) / hN - (W - uS) / hS) / (hN + hS)
    diag_ok = mask.copy()
    for dy, dx in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        diag_ok &= _shift(mask.astype(float), dy, dx) > 0.5
    wxy = (_shift(W, 1, 1) - _shift(W, 1, -1) - _shift(W, -1, 1) + _shift(W, -1, -1)) / (4 * h * h)
    valid_xy = diag_ok
    grid = {"w": W, "wx": wx, "wy": wy, "wxx": wxx, "wyy": wyy, "wxy": wxy}
    # Extend each field outside its valid region by the nearest valid value.
    _, (jy, jx) = ndimage.distance_transform_edt(~mask, return_indices=True)
    _, (ky, kx) = ndimage.distance_transform_edt(~valid_xy, return_indices=True)
    out = {}
    for k, v in grid.items():
        if k == "wxy":
            out[k] = v[ky, kx]
        elif k == "w":
            # keep the zero wall value outside so w is continuous across the wall
            out[k] = np.where(mask, v, 0.0)
        else:
            out[k] = v[jy, jx]
    return out
