"""Channel cross-sections as closed polygons.

Every cross-section is a simple polygon with counter-clockwise vertices in
metres (or in any consistent length unit). Curved walls (circle, semicircle,
spline) are represented by a dense polygon; the geometric error of an N-gon
inscribed in a circle of radius R is about R (pi/N)^2 / 2 in the radial
direction, about 5e-6 R for the default N = 1024.

Coordinates: x horizontal, y vertical, flow along z (out of the plane).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import CubicSpline

N_CURVE_DEFAULT = 1024


@dataclass(frozen=True)
class Polygon:
    """A simple closed polygon.

    Attributes:
        vertices: (n, 2) counter-clockwise vertices, first vertex not repeated.
        name: short label.
    """

    vertices: np.ndarray
    name: str = "polygon"
    _edges: tuple[np.ndarray, np.ndarray] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        v = np.asarray(self.vertices, dtype=float)
        if signed_area(v) < 0:
            v = v[::-1].copy()
        object.__setattr__(self, "vertices", v)
        object.__setattr__(self, "_edges", (v, np.roll(v, -1, axis=0)))

    @property
    def area(self) -> float:
        """Cross-sectional area A."""
        return float(signed_area(self.vertices))

    @property
    def perimeter(self) -> float:
        """Wetted perimeter P."""
        a, b = self._edges
        return float(np.linalg.norm(b - a, axis=1).sum())

    @property
    def hydraulic_diameter(self) -> float:
        """D_h = 4 A / P."""
        return 4.0 * self.area / self.perimeter

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        """(xmin, xmax, ymin, ymax)."""
        v = self.vertices
        return (
            float(v[:, 0].min()),
            float(v[:, 0].max()),
            float(v[:, 1].min()),
            float(v[:, 1].max()),
        )

    def contains(self, pts: np.ndarray) -> np.ndarray:
        """Even-odd point-in-polygon test for (m, 2) points; returns (m,) bool."""
        p = np.atleast_2d(np.asarray(pts, dtype=float))
        a, b = self._edges
        x, y = p[:, 0:1], p[:, 1:2]
        ay, by = a[None, :, 1], b[None, :, 1]
        ax, bx = a[None, :, 0], b[None, :, 0]
        cond = (ay > y) != (by > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xint = ax + (y - ay) * (bx - ax) / (by - ay)
        cross = cond & (x < xint)
        return (cross.sum(axis=1) % 2) == 1

    def wall_distance(self, pts: np.ndarray) -> np.ndarray:
        """Euclidean distance from (m, 2) points to the nearest wall; (m,)."""
        p = np.atleast_2d(np.asarray(pts, dtype=float))
        a, b = self._edges
        out = np.full(len(p), np.inf)
        chunk = max(1, 2_000_000 // max(len(a), 1))
        for s in range(0, len(p), chunk):
            q = p[s : s + chunk, None, :]
            ab = (b - a)[None]
            t = np.clip(((q - a[None]) * ab).sum(-1) / (ab * ab).sum(-1), 0.0, 1.0)
            proj = a[None] + t[..., None] * ab
            out[s : s + chunk] = np.linalg.norm(q - proj, axis=-1).min(axis=1)
        return out

    def ray_hits(self, origins: np.ndarray, direction: np.ndarray) -> np.ndarray:
        """Distance along a unit direction from (m, 2) origins to the first wall.

        Args:
            origins: (m, 2) points, assumed inside.
            direction: (2,) unit vector.

        Returns:
            (m,) distances (inf if no hit).
        """
        o = np.atleast_2d(np.asarray(origins, dtype=float))
        d = np.asarray(direction, dtype=float)
        a, b = self._edges
        e = b - a  # (n, 2)
        denom = d[0] * e[:, 1] - d[1] * e[:, 0]  # cross(d, e)
        out = np.full(len(o), np.inf)
        ok = np.abs(denom) > 1e-300
        a, e, denom = a[ok], e[ok], denom[ok]
        chunk = max(1, 2_000_000 // max(len(a), 1))
        for s in range(0, len(o), chunk):
            w = a[None] - o[s : s + chunk, None, :]  # (m, n, 2)
            t = (w[..., 0] * e[None, :, 1] - w[..., 1] * e[None, :, 0]) / denom[None]
            u = (w[..., 0] * d[1] - w[..., 1] * d[0]) / denom[None]
            valid = (t > 0) & (u >= 0) & (u <= 1)
            t = np.where(valid, t, np.inf)
            out[s : s + chunk] = t.min(axis=1)
        return out

    def scaled(self, factor: float) -> Polygon:
        return Polygon(self.vertices * factor, self.name)

    def shifted(self, dx: float, dy: float) -> Polygon:
        return Polygon(self.vertices + np.array([dx, dy]), self.name)


def signed_area(v: np.ndarray) -> float:
    """Shoelace signed area of (n, 2) vertices; positive if counter-clockwise."""
    x, y = v[:, 0], v[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def rectangle(width: float, height: float) -> Polygon:
    """Rectangle centred at the origin: width along x, height along y."""
    w, h = width / 2, height / 2
    return Polygon(np.array([[-w, -h], [w, -h], [w, h], [-w, h]]), f"rect_{width:g}x{height:g}")


def circle(diameter: float, n: int = N_CURVE_DEFAULT) -> Polygon:
    """Circle centred at the origin."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    r = diameter / 2
    return Polygon(np.column_stack([r * np.cos(t), r * np.sin(t)]), f"circle_{diameter:g}")


def equilateral_triangle(side: float) -> Polygon:
    """Equilateral triangle with a horizontal base, centroid at the origin."""
    h = side * np.sqrt(3) / 2
    v = np.array([[-side / 2, -h / 3], [side / 2, -h / 3], [0.0, 2 * h / 3]])
    return Polygon(v, f"tri_{side:g}")


def semicircle(diameter: float, n: int = N_CURVE_DEFAULT) -> Polygon:
    """Semicircle with the flat wall on y = 0 and the arc above it."""
    r = diameter / 2
    t = np.linspace(0, np.pi, n)
    arc = np.column_stack([r * np.cos(t), r * np.sin(t)])
    return Polygon(arc, f"semicircle_{diameter:g}")


def trapezoid(bottom: float, top: float, height: float, skew: float = 0.0) -> Polygon:
    """Trapezoid with horizontal bottom and top walls, centred on x = 0 at the bottom.

    ``skew`` shifts the top wall horizontally (0 gives an isosceles trapezoid).
    """
    v = np.array(
        [
            [-bottom / 2, 0.0],
            [bottom / 2, 0.0],
            [top / 2 + skew, height],
            [-top / 2 + skew, height],
        ]
    )
    return Polygon(v, f"trap_{bottom:g}_{top:g}_{height:g}")


def right_trapezoid(width: float, h_short: float, h_long: float) -> Polygon:
    """Trapezoid with a flat bottom, two vertical walls of heights h_short (left)
    and h_long (right), and a sloped top. This is the shape used in many
    trapezoidal inertial-focusing studies."""
    v = np.array([[0.0, 0.0], [width, 0.0], [width, h_long], [0.0, h_short]])
    return Polygon(v, f"rtrap_{width:g}_{h_short:g}_{h_long:g}")


def spline_shape(radii: np.ndarray, n: int = 1024, scale: float = 1.0) -> Polygon:
    """Star-shaped closed curve r(theta) through K control radii at equal angles.

    A periodic cubic spline interpolates log-radii so the curve stays positive.

    Args:
        radii: (K,) positive control radii at angles 2 pi k / K.
        n: number of polygon vertices.
        scale: multiplies all radii.
    """
    r = np.asarray(radii, dtype=float)
    k = len(r)
    th = np.linspace(0, 2 * np.pi, k + 1)
    logr = np.log(np.append(r, r[0]))
    cs = CubicSpline(th, logr, bc_type="periodic")
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rr = scale * np.exp(cs(t))
    return Polygon(np.column_stack([rr * np.cos(t), rr * np.sin(t)]), "spline")
