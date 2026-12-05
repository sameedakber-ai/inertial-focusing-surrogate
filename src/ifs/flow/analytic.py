"""Analytic fully developed laminar duct flows for solver verification.

All solve the dimensionless Poisson problem  w_xx + w_yy = -1  in the
cross-section with w = 0 on the walls (velocity scaled by G L^2 / mu where
G = -dp/dz). Each function returns a dict with w, wx, wy, wxx, wyy, wxy at
(m,) points.
"""

from __future__ import annotations

import numpy as np

Fields = dict[str, np.ndarray]


def circle(x: np.ndarray, y: np.ndarray, radius: float) -> Fields:
    """Hagen-Poiseuille: w = (R^2 - r^2) / 4, centred at the origin."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    z = np.zeros_like(x)
    return {
        "w": (radius**2 - x**2 - y**2) / 4,
        "wx": -x / 2,
        "wy": -y / 2,
        "wxx": z - 0.5,
        "wyy": z - 0.5,
        "wxy": z,
    }


def equilateral_triangle(x: np.ndarray, y: np.ndarray, side: float) -> Fields:
    """Closed form for the equilateral triangle of :func:`ifs.flow.geometry.equilateral_triangle`.

    With L_i the signed distances to the three sides (positive inside), the sum
    L_1 + L_2 + L_3 equals the height h, and w = L_1 L_2 L_3 / h solves the
    problem because laplacian(L_1 L_2 L_3) = -(L_1 + L_2 + L_3) for unit
    normals at 120 degrees.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    h = side * np.sqrt(3) / 2
    verts = np.array([[-side / 2, -h / 3], [side / 2, -h / 3], [0.0, 2 * h / 3]])
    normals, offsets = [], []
    for i in range(3):
        a, b = verts[i], verts[(i + 1) % 3]
        t = (b - a) / np.linalg.norm(b - a)
        n = np.array([-t[1], t[0]])  # inward for counter-clockwise order
        normals.append(n)
        offsets.append(n @ a)
    L = [n[0] * x + n[1] * y - c for n, c in zip(normals, offsets, strict=True)]
    nx = [n[0] for n in normals]
    ny = [n[1] for n in normals]
    L1, L2, L3 = L
    w = L1 * L2 * L3 / h

    def d1(c: list[float]) -> np.ndarray:
        return (c[0] * L2 * L3 + c[1] * L1 * L3 + c[2] * L1 * L2) / h

    def d2(c: list[float], e: list[float]) -> np.ndarray:
        return (
            (c[0] * e[1] + c[1] * e[0]) * L3
            + (c[0] * e[2] + c[2] * e[0]) * L2
            + (c[1] * e[2] + c[2] * e[1]) * L1
        ) / h

    return {
        "w": w,
        "wx": d1(nx),
        "wy": d1(ny),
        "wxx": d2(nx, nx),
        "wyy": d2(ny, ny),
        "wxy": d2(nx, ny),
    }


def rectangle(
    x: np.ndarray, y: np.ndarray, width: float, height: float, n_terms: int = 201
) -> Fields:
    """Series solution for the rectangle [-W/2, W/2] x [-H/2, H/2].

    With a = W/2, b = H/2 and odd n, k_n = n pi / (2 a):
        w = (a^2 - x^2)/2 - (16 a^2 / pi^3) sum_n (-1)^((n-1)/2) / n^3
            * cosh(k_n y) / cosh(k_n b) * cos(k_n x).
    The cosh ratio is evaluated as exp(k_n (|y| - b)) (1 + e^{-2 k_n |y|}) /
    (1 + e^{-2 k_n b}) to avoid overflow.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    a, b = width / 2, height / 2
    w = (a**2 - x**2) / 2
    wx = -x
    wxx = -np.ones_like(x)
    wy = np.zeros_like(x)
    wyy = np.zeros_like(x)
    wxy = np.zeros_like(x)
    c0 = 16 * a**2 / np.pi**3
    ay = np.abs(y)
    sgn = np.sign(y)
    for n in range(1, 2 * n_terms, 2):
        k = n * np.pi / (2 * a)
        s = (-1) ** ((n - 1) // 2) / n**3
        den = 1 + np.exp(-2 * k * b)
        ch = np.exp(k * (ay - b)) * (1 + np.exp(-2 * k * ay)) / den  # cosh(ky)/cosh(kb)
        sh = np.exp(k * (ay - b)) * (1 - np.exp(-2 * k * ay)) / den * sgn  # sinh(ky)/cosh(kb)
        cx, sx = np.cos(k * x), np.sin(k * x)
        w -= c0 * s * ch * cx
        wx -= c0 * s * ch * (-k * sx)
        wy -= c0 * s * k * sh * cx
        wxx -= c0 * s * ch * (-(k**2) * cx)
        wyy -= c0 * s * k**2 * ch * cx
        wxy -= c0 * s * k * sh * (-k * sx)
    return {"w": w, "wx": wx, "wy": wy, "wxx": wxx, "wyy": wyy, "wxy": wxy}
