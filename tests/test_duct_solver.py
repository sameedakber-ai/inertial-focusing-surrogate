"""The duct solver converges to analytic solutions (rectangle, circle, triangle)."""

import numpy as np
import pytest

from ifs.flow import analytic as an
from ifs.flow import duct_solver as ds
from ifs.flow import geometry as g

CASES = {
    "rectangle": (g.rectangle(2.0, 1.0), lambda x, y: an.rectangle(x, y, 2.0, 1.0)),
    "circle": (g.circle(1.0, n=512), lambda x, y: an.circle(x, y, 0.5)),
    "triangle": (g.equilateral_triangle(1.0), lambda x, y: an.equilateral_triangle(x, y, 1.0)),
}


def _points(poly, n=400, band=0.08, seed=0):
    rng = np.random.default_rng(seed)
    xmin, xmax, ymin, ymax = poly.bbox
    p = np.column_stack([rng.uniform(xmin, xmax, 4 * n), rng.uniform(ymin, ymax, 4 * n)])
    p = p[poly.contains(p)]
    lc = min(xmax - xmin, ymax - ymin)
    return p[poly.wall_distance(p) > band * lc][:n]


def _err(poly, ref, n_cells):
    p = _points(poly)
    r = ref(p[:, 0], p[:, 1])
    e = ds.solve(poly, n_cells).eval(p, scaled=True)
    return {k: np.abs(e[k] - r[k]).max() / max(np.abs(r[k]).max(), 1e-12) for k in ds.FIELDS}


@pytest.mark.parametrize("name", list(CASES))
def test_converges(name):
    poly, ref = CASES[name]
    coarse, fine = _err(poly, ref, 40), _err(poly, ref, 80)
    assert fine["w"] < 5e-3
    for k in ("wx", "wy", "wxx", "wyy"):
        assert fine[k] < 2e-2, (k, fine[k])
    # error decreases under refinement (circle hits the polygon floor quickly)
    if name != "circle":
        assert fine["w"] < coarse["w"] / 2


def test_analytic_satisfy_poisson():
    """Each analytic field has w_xx + w_yy = -1."""
    x = np.array([0.1, -0.2, 0.05])
    y = np.array([0.05, 0.1, -0.1])
    for f in (
        an.rectangle(x, y, 2.0, 1.0),
        an.circle(x, y, 0.5),
        an.equilateral_triangle(x, y, 1.0),
    ):
        assert np.allclose(f["wxx"] + f["wyy"], -1.0, atol=1e-10)


def test_scaling_to_max_and_mean_velocity():
    poly = g.circle(1.0, n=512)
    f = ds.solve(poly, 60).set_max_velocity(2.0)
    assert abs(f.eval(np.zeros((1, 2)))["w"][0] - 2.0) < 1e-3
    f.set_mean_velocity(1.0)  # Poiseuille: u_max = 2 u_mean
    assert abs(f.eval(np.zeros((1, 2)))["w"][0] - 2.0) < 2e-2
