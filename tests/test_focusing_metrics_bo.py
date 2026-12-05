"""Equilibrium finder on a synthetic field; coverage and reliability; BO on an analytic function."""

import numpy as np

from ifs import focusing as foc
from ifs import metrics
from ifs.design import bo


def _grid(h=0.02, lim=1.0):
    xs = np.arange(-lim + h / 2, lim, h)
    X, Y = np.meshgrid(xs, xs)
    return np.column_stack([X.ravel(), Y.ravel()]), h


def test_finds_known_zeros_and_stability():
    """F = (x (1 - x^2) ... ) style field with zeros at x in {-0.6, 0, 0.6} on each axis.

    F_x = -x (x^2 - c^2), F_y = -y (y^2 - c^2), c = 0.6: zeros at the 9 grid
    combinations. Stable where both factors give negative slope: x, y in {+-c}
    (4 stable nodes); (0, 0) is an unstable node; the other 4 are saddles.
    """
    c = 0.6

    def force(p):
        x, y = p[:, 0], p[:, 1]
        return np.column_stack([-x * (x**2 - c**2), -y * (y**2 - c**2)])

    grid, h = _grid()
    eq = foc.find_zeros(force, grid, h, lambda x: bool(np.all(np.abs(x) < 1)))
    pts = np.array([e.x for e in eq])
    assert len(eq) == 9
    stable = np.array([e.x for e in eq if e.stable])
    assert len(stable) == 4
    assert np.allclose(np.sort(np.abs(stable).ravel()), c, atol=1e-6)
    assert np.min(np.linalg.norm(pts, axis=1)) < 1e-6


def test_match_clusters_probability():
    mean = [foc.Equilibrium(np.array([0.5, 0.0]), np.array([-1, -1]), True)]
    rng = np.random.default_rng(0)
    members = [
        [
            foc.Equilibrium(
                np.array([0.5, 0.0]) + 0.01 * rng.normal(size=2), np.array([-1, -1]), True
            )
        ]
        for _ in range(8)
    ] + [[], []]
    cl = foc.match_clusters(mean, members, radius=0.1, level=0.9)
    assert len(cl) == 1
    assert abs(cl[0]["p_exist"] - 0.8) < 1e-12
    assert foc.inside_ellipse(
        cl[0]["member_mean"], cl[0]["member_mean"], cl[0]["cov"], cl[0]["chi2"]
    )


def test_coverage_and_reliability_gaussian():
    rng = np.random.default_rng(1)
    n = 200_000
    mean = np.zeros((n, 2))
    sd = np.full((n, 2), 2.0)
    y = rng.normal(0, 2.0, size=(n, 2))
    cov = metrics.interval_coverage(mean, sd, y, 0.9)
    assert np.allclose(cov, 0.9, atol=0.005)
    lv = np.array([0.5, 0.8, 0.95])
    rel = metrics.reliability_curve(mean, sd, y, lv)
    assert np.allclose(rel, lv[:, None], atol=0.005)
    # overconfident: sd too small gives under-coverage
    assert metrics.interval_coverage(mean, sd / 2, y, 0.9).max() < 0.7


def test_angle_and_magnitude_errors():
    p = np.array([[1.0, 0.0], [0.0, 2.0]])
    t = np.array([[0.0, 1.0], [0.0, 1.0]])
    assert np.allclose(metrics.angle_error_deg(p, t), [90.0, 0.0])
    assert np.allclose(metrics.magnitude_error_pct(p, t), [0.0, 100.0])


def test_bo_finds_optimum_of_analytic_function():
    def f(u):
        return float(-((u[0] - 0.3) ** 2) - (u[1] - 0.7) ** 2), {}

    r = bo.maximise(f, 2, n_init=6, n_iter=14, seed=0)
    best = r.X[r.best_index]
    assert np.linalg.norm(best - [0.3, 0.7]) < 0.05


def test_e3_gate_helpers():
    from ifs.experiments.e3_focusing import (
        expected_ranges,
        face_axis_deviation_deg,
        location_check,
    )

    lit = {
        "groups": [
            {"range": [0.77, 0.87], "count": 2},
            {"range": [0.50, 0.60], "count": 2},
        ]
    }
    r = expected_ranges(lit)
    assert r == [(0.5, 0.6), (0.5, 0.6), (0.77, 0.87), (0.77, 0.87)]
    assert location_check([0.8, 0.55, 0.52, 0.85], None, r) == [True] * 4
    assert location_check([0.8, 0.55, 0.40, 0.85], None, r) == [False, True, True, True]
    # a point outside its range is rescued when its member interval overlaps it
    mem = [[0.38, 0.40, 0.45, 0.52], [0.55] * 3, [0.8] * 3, [0.85] * 3]
    assert all(location_check([0.40, 0.55, 0.8, 0.85], mem, r))
    assert location_check([0.5], None, r) == []
    pts = np.array([[0.0, -1.0], [np.cos(np.radians(40)), np.sin(np.radians(40))]])
    np.testing.assert_allclose(face_axis_deviation_deg(pts), [0.0, 10.0], atol=1e-9)


def test_match_clusters_unmatched_points():
    from ifs.focusing import Equilibrium, match_clusters

    def eq(x, y):
        return Equilibrium(x=np.array([x, y]), eig=np.array([-1.0, -1.0]), stable=True)

    mean_eq = [eq(0.0, 0.0)]
    members = [[eq(0.01, 0.0), eq(1.0, 1.0)], [eq(-0.01, 0.0), eq(1.02, 1.0)], [eq(3.0, 3.0)]]
    cl = match_clusters(mean_eq, members, 0.1, 0.9)
    assert [c["from_mean_field"] for c in cl] == [True, False, False]
    assert cl[0]["p_exist"] == 2 / 3
    sizes = sorted(len(c["member_points"]) for c in cl[1:])
    assert sizes == [1, 2]


def test_literature_marks_geometry():
    from ifs.experiments.e3_focusing import literature_marks

    sq = literature_marks("square", {"groups": [{"range": [0.5, 0.6], "count": 4}]}, 2.0)
    assert len(sq["segments"]) == 4
    np.testing.assert_allclose(sq["segments"][0], [[0.5, 0.0], [0.6, 0.0]])
    tri = literature_marks("triangle", {"groups": [{"range": [0.3, 0.7], "count": 3}]}, 3.0)
    np.testing.assert_allclose(tri["segments"][0], [[0.0, -0.3], [0.0, -0.7]], atol=1e-12)
    semi = literature_marks("semicircle", {"height_fraction": [0.2]}, 1.0)
    np.testing.assert_allclose(semi["points"], [[0.0, -0.3]])


def test_mirror_violations():
    from ifs.experiments.e4_design import mirror_violations

    sym = np.array([[1.0, 2.0], [-1.0, 2.0], [1.0, -2.0], [-1.0, -2.0]])
    assert mirror_violations(sym, 0.1) == 0
    assert mirror_violations(np.vstack([sym, [[3.0, 0.5]]]), 0.1) == 1
