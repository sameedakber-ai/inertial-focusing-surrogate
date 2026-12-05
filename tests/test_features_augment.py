"""Features against a hand-derived velocity field; augmentation consistency;
equivariance of the equivariant model to machine precision."""

import numpy as np
import pandas as pd
import torch

from ifs.data import augment, features
from ifs.flow import duct_solver as ds
from ifs.flow import geometry as g
from ifs.models.equivariant import EquivariantLift


def test_features_match_hand_derived_poiseuille():
    """Circle of radius R with u_max = U: w = U (1 - r^2/R^2), so at (x, 0):
    w_x = -2 U x / R^2, w_xx = w_yy = -2 U / R^2, w_y = w_xy = 0."""
    R, U, a, rho, mu = 50e-6, 2.0, 10e-6, 1000.0, 1e-3
    flow = ds.solve(g.circle(2 * R, n=1024), 120).set_max_velocity(U)
    x = 20e-6
    X = features.base_features(flow, np.array([[x, 0.0]]), a, rho, mu)[0]
    w = U * (1 - x**2 / R**2)
    expect = [rho * w * a / mu, -2 * U * x / R**2 * a / w, 0.0, -2 * U / R**2 * a**2 / w]
    expect += [-2 * U / R**2 * a**2 / w, 0.0]
    assert np.allclose(X, expect, rtol=2e-3, atol=1e-4)


def _df(n=50, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame(rng.normal(size=(n, 6)), columns=list(features.BASE))
    d["clx"], d["cly"] = rng.normal(size=n), rng.normal(size=n)
    d["point_id"] = np.arange(n)
    return d


def test_augment_rotation_consistency():
    """Rotating the inputs rotates the outputs: a rotation of the physical field
    by t equals the augmentation transform with angle t."""
    d = _df()
    a = augment.augment(d, 18, True)
    assert len(a) == 36 * len(d)
    # invariants are preserved by every copy
    gn = np.hypot(a["wx_n"], a["wy_n"])
    tr = a["wxx_n"] + a["wyy_n"]
    det = a["wxx_n"] * a["wyy_n"] - a["wxy_n"] ** 2
    cm = np.hypot(a["clx"], a["cly"])
    for col in (gn, tr, det, cm):
        v = col.to_numpy().reshape(36, -1)
        assert np.allclose(v, v[0])
    # the angle between gradient and lift is preserved up to reflection sign
    ang = np.arctan2(a["cly"], a["clx"]) - np.arctan2(a["wy_n"], a["wx_n"])
    v = np.mod(ang.to_numpy(), 2 * np.pi).reshape(36, -1)
    assert np.allclose(np.cos(v[:18]), np.cos(v[0]))


def test_physical_rotation_matches_transform():
    """Features of a rotated rectangle equal the transformed features."""
    H, a, rho, mu = 1.0, 0.1, 1.0, 1.0
    poly = g.rectangle(2.0, 1.0)
    t = np.deg2rad(30.0)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    poly_r = g.Polygon(poly.vertices @ R.T)
    p = np.array([[0.3, 0.2], [-0.5, 0.1]])
    f0 = ds.solve(poly, 160)
    f1 = ds.solve(poly_r, 200)
    X0 = features.base_features(f0, p, a * H, rho, mu)
    X1 = features.base_features(f1, p @ R.T, a * H, rho, mu)
    g2, K2, _ = augment.transform(X0[:, 1:3], X0[:, 3:6], np.zeros((2, 2)), t, False)
    assert np.allclose(X1[:, 1:3], g2, atol=2e-3)
    assert np.allclose(X1[:, 3:6], K2, atol=2e-3)


def test_equivariant_model_exact():
    torch.manual_seed(0)
    lo, rng = torch.zeros(5, dtype=torch.float64), torch.ones(5, dtype=torch.float64)
    m = EquivariantLift([16, 16], 0, lo, rng).double()
    d = _df(40)
    X = d[list(features.BASE)].to_numpy()
    with torch.no_grad():
        c0 = m(torch.as_tensor(X)).numpy()
    for t in np.deg2rad([20.0, 77.0, 200.0]):
        for refl in (False, True):
            gg, KK, cc = augment.transform(X[:, 1:3], X[:, 3:6], c0, t, refl)
            Xt = np.column_stack([X[:, 0], gg, KK])
            with torch.no_grad():
                c1 = m(torch.as_tensor(Xt)).numpy()
            assert np.abs(c1 - cc).max() < 1e-12
