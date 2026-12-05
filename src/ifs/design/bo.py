"""Bayesian optimisation with a Gaussian process and expected improvement.

GP: constant x Matern(5/2, one length scale per input) + white noise, fitted
by maximum marginal likelihood (scikit-learn) on inputs in the unit box and
standardised outputs. Adapted from the author's earlier ``pcm-heatsink-surrogate``
project (GP wrapper and expected improvement). The acquisition is maximised by
random search plus L-BFGS-B polishing of the best candidates.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm, qmc
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel


def expected_improvement(mean: np.ndarray, sd: np.ndarray, best: float) -> np.ndarray:
    """Expected improvement above ``best`` for a maximisation problem."""
    sd = np.maximum(np.asarray(sd, dtype=float), 1e-12)
    z = (mean - best) / sd
    return (mean - best) * norm.cdf(z) + sd * norm.pdf(z)


def fit_gp(
    U: np.ndarray, y: np.ndarray, seed: int
) -> tuple[GaussianProcessRegressor, float, float]:
    """GP on unit-box inputs (n, d) and outputs (n,); returns (gp, y_mean, y_std)."""
    d = U.shape[1]
    ym, ys = float(y.mean()), float(y.std()) or 1.0
    kern = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(
        length_scale=np.full(d, 0.3), length_scale_bounds=(1e-2, 1e1), nu=2.5
    ) + WhiteKernel(1e-4, (1e-8, 1e-1))
    gp = GaussianProcessRegressor(
        kern, normalize_y=False, n_restarts_optimizer=3, random_state=seed
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        gp.fit(U, (y - ym) / ys)
    return gp, ym, ys


@dataclass
class BOResult:
    X: np.ndarray  # (n, d) evaluated designs, unit box
    y: np.ndarray  # (n,) objective values
    info: list[dict] = field(default_factory=list)

    @property
    def best_index(self) -> int:
        return int(np.argmax(self.y))


def maximise(
    f: Callable[[np.ndarray], tuple[float, dict]],
    d: int,
    n_init: int,
    n_iter: int,
    seed: int,
    n_candidates: int = 2000,
) -> BOResult:
    """Maximise f(u) over the unit box [0, 1]^d.

    ``f`` returns (value, info). The first ``n_init`` points are a scrambled
    Sobol sample; then each step maximises expected improvement.
    """
    rng = np.random.default_rng(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # Sobol balance needs 2^m points
        U = qmc.Sobol(d, scramble=True, seed=seed).random(n_init)
    ys, infos = [], []
    for u in U:
        v, inf = f(u)
        ys.append(v)
        infos.append(inf)
    X = U.copy()
    for it in range(n_iter):
        y = np.array(ys)
        gp, ym, ysd = fit_gp(X, y, seed + it)
        best = (y.max() - ym) / ysd

        def neg_ei(u: np.ndarray, gp=gp, best=best) -> float:
            m, s = gp.predict(u[None], return_std=True)
            return -float(expected_improvement(m, s, best)[0])

        C = rng.random((n_candidates, d))
        m, s = gp.predict(C, return_std=True)
        ei = expected_improvement(m, s, best)
        starts = C[np.argsort(-ei)[:3]]
        cand = []
        for x0 in starts:
            r = minimize(neg_ei, x0, method="L-BFGS-B", bounds=[(0, 1)] * d)
            cand.append((r.fun, np.clip(r.x, 0, 1)))
        u_next = min(cand, key=lambda t: t[0])[1]
        if np.min(np.linalg.norm(X - u_next, axis=1)) < 1e-6:
            u_next = rng.random(d)  # avoid duplicates
        v, inf = f(u_next)
        X = np.vstack([X, u_next])
        ys.append(v)
        infos.append(inf)
    return BOResult(X, np.array(ys), infos)
