"""Lift fields over a cross-section, equilibrium (focusing) positions, their
stability, and ensemble uncertainty.

Pipeline for one cross-section, particle diameter a and velocity scale:
1. Solve the duct flow (``ifs.flow.duct_solver``) and scale it.
2. Candidate particle centres: a grid inside the section, excluding a band of
   width ``band * a`` next to the walls (default a / 2: the particle may not
   overlap the wall).
3. The lift model gives C_L at each centre; the lift force is
   F = C_L rho w^2 a^2 (w: local undisturbed velocity).
4. Equilibria are zeros of F. Candidates are grid cells where both components
   change sign; each is refined with a damped Newton iteration on the model
   evaluated directly (features from the flow solution at the current point).
5. Stability: eigenvalues of the 2x2 Jacobian dF/dx at the zero (central
   differences). Stable if both real parts are negative.

Uncertainty: each ensemble member gives its own set of stable points. They are
matched to the stable points of the ensemble-mean field (nearest within
``match_radius``); for each mean point we report the probability of existence
(fraction of members with a matched stable point) and a 90 % region (the
Gaussian ellipse of the matched member positions, chi-square quantile with 2
degrees of freedom). Member points not matched to a mean point are clustered
and reported as extra low-probability points.

Rotationally symmetric sections (circle) have a ring of equilibria, not
isolated points; :func:`ring_equilibrium` analyses the radial lift instead.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import chi2

from ifs.data import features as F
from ifs.flow.duct_solver import DuctFlow

# A lift model maps raw features (m, d) to C_L (M, m, 2) for M ensemble members.
LiftModel = Callable[[np.ndarray], np.ndarray]


@dataclass
class FlowCase:
    """A scaled duct flow and particle/fluid properties."""

    flow: DuctFlow
    a: float
    rho: float
    mu: float
    feature_set: tuple[str, ...] = F.BASE

    def features(self, pts: np.ndarray) -> np.ndarray:
        pts = np.atleast_2d(pts)
        X = F.base_features(self.flow, pts, self.a, self.rho, self.mu)
        if len(self.feature_set) > 6:
            Xh = F.hydraulic_features(self.flow, pts, self.a, self.rho, self.mu)
            X = np.column_stack([X, Xh[:, : len(self.feature_set) - 6]])
        return X

    def force(self, model: LiftModel, pts: np.ndarray) -> np.ndarray:
        """Lift force (M, m, 2) in newtons at (m, 2) centres."""
        pts = np.atleast_2d(pts)
        C = model(self.features(pts))
        w = self.flow.eval(pts)["w"]
        return C * (self.rho * w**2 * self.a**2)[None, :, None]


@dataclass
class Equilibrium:
    x: np.ndarray  # (2,) position, m
    eig: np.ndarray  # (2,) eigenvalues of dF/dx (complex allowed)
    stable: bool


@dataclass
class FocusResult:
    grid: np.ndarray  # (n, 2) candidate centres
    force_mean: np.ndarray  # (n, 2) ensemble-mean force
    force_members: np.ndarray  # (M, n, 2)
    mean_eq: list[Equilibrium]
    member_eq: list[list[Equilibrium]]
    clusters: list[dict] = field(default_factory=list)


def candidate_grid(case: FlowCase, n: int, band: float) -> tuple[np.ndarray, float]:
    """Centres on a square grid with spacing max(bbox)/n, at least band*a from walls."""
    xmin, xmax, ymin, ymax = case.flow.poly.bbox
    h = max(xmax - xmin, ymax - ymin) / n
    xs = np.arange(xmin + h / 2, xmax, h)
    ys = np.arange(ymin + h / 2, ymax, h)
    X, Y = np.meshgrid(xs, ys)
    p = np.column_stack([X.ravel(), Y.ravel()])
    p = p[case.flow.poly.contains(p)]
    p = p[case.flow.poly.wall_distance(p) >= band * case.a]
    return p, h


def _member(model: LiftModel, k: int | None) -> LiftModel:
    """Model restricted to member k (None: ensemble mean as a 1-member model)."""

    members = getattr(model, "members", None)
    if k is not None and members is not None:
        sub = type(model)([members[k]])
        return sub

    def f(X: np.ndarray) -> np.ndarray:
        C = model(X)
        return C.mean(0, keepdims=True) if k is None else C[k : k + 1]

    return f


def _jac(force: Callable[[np.ndarray], np.ndarray], x: np.ndarray, step: float) -> np.ndarray:
    ex, ey = np.array([step, 0.0]), np.array([0.0, step])
    pts = np.array([x + ex, x - ex, x + ey, x - ey])
    Fv = force(pts)
    return np.column_stack([(Fv[0] - Fv[1]) / (2 * step), (Fv[2] - Fv[3]) / (2 * step)])


def find_zeros(
    force: Callable[[np.ndarray], np.ndarray],
    grid: np.ndarray,
    h: float,
    valid: Callable[[np.ndarray], bool],
    newton_iter: int = 30,
) -> list[Equilibrium]:
    """Zeros of a 2D vector field sampled on a square grid, and their stability.

    Args:
        force: maps (m, 2) points to (m, 2) vectors.
        grid: (n, 2) points of a square grid with spacing h (a subset of it).
        valid: True if a point may hold an equilibrium.
    """
    Fg = force(grid)
    key = {tuple(np.round(p / h).astype(int)): i for i, p in enumerate(grid)}
    seeds = []
    for i, p in enumerate(grid):
        ij = np.round(p / h).astype(int)
        quad = [i]
        for d in ((1, 0), (0, 1), (1, 1)):
            j = key.get((ij[0] + d[0], ij[1] + d[1]))
            if j is not None:
                quad.append(j)
        if len(quad) < 4:
            continue
        v = Fg[quad]
        if (v[:, 0].min() <= 0 <= v[:, 0].max()) and (v[:, 1].min() <= 0 <= v[:, 1].max()):
            seeds.append(grid[quad].mean(0))
    out: list[Equilibrium] = []
    step = h * 0.25
    for x0 in seeds:
        x = x0.copy()
        ok = False
        for _ in range(newton_iter):
            Fx = force(x[None])[0]
            J = _jac(force, x, step)
            try:
                dx = -np.linalg.solve(J, Fx)
            except np.linalg.LinAlgError:
                break
            n = np.linalg.norm(dx)
            if n > h:
                dx *= h / n
            x = x + dx
            if not valid(x):
                break
            if n < 1e-4 * h:
                ok = True
                break
        if not ok or np.linalg.norm(x - x0) > 2 * h:
            continue
        if any(np.linalg.norm(x - e.x) < 0.5 * h for e in out):
            continue
        eig = np.linalg.eigvals(_jac(force, x, step))
        out.append(Equilibrium(x=x, eig=eig, stable=bool(np.all(eig.real < 0))))
    return out


def find_equilibria(
    case: FlowCase, f: LiftModel, grid: np.ndarray, h: float, band: float
) -> list[Equilibrium]:
    """Zeros of a single-member lift-force field over the candidate centres."""
    poly = case.flow.poly

    def valid(x: np.ndarray) -> bool:
        return bool(poly.contains(x[None])[0] and poly.wall_distance(x[None])[0] >= band * case.a)

    return find_zeros(lambda p: case.force(f, p)[0], grid, h, valid)


def focusing(
    case: FlowCase,
    model: LiftModel,
    n_members: int,
    grid_n: int,
    band: float,
    match_radius: float,
    level: float = 0.9,
) -> FocusResult:
    """Equilibria of the mean field and of every member, with matching statistics."""
    grid, h = candidate_grid(case, grid_n, band)
    Fall = case.force(model, grid)
    mean_eq = find_equilibria(case, _member(model, None), grid, h, band)
    member_eq = [find_equilibria(case, _member(model, k), grid, h, band) for k in range(n_members)]
    res = FocusResult(grid, Fall.mean(0), Fall, mean_eq, member_eq)
    res.clusters = match_clusters(mean_eq, member_eq, match_radius, level)
    return res


def match_clusters(
    mean_eq: list[Equilibrium],
    member_eq: list[list[Equilibrium]],
    radius: float,
    level: float,
) -> list[dict]:
    """Statistics of member stable points around each stable mean point, plus
    clusters of unmatched member points."""
    M = len(member_eq)
    centres = [e.x for e in mean_eq if e.stable]
    groups: list[list[np.ndarray]] = [[] for _ in centres]
    unmatched: list[np.ndarray] = []
    for eqs in member_eq:
        used = set()
        for e in eqs:
            if not e.stable:
                continue
            d = [np.linalg.norm(e.x - c) for c in centres]
            j = int(np.argmin(d)) if d else -1
            if j >= 0 and d[j] < radius and j not in used:
                groups[j].append(e.x)
                used.add(j)
            else:
                unmatched.append(e.x)
    out = []
    for c, g in zip(centres, groups, strict=True):
        out.append(_cluster_stats(c, g, M, level, from_mean=True))
    # simple single-linkage clustering of the unmatched points
    rem = list(range(len(unmatched)))
    while rem:
        grp = [rem.pop()]
        changed = True
        while changed:
            changed = False
            for i in list(rem):
                if min(np.linalg.norm(unmatched[i] - unmatched[j]) for j in grp) < radius:
                    grp.append(i)
                    rem.remove(i)
                    changed = True
        pts = [unmatched[i] for i in grp]
        out.append(_cluster_stats(np.mean(pts, 0), pts, M, level, from_mean=False))
    return out


def _cluster_stats(c, pts, M, level, from_mean):
    pts = np.array(pts).reshape(-1, 2)
    d = {
        "centre_mean_field": np.asarray(c),
        "from_mean_field": from_mean,
        "p_exist": len(pts) / M,
        "n_members": len(pts),
        "member_points": pts,
    }
    if len(pts) >= 3:
        cov = np.cov(pts.T) + 1e-30 * np.eye(2)
        d["member_mean"] = pts.mean(0)
        d["cov"] = cov
        d["chi2"] = float(chi2.ppf(level, 2))
    return d


def inside_ellipse(p: np.ndarray, mean: np.ndarray, cov: np.ndarray, c2: float) -> bool:
    d = p - mean
    return bool(d @ np.linalg.solve(cov, d) <= c2)


def ring_equilibrium(
    case: FlowCase, model: LiftModel, radius: float, n_angles: int, n_r: int, band: float
) -> dict:
    """Radial lift along rays in a circular section centred at the origin.

    Returns, per member and for the mean, the stable radial zeros r_eq / R
    (radial force changes sign from + to - with increasing r) along each ray.
    """
    r_max = radius - band * case.a
    rs = np.linspace(0.02 * radius, r_max, n_r)
    th = np.linspace(0, 2 * np.pi, n_angles, endpoint=False)
    R, T = np.meshgrid(rs, th)
    pts = np.column_stack([(R * np.cos(T)).ravel(), (R * np.sin(T)).ravel()])
    Fm = case.force(model, pts)  # (M, n, 2)
    er = np.column_stack([np.cos(T).ravel(), np.sin(T).ravel()])
    Fr = (Fm * er[None]).sum(-1).reshape(Fm.shape[0], n_angles, n_r)
    Fr_mean = Fr.mean(0)

    def zeros(fr: np.ndarray) -> list[list[float]]:
        out = []
        for row in fr:
            z = []
            for i in range(n_r - 1):
                if row[i] > 0 >= row[i + 1]:
                    t = row[i] / (row[i] - row[i + 1])
                    z.append(float((rs[i] + t * (rs[i + 1] - rs[i])) / radius))
            out.append(z)
        return out

    return {
        "r_over_R": rs / radius,
        "angles": th,
        "Fr_members": Fr,
        "Fr_mean": Fr_mean,
        "zeros_mean": zeros(Fr_mean),
        "zeros_members": [zeros(f) for f in Fr],
    }
