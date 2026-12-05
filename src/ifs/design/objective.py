"""Design objective: separation of the stable focusing positions of two particle sizes.

For a cross-section, both particle sizes are analysed with
``ifs.focusing.focusing`` at the fixed flow condition. The separation is the
smallest distance between any stable position of the small particles and any
stable position of the large particles, divided by H0 (0 if either size has no
stable position).

- naive value: separation from the ensemble-mean lift field.
- members: separation computed from each member's own stable positions.
- uncertainty-aware value: naive value minus ``penalty`` times the standard
  deviation of the member separations; designs outside the domain of
  applicability (any mean-field focusing point outside, or more than
  ``max_frac_outside`` of the candidate centres outside) get the infeasible
  value instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ifs import focusing as foc
from ifs.config import Cfg
from ifs.design.applicability import Applicability
from ifs.flow import duct_solver
from ifs.flow.geometry import Polygon


@dataclass
class Evaluation:
    sep_mean: float
    sep_members: np.ndarray
    frac_outside: float
    points_outside: int
    flagged: bool
    results: dict[str, foc.FocusResult] = field(repr=False, default_factory=dict)
    cases: dict[str, foc.FlowCase] = field(repr=False, default_factory=dict)

    def value(self, aware: bool, cfg: Cfg) -> float:
        if not aware:
            return self.sep_mean
        if self.flagged:
            return float(cfg.e4.infeasible_value)
        return float(self.sep_mean - cfg.e4.penalty * np.std(self.sep_members))

    def info(self) -> dict[str, Any]:
        return {
            "sep_mean": self.sep_mean,
            "sep_members_mean": float(np.mean(self.sep_members)),
            "sep_members_sd": float(np.std(self.sep_members)),
            "frac_outside": self.frac_outside,
            "points_outside": self.points_outside,
            "flagged": self.flagged,
            "n_stable": {k: sum(e.stable for e in r.mean_eq) for k, r in self.results.items()},
        }


def _stable(eqs: list[foc.Equilibrium]) -> np.ndarray:
    return np.array([e.x for e in eqs if e.stable]).reshape(-1, 2)


def separation(p1: np.ndarray, p2: np.ndarray, H0: float) -> float:
    if len(p1) == 0 or len(p2) == 0:
        return 0.0
    d = np.linalg.norm(p1[:, None, :] - p2[None, :, :], axis=-1)
    return float(d.min() / H0)


def evaluate(poly: Polygon, model, doa: Applicability, cfg: Cfg) -> Evaluation:
    e = cfg.e4
    ph = cfg.physics
    flow = duct_solver.solve(poly, int(e.flow_cells)).set_max_velocity(e.U_m)
    results, cases = {}, {}
    n_out, n_tot, pts_out = 0, 0, 0
    for label, kappa in (("small", e.kappa_small), ("large", e.kappa_large)):
        case = foc.FlowCase(flow, kappa * e.H0, ph.rho, ph.mu)
        r = foc.focusing(
            case, model, len(model), int(e.grid_n), float(e.band), float(e.match_radius) * e.H0
        )
        results[label], cases[label] = r, case
        Xg = case.features(r.grid)
        ins = doa.inside(Xg)
        n_out += int((~ins).sum())
        n_tot += len(ins)
        sp = _stable(r.mean_eq)
        if len(sp):
            pts_out += int((~doa.inside(case.features(sp))).sum())
    s_mean = separation(_stable(results["small"].mean_eq), _stable(results["large"].mean_eq), e.H0)
    s_mem = np.array(
        [
            separation(_stable(a), _stable(b), e.H0)
            for a, b in zip(results["small"].member_eq, results["large"].member_eq, strict=True)
        ]
    )
    frac = n_out / max(n_tot, 1)
    flagged = pts_out > 0 or frac > e.max_frac_outside
    return Evaluation(s_mean, s_mem, frac, pts_out, flagged, results, cases)
