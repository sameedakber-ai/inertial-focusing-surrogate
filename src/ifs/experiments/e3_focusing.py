"""E3: focusing positions with uncertainty for standard cross-sections.

For each case the duct flow is solved, the E1 in-distribution ensemble gives
the lift field over the candidate centres, and the stable equilibria of the
mean field and of each member are found (``ifs.focusing``). The circle is
analysed through its radial lift (a ring of equilibria).

Two references:
- published focusing positions (configs/default.yaml, e3.literature; each
  with its source and conditions);
- for the cross-sections that are in the Su et al. data (square, AR = 2,
  isosceles triangle, semicircle), the zeros of the DNS lift itself at the
  same Re and kappa, found with the same root finder on a linear interpolant
  of the DNS points mirrored over the symmetry lines.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from scipy.interpolate import LinearNDInterpolator

from ifs import focusing as foc
from ifs.config import REPO, Cfg
from ifs.data import loader
from ifs.experiments import common
from ifs.flow import duct_solver
from ifs.flow import geometry as geo
from ifs.models.ensemble import Ensemble, load_members

log = logging.getLogger(__name__)


def ensemble(cfg: Cfg) -> Ensemble:
    paths = sorted((REPO / "results" / "models" / "e1_RTS").glob("member*.pt"))
    if not paths:
        raise FileNotFoundError("E1 ensemble not found; run `make e1` first")
    return Ensemble(load_members(paths))


def section(name: str, L: float) -> geo.Polygon:
    """Cross-sections of E3; L is the characteristic length (H of the Su data)."""
    if name == "square":
        return geo.rectangle(L, L)
    if name == "rect_AR2":
        return geo.rectangle(2 * L, L)
    if name == "triangle":  # equilateral, height L, centroid at the origin
        return geo.equilateral_triangle(2 * L / np.sqrt(3))
    if name == "triangle_su":  # isosceles of the Su data, base = height = L
        return loader.cross_section("T", L)
    if name == "circle":
        return geo.circle(L)
    if name == "semicircle":  # Su data: radius L, flat wall at y = -L/2
        return loader.cross_section("S", L)
    raise ValueError(name)


SU_GEOM = {
    "square": ("R", 1),
    "rect_AR2": ("R", 2),
    "triangle_su": ("T", 1),
    "semicircle": ("S", 1),
}


def dns_field(cfg: Cfg, name: str, Re: float, kappa: float):
    """Interpolated DNS lift force direction field (C_L components) from the Su data.

    Returns a function of (m, 2) points giving (m, 2) C_L (nan outside the data hull).
    """
    g, ar = SU_GEOM[name]
    df = common.dataset(cfg)
    d = df[(df.geom == g) & (df.AR == ar) & np.isclose(df.Re_c, Re) & np.isclose(df.kappa, kappa)]
    P = d[["x", "y"]].to_numpy()
    C = d[["clx", "cly"]].to_numpy()
    Ps, Cs = [P], [C]
    Ps.append(P * [-1, 1])
    Cs.append(C * [-1, 1])
    if g == "R":
        Ps += [P * [1, -1], P * [-1, -1]]
        Cs += [C * [1, -1], C * [-1, -1]]
    P, C = np.vstack(Ps), np.vstack(Cs)
    _, idx = np.unique(np.round(P, 12), axis=0, return_index=True)
    interp = LinearNDInterpolator(P[idx], C[idx])
    return interp


def dns_equilibria(cfg: Cfg, name: str, Re: float, kappa: float) -> list[dict]:
    poly = section(name, cfg.physics.H)
    f = dns_field(cfg, name, Re, kappa)
    xmin, xmax, ymin, ymax = poly.bbox
    h = max(xmax - xmin, ymax - ymin) / cfg.e3.dns_grid_n
    xs = np.arange(xmin + h / 2, xmax, h)
    ys = np.arange(ymin + h / 2, ymax, h)
    X, Y = np.meshgrid(xs, ys)
    grid = np.column_stack([X.ravel(), Y.ravel()])
    v = f(grid)
    grid = grid[np.isfinite(v).all(1)]

    def force(p):
        out = f(p)
        return np.nan_to_num(out, nan=0.0)

    def valid(x):
        return bool(np.isfinite(f(x[None])).all())

    eq = foc.find_zeros(force, grid, h, valid)
    # The mirrored DNS field is not exactly zero on the symmetry lines, which can
    # split one equilibrium into a pair straddling the line; merge such pairs.
    merged: list[dict] = []
    rad = cfg.e3.dns_merge * cfg.physics.H
    for q in sorted(eq, key=lambda q: not q.stable):
        for m in merged:
            if m["stable"] == q.stable and np.linalg.norm(np.array(m["x"]) - q.x) < rad:
                m["members"].append(q.x)
                m["x"] = np.mean(m["members"], 0).tolist()
                break
        else:
            merged.append({"x": q.x.tolist(), "stable": q.stable, "members": [q.x]})
    return [{"x": m["x"], "stable": m["stable"]} for m in merged]


def _normalised(name: str, pts: np.ndarray, L: float) -> np.ndarray:
    """Normalised position of each focusing point for comparison with literature.

    square, rect_AR2: distance from the centre along the nearest wall normal / (half-side);
    triangle: distance from the centroid / inradius; circle: r / R;
    semicircle, triangle_su: (x, y) / L.
    """
    if len(pts) == 0:
        return np.zeros((0,))
    if name in ("square", "rect_AR2"):
        half = np.array([L if name == "rect_AR2" else L / 2, L / 2])
        q = np.abs(pts) / half
        return q.max(1)
    if name == "triangle":
        inr = L / 3  # inradius of an equilateral triangle of height L
        return np.linalg.norm(pts, axis=1) / inr
    if name == "circle":
        return np.linalg.norm(pts, axis=1) / (L / 2)
    return pts.ravel() / L


def analyse_case(cfg: Cfg, ens: Ensemble, name: str, Re: float, kappa: float) -> dict[str, Any]:
    e = cfg.e3
    ph = cfg.physics
    L = ph.H
    poly = section(name, L)
    U_m = Re * ph.mu / (ph.rho * L)
    flow = duct_solver.solve(poly, int(e.flow_cells)).set_max_velocity(U_m)
    case = foc.FlowCase(flow, kappa * L, ph.rho, ph.mu)
    out: dict[str, Any] = {"name": name, "Re": Re, "kappa": kappa, "U_m": U_m, "a": kappa * L}
    if name == "circle":
        ring = foc.ring_equilibrium(
            case, ens, L / 2, int(e.ring_angles), int(e.ring_points), e.band
        )
        zm = ring["zeros_mean"]
        frac = np.mean([len(z) >= 1 for z in zm])
        r_mean = [z[-1] for z in zm if z]
        r_mem = [[z[-1] for z in zz if z] for zz in ring["zeros_members"]]
        out.update(
            {
                "ring_fraction_of_rays": float(frac),
                "n_stable": 1 if frac >= e.ring_min_fraction else 0,
                "r_eq_mean_field": float(np.mean(r_mean)) if r_mean else None,
                "r_eq_members": [float(np.mean(r)) if r else None for r in r_mem],
                "normalised": [float(np.mean(r_mean))] if r_mean else [],
                "radial_profile": {
                    "r_over_R": ring["r_over_R"],
                    "Fr_mean": ring["Fr_mean"].mean(0),
                    "Fr_members": ring["Fr_members"].mean(1),
                },
            }
        )
        rm = [x for x in out["r_eq_members"] if x is not None]
        out["credible90"] = (
            [float(np.quantile(rm, 0.05)), float(np.quantile(rm, 0.95))] if rm else None
        )
        out["p_exist"] = len(rm) / len(ens)
        return out
    r = foc.focusing(case, ens, len(ens), int(e.grid_n), float(e.band), float(e.match_radius) * L)
    stable = np.array([q.x for q in r.mean_eq if q.stable]).reshape(-1, 2)
    out["n_stable"] = len(stable)
    out["stable_mean_field"] = stable
    out["normalised"] = _normalised(name, stable, L).tolist()
    out["member_n_stable"] = [sum(q.stable for q in m) for m in r.member_eq]
    out["clusters"] = [
        {
            k: v
            for k, v in c.items()
            if k
            in (
                "centre_mean_field",
                "from_mean_field",
                "p_exist",
                "member_points",
                "member_mean",
                "cov",
                "chi2",
            )
        }
        for c in r.clusters
    ]
    # 90% interval of the normalised coordinate across matched members, per mean point
    out["normalised_members"] = [
        _normalised(name, np.asarray(c["member_points"]), L).tolist()
        for c in r.clusters
        if c["from_mean_field"]
    ]
    out["field"] = {"grid": r.grid, "force_mean": r.force_mean}
    out["poly"] = poly.vertices
    if name in SU_GEOM:
        try:
            out["dns"] = dns_equilibria(cfg, name, Re, kappa)
        except Exception as exc:  # no DNS data at this condition
            out["dns_error"] = str(exc)
    return out


def run(cfg: Cfg) -> dict[str, Any]:
    common.single_thread()
    out = common.out_dir("e3")
    e = cfg.e3
    ens = ensemble(cfg)
    summ: dict[str, Any] = {"cases": {}, "sweeps": {}}
    for name in e.cases:
        log.info("E3 %s", name)
        summ["cases"][name] = analyse_case(cfg, ens, name, e.Re, e.kappa)
    # trends for the square against the DNS zeros at the same conditions
    for label, values, fixed in (("kappa", e.sweep_kappa, e.Re), ("Re", e.sweep_Re, e.kappa)):
        rows = []
        for v in values:
            Re, kappa = (fixed, v) if label == "kappa" else (v, fixed)
            c = analyse_case(cfg, ens, "square", Re, kappa)
            dns = [p for p in c.get("dns", []) if p["stable"]]
            dn = _normalised(
                "square", np.array([p["x"] for p in dns]).reshape(-1, 2), cfg.physics.H
            )
            rows.append(
                {
                    "Re": Re,
                    "kappa": kappa,
                    "n_stable": c["n_stable"],
                    "normalised": c["normalised"],
                    "normalised_members": c["normalised_members"],
                    "dns_n_stable": len(dns),
                    "dns_normalised": dn.tolist(),
                }
            )
        summ["sweeps"][label] = rows
    summ["gate"] = gate(cfg, summ["cases"])
    common.write_json(out / "summary.json", summ)
    return summ


def gate(cfg: Cfg, cases: dict[str, Any]) -> dict[str, Any]:
    """Pre-registered: correct number of stable positions for the gate cases, and
    location within the literature range or literature value inside the 90 %
    region of the members."""
    lit = cfg.e3.literature
    res = {}
    for name in cfg.e3.gate_cases:
        c = cases[name]
        L = lit[name]
        n_ok = c["n_stable"] == L["n_stable"]
        lo, hi = L["range"]
        vals = c["normalised"]
        in_range = bool(vals) and all(lo <= v <= hi for v in vals)
        in_cr = False
        if name == "circle":
            cr = c.get("credible90")
            in_cr = bool(cr) and (cr[0] <= hi and cr[1] >= lo)
        else:
            mem = [m for m in c["normalised_members"] if len(m) >= 3]
            if mem and len(mem) == len(vals):
                in_cr = all(np.quantile(m, 0.05) <= hi and np.quantile(m, 0.95) >= lo for m in mem)
        res[name] = {
            "n_stable": c["n_stable"],
            "expected": L["n_stable"],
            "normalised": vals,
            "literature_range": [lo, hi],
            "count_ok": bool(n_ok),
            "location_ok": bool(in_range or in_cr),
            "passed": bool(n_ok and (in_range or in_cr)),
        }
    res["passed"] = all(v["passed"] for v in res.values() if isinstance(v, dict))
    return res
