"""E4: uncertainty-aware inverse design of a cross-section that separates two
particle sizes.

For each design space (rectangle aspect ratio, trapezoid side angles, 6-point
spline) Bayesian optimisation maximises the separation objective of
``ifs.design.objective`` twice:
- naive: the ensemble-mean separation only;
- uncertainty-aware: separation minus a penalty on ensemble disagreement, and
  designs outside the domain of applicability are rejected.
Every evaluated design is also checked against the domain of applicability so
the rate at which the naive optimiser proposes (and selects) extrapolating
designs can be counted. Infeasible designs (fabrication constraints) get the
infeasible value in both variants.

All outputs are surrogate predictions, not DNS-verified designs.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from ifs.config import Cfg
from ifs.design import bo, params
from ifs.design.applicability import Applicability
from ifs.design.objective import evaluate
from ifs.experiments import common
from ifs.experiments.e3_focusing import ensemble
from ifs.experiments.jobs import make_sets

log = logging.getLogger(__name__)


def applicability(cfg: Cfg) -> Applicability:
    """Fit on the E1 training points (un-augmented invariants; rotations share them)."""
    spec = {
        "protocol": "group",
        "train_geoms": ["R", "T", "S"],
        "test_geoms": ["R"],
        "split_seed": cfg.e1.split_seed,
        "seed": 0,
        "features": "base",
        "aug": "none",
    }
    s = make_sets(spec, cfg)
    return Applicability.fit(s["X"], s["Xv"], int(cfg.e4.doa_k), float(cfg.e4.doa_quantile))


def run(cfg: Cfg) -> dict[str, Any]:
    common.single_thread()
    out = common.out_dir("e4")
    e = cfg.e4
    ens = ensemble(cfg)
    doa = applicability(cfg)
    summ: dict[str, Any] = {"doa_threshold": doa.threshold, "spaces": {}}
    for space in e.spaces:
        d = params.dims(space, cfg)
        cache: dict[tuple, Any] = {}

        def ev(u: np.ndarray, cache=cache, space=space):
            k = tuple(np.round(u, 10))
            if k not in cache:
                des = params.make(space, u, cfg)
                if not des.feasible:
                    cache[k] = (des, None)
                else:
                    cache[k] = (des, evaluate(des.poly, ens, doa, cfg))
            return cache[k]

        res_space: dict[str, Any] = {}
        for variant in ("naive", "aware"):
            aware = variant == "aware"

            def f(u: np.ndarray, aware: bool = aware, ev=ev):
                des, ev_ = ev(u)
                if ev_ is None:
                    return float(e.infeasible_value), {
                        "feasible": False,
                        "reason": des.reason,
                        "params": des.params,
                    }
                return ev_.value(aware, cfg), {"feasible": True, "params": des.params, **ev_.info()}

            n_init, n_iter = e.budget[space]
            log.info("E4 %s %s: %d + %d evaluations", space, variant, n_init, n_iter)
            r = bo.maximise(f, d, int(n_init), int(n_iter), int(e.seed))
            feas = [i for i, inf in enumerate(r.info) if inf.get("feasible")]
            flagged = [i for i in feas if r.info[i]["flagged"]]
            best = r.best_index
            res_space[variant] = {
                "X": r.X,
                "y": r.y,
                "info": r.info,
                "best_index": best,
                "best_value": float(r.y[best]),
                "best_info": r.info[best],
                "n_evaluated": len(r.y),
                "n_feasible": len(feas),
                "n_flagged": len(flagged),
                "best_flagged": bool(r.info[best].get("flagged", False)),
            }
        # focusing maps of both optima for figures
        for variant in ("naive", "aware"):
            u = res_space[variant]["X"][res_space[variant]["best_index"]]
            des, evr = ev(u)
            if evr is None:
                continue
            maps = {}
            for label, r in evr.results.items():
                maps[label] = {
                    "stable_mean": np.array([q.x for q in r.mean_eq if q.stable]).reshape(-1, 2),
                    "clusters": [
                        {
                            k: c[k]
                            for k in (
                                "member_points",
                                "p_exist",
                                "from_mean_field",
                                "member_mean",
                                "cov",
                                "chi2",
                            )
                            if k in c
                        }
                        for c in r.clusters
                    ],
                    "grid": r.grid,
                    "inside": doa.inside(evr.cases[label].features(r.grid)),
                }
            res_space[variant]["best_poly"] = des.poly.vertices
            res_space[variant]["maps"] = maps
        summ["spaces"][space] = res_space
    common.write_json(out / "summary.json", summ)
    return summ
