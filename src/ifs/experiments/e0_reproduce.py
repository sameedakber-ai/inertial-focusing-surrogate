"""E0: duct-solver verification and reproduction of Ward-Bond et al. (2026).

Parts:
1. Solver: convergence to the analytic rectangle, circle and equilateral
   triangle solutions; error of the dataset features at the dataset resolution.
2. r0: the comparison with Su et al. (rectangular, un-augmented, 5660 training
   and 2328 test points). Several seeds, the authors' protocol (early stopping
   on the test set, as in their released r0 config) and a strict variant
   (early stopping on a split of the training set), plus a Nesterov SGD check.
3. Generalisation table (their Table S5 without the unavailable trapezoid set):
   train on {R}, {R, T}, {R, T, S}; test on each geometry.
4. The authors' released checkpoints evaluated on our test sets (diagnostic).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from ifs import metrics
from ifs.config import REPO, Cfg
from ifs.experiments import common
from ifs.experiments.jobs import make_sets, run_job
from ifs.flow import analytic as an
from ifs.flow import duct_solver as ds
from ifs.flow import geometry as geo

log = logging.getLogger(__name__)


# ---------------------------------------------------------------- solver


def _eval_points(poly: geo.Polygon, n: int, band: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    xmin, xmax, ymin, ymax = poly.bbox
    p = np.column_stack([rng.uniform(xmin, xmax, 8 * n), rng.uniform(ymin, ymax, 8 * n)])
    p = p[poly.contains(p)]
    lc = min(xmax - xmin, ymax - ymin)
    return p[poly.wall_distance(p) > band * lc][:n]


FAMILIES = (("w",), ("wx", "wy"), ("wxx", "wyy", "wxy"))


def _family_scale(r: dict[str, np.ndarray], k: str) -> float:
    """Largest |exact value| over the derivative family of field ``k``."""
    fam = next(f for f in FAMILIES if k in f)
    return float(max(np.abs(r[j]).max() for j in fam))


def solver_convergence(cfg: Cfg) -> dict[str, Any]:
    """Max relative error of w and its derivatives against analytic solutions.

    Error of a field = max over evaluation points of |numeric - exact| divided
    by the largest exact value of its family over the same points: w by max |w|;
    w_x, w_y by max(|w_x|, |w_y|); w_xx, w_yy, w_xy by max(|w_xx|, |w_yy|, |w_xy|).
    (Per-field scaling fails for the circle, where w_xy is identically zero.)
    Points lie at least ``verify_band`` times the shortest side from the walls
    (the lift model is never evaluated closer than half a particle diameter, at
    least 0.05 H in the data).
    """
    fc = cfg.flow
    cases = {
        "rectangle_AR2": (geo.rectangle(2.0, 1.0), lambda x, y: an.rectangle(x, y, 2.0, 1.0)),
        "circle": (geo.circle(1.0), lambda x, y: an.circle(x, y, 0.5)),
        "triangle": (
            geo.equilateral_triangle(1.0),
            lambda x, y: an.equilateral_triangle(x, y, 1.0),
        ),
    }
    out: dict[str, Any] = {}
    for name, (poly, ref) in cases.items():
        p = _eval_points(poly, int(fc.verify_points), float(fc.verify_band), cfg.seed)
        r = ref(p[:, 0], p[:, 1])
        rows = []
        for n in fc.verify_cells:
            f = ds.solve(poly, int(n))
            e = f.eval(p, scaled=True)
            err = {k: float(np.abs(e[k] - r[k]).max() / _family_scale(r, k)) for k in ds.FIELDS}
            rows.append({"n_cells": int(n), "h": f.h, **err})
        hs = np.array([row["h"] for row in rows])
        orders = {}
        for k in ds.FIELDS:
            ev = np.array([row[k] for row in rows])
            # observed order from the first three levels (before any round-off floor)
            orders[k] = float(np.polyfit(np.log(hs[:3]), np.log(ev[:3]), 1)[0])
        out[name] = {"levels": rows, "order": orders, "n_points": len(p)}
    fin = {k: max(out[c]["levels"][-1][k] for c in out) for k in ds.FIELDS}
    deriv = max(fin[k] for k in ds.FIELDS if k != "w")
    out["finest_max_error"] = fin
    out["gate_w"] = {"target": cfg.gates.e0_solver_w, "value": fin["w"]}
    out["gate_deriv"] = {"target": cfg.gates.e0_solver_deriv, "value": deriv}
    out["passed"] = fin["w"] <= cfg.gates.e0_solver_w and deriv <= cfg.gates.e0_solver_deriv
    return out


def dataset_feature_error(cfg: Cfg) -> dict[str, Any]:
    """Error of the six features at the rectangular data points and dataset resolution,
    against the analytic series (relative to the largest |feature| per AR)."""
    from ifs.data import features as F
    from ifs.data import loader

    ph = cfg.physics
    df = common.dataset(cfg)
    out = {}
    for AR in (1, 2, 3, 4):
        d = df[(df.geom == "R") & (df.AR == AR)]
        p = d[["x", "y"]].to_numpy()
        a = d["a"].to_numpy()
        ex = an.rectangle(p[:, 0], p[:, 1], AR * ph.H, ph.H)
        wmax = float(an.rectangle(np.zeros(1), np.zeros(1), AR * ph.H, ph.H)["w"][0])
        s = d["U_m"].to_numpy() / wmax
        w = ex["w"] * s
        exact = np.column_stack(
            [
                ph.rho * w * a / ph.mu,
                ex["wx"] * s * a / w,
                ex["wy"] * s * a / w,
                ex["wxx"] * s * a**2 / w,
                ex["wyy"] * s * a**2 / w,
                ex["wxy"] * s * a**2 / w,
            ]
        )
        num = d[list(F.BASE)].to_numpy()
        out[f"AR{AR}"] = {
            k: float(np.abs(num[:, i] - exact[:, i]).max() / np.abs(exact[:, i]).max())
            for i, k in enumerate(F.BASE)
        }
        _ = loader  # geometry convention documented in ifs.data.loader
    out["max"] = max(max(v.values()) for v in out.values())
    return out


# ---------------------------------------------------------------- reproduction


def _released_net(ckpt_dir: Path):
    """The authors' released checkpoint as a numpy function of raw features."""
    sd = torch.load(ckpt_dir / "checkpoints" / "best.ckpt", map_location="cpu", weights_only=True)
    sd = sd["state_dict"]
    layers = [
        (sd[f"stack.{i}.weight"].numpy(), sd[f"stack.{i}.bias"].numpy()) for i in (0, 2, 4, 6)
    ]
    sc = yaml.safe_load((ckpt_dir / "scaler.yaml").read_text())
    scale, off = np.array(sc["scale"]), np.array(sc["min"])

    def net(X: np.ndarray) -> np.ndarray:
        z = X * scale + off
        for i, (W, b) in enumerate(layers):
            z = z @ W.T + b
            if i < len(layers) - 1:
                z = np.maximum(z, 0.0)
        return z

    return net


def checkpoint_info(ckpt_dir: Path) -> dict[str, Any]:
    """Training metadata stored in a released Lightning checkpoint.

    rows_per_epoch is bounded from the optimiser step count: an epoch of N rows
    at batch size B takes ceil(N / B) steps.
    """
    c = torch.load(ckpt_dir / "checkpoints" / "best.ckpt", map_location="cpu", weights_only=True)
    conf = yaml.safe_load((ckpt_dir / "config.yaml").read_text())
    bs = int(conf["data"]["batch_size"])
    steps = int(c["global_step"]) / (int(c["epoch"]) + 1)
    es = next(v for k, v in c["callbacks"].items() if k.startswith("EarlyStopping"))
    return {
        "epoch": int(c["epoch"]),
        "steps_per_epoch": steps,
        "batch_size": bs,
        "rows_per_epoch_range": [int((steps - 1) * bs) + 1, int(steps * bs)],
        "best_val_loss": float(es["best_score"]),
        "train_file": Path(conf["paths"]["train_data"].replace("\\", "/")).name,
        "val_file": Path(conf["paths"]["val_data"].replace("\\", "/")).name,
    }


def _agg(runs: list[dict[str, Any]], geom: str) -> dict[str, Any]:
    keys = ("mse", "angle50", "angle90", "mag50", "mag90", "r2x", "r2y")
    vals = {k: [r["metrics"][geom][k] for r in runs] for k in keys}
    return {
        **{k: float(np.mean(v)) for k, v in vals.items()},
        **{f"{k}_sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0 for k, v in vals.items()},
        "per_seed": vals,
        "epochs": [r["epochs"] for r in runs],
        "seconds": [r["seconds"] for r in runs],
    }


def run(cfg: Cfg, workers: int, reuse_runs: bool = False) -> dict[str, Any]:
    """Run E0. With ``reuse_runs`` the trained-model results are read from
    results/e0/runs.json (written by an earlier run with the same specs) and only
    the solver verification and the summary are recomputed."""
    out_dir = common.out_dir("e0")
    e = cfg.e0
    summary: dict[str, Any] = {}

    log.info("E0 solver verification")
    summary["solver"] = solver_convergence(cfg)
    summary["dataset_features"] = dataset_feature_error(cfg)

    log.info("E0 r0 reproduction")
    specs = []
    for s in e.seeds:
        base = {"protocol": "r0", "kind": "mlp", "loss": "mse", "features": "base", "aug": "none"}
        base.update({"train_geoms": ["R"], "test_geoms": ["R"], "split_seed": e.split_seed})
        specs.append({**base, "name": f"r0_paper_s{s}", "seed": s, "val_is_test": True})
        specs.append({**base, "name": f"r0_strict_s{s}", "seed": s, "val_is_test": False})
    for s in e.seeds[: e.n_sgd_seeds]:
        specs.append(
            {
                "protocol": "r0",
                "kind": "mlp",
                "loss": "mse",
                "features": "base",
                "aug": "none",
                "train_geoms": ["R"],
                "test_geoms": ["R"],
                "split_seed": e.split_seed,
                "name": f"r0_sgd_s{s}",
                "seed": s,
                "val_is_test": True,
                "training": {"optimizer": "nesterov"},
            }
        )
    for sp in e.posthoc_split_seeds:  # post hoc: sensitivity to the random r0 split
        specs.append(
            {
                "protocol": "r0",
                "kind": "mlp",
                "loss": "mse",
                "features": "base",
                "aug": "none",
                "train_geoms": ["R"],
                "test_geoms": ["R"],
                "split_seed": sp,
                "name": f"r0_paper_split{sp}",
                "seed": e.seeds[0],
                "val_is_test": True,
            }
        )
    log.info("E0 generalisation table")
    for subset in e.table_subsets:
        for s in e.table_seeds:
            specs.append(
                {
                    "name": f"table_{''.join(subset)}_s{s}",
                    "protocol": "row",
                    "kind": "mlp",
                    "loss": "mse",
                    "features": "base",
                    "aug": "fixed",
                    "train_geoms": list(subset),
                    "test_geoms": ["R", "T", "S"],
                    "split_seed": e.split_seed,
                    "seed": s,
                    "training": dict(e.table_training.to_dict()),
                }
            )
    runs_path = out_dir / "runs.json"
    if reuse_runs and runs_path.exists():
        res = common.read_json(runs_path)
        have = {r["name"] for r in res}
        todo = [sp for sp in specs if sp["name"] not in have]
        log.info("E0: reusing %d runs from %s, training %d", len(res), runs_path, len(todo))
        if todo:
            res += common.run_parallel(run_job, todo, workers)
            common.write_json(runs_path, res)
    else:
        res = common.run_parallel(run_job, specs, workers)
        common.write_json(runs_path, res)
    by = {r["name"]: r for r in res}

    r0p = [by[f"r0_paper_s{s}"] for s in e.seeds]
    r0s = [by[f"r0_strict_s{s}"] for s in e.seeds]
    r0g = [by[f"r0_sgd_s{s}"] for s in e.seeds[: e.n_sgd_seeds]]
    summary["r0"] = {
        "n_train": r0p[0]["n_train"],
        "n_test": r0p[0]["metrics"]["R"]["n"],
        "paper": dict(e.paper_r0.to_dict()),
        "ours_paper_protocol": _agg(r0p, "R"),
        "ours_strict": _agg(r0s, "R"),
        "ours_nesterov": _agg(r0g, "R"),
    }
    if e.posthoc_split_seeds:
        runs = [by[f"r0_paper_s{e.seeds[0]}"]] + [
            by[f"r0_paper_split{sp}"] for sp in e.posthoc_split_seeds
        ]
        summary["r0"]["posthoc_split_variability"] = {
            "split_seeds": [e.split_seed, *e.posthoc_split_seeds],
            **_agg(runs, "R"),
        }
    ours = summary["r0"]["ours_paper_protocol"]
    g = cfg.gates
    summary["r0"]["gate"] = {
        "angle50": ours["angle50"],
        "mag50": ours["mag50"],
        "angle_target": [e.paper_r0.angle50 - g.e0_angle_tol, e.paper_r0.angle50 + g.e0_angle_tol],
        "mag_target": [e.paper_r0.mag50 - g.e0_mag_tol, e.paper_r0.mag50 + g.e0_mag_tol],
        "passed": abs(ours["angle50"] - e.paper_r0.angle50) <= g.e0_angle_tol
        and abs(ours["mag50"] - e.paper_r0.mag50) <= g.e0_mag_tol,
    }

    table = {}
    for subset in e.table_subsets:
        key = "".join(subset)
        runs = [by[f"table_{key}_s{s}"] for s in e.table_seeds]
        table[key] = {gg: _agg(runs, gg) for gg in ("R", "T", "S")}
    summary["table"] = table
    summary["table_paper"] = {k: v for k, v in e.paper_table.to_dict().items()}
    summary["table_trends"] = _trends(table)
    summary["table_trends_on_paper_table"] = _trends(_paper_table(e.paper_table.to_dict()))

    # released checkpoints on our test sets
    mfl = REPO / cfg.data.mfl_dir / "checkpoints"
    rel = {}
    if mfl.exists():
        sets = make_sets(
            {
                "protocol": "r0",
                "split_seed": e.split_seed,
                "features": "base",
                "seed": 0,
                "val_is_test": True,
            },
            cfg,
        )
        X, Y = sets["test"]["R"]
        rel["r0_on_our_r0_test"] = metrics.summary(_released_net(mfl / "r0")(X), Y)
        rel["r0_checkpoint_info"] = checkpoint_info(mfl / "r0")
        tsets = make_sets(
            {
                "protocol": "row",
                "split_seed": e.split_seed,
                "features": "base",
                "seed": 0,
                "train_geoms": ["R"],
                "test_geoms": ["R", "T", "S"],
                "aug": "fixed",
            },
            cfg,
        )
        for ck in ("r", "rt", "rts"):
            net = _released_net(mfl / ck)
            rel[ck] = {
                gg: metrics.summary(net(tsets["test"][gg][0]), tsets["test"][gg][1])
                for gg in ("R", "T", "S")
            }
    summary["released_checkpoints"] = rel
    summary["passed"] = bool(
        summary["solver"]["passed"]
        and summary["r0"]["gate"]["passed"]
        and summary["table_trends"]["passed"]
    )
    common.write_json(out_dir / "summary.json", summary)
    return summary


def _paper_table(t: dict[str, Any]) -> dict[str, Any]:
    """Table S5 values ([angle50, angle90, mag50, mag90]) in the layout of ours."""
    keys = ("angle50", "angle90", "mag50", "mag90")
    return {
        tr: {g: dict(zip(keys, v, strict=True)) for g, v in row.items()} for tr, row in t.items()
    }


def _trends(table: dict[str, Any]) -> dict[str, Any]:
    """Qualitative trends of the paper's Table S5 (pre-registered in configs/default.yaml)."""
    R, RT, RTS = table["R"], table["RT"], table["RTS"]
    t1 = {
        m: 1 - RT["T"][m] / R["T"][m] for m in ("angle50", "mag50")
    }  # relative improvement on T when T is added
    t2 = {m: RT["R"][m] - R["R"][m] for m in ("angle50", "mag50")}  # change on R when T added
    t3 = all(
        row["S"][m] >= max(row["R"][m], row["T"][m])
        for row in (R, RT, RTS)
        for m in ("angle50", "mag50")
    )
    t4 = {m: 1 - RTS["S"][m] / RT["S"][m] for m in ("angle50", "mag50")}
    res = {
        "T1_adding_T_improves_T": {"rel_improvement": t1, "passed": min(t1.values()) >= 0.3},
        "T2_adding_T_hurts_R": {"change": t2, "passed": max(t2.values()) > 0},
        "T3_S_hardest_median_before_S_added": {"passed": t3},
        "T4_adding_S_improves_S": {"rel_improvement": t4, "passed": min(t4.values()) > 0},
    }
    res["passed"] = all(v["passed"] for v in res.values())
    return res
