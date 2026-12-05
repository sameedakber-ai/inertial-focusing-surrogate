"""E1: uncertainty from deep ensembles.

- In-distribution: M members of the Ward-Bond architecture trained on R, T and
  S (group split, 36-fold augmentation, bootstrap of DNS points, different
  seeds); a heteroscedastic variant trained on the Gaussian NLL.
- Calibration (90 % interval coverage per component, reliability curve),
  error against uncertainty (Spearman, selective prediction), and uncertainty
  by |C_L| bin.
- Out of distribution: leave one geometry out; ratio of the median predictive
  standard deviation on the held-out geometry to that on the in-distribution
  test data. Gate (frozen): ratio > threshold for the required number of
  held-out geometries.
"""

from __future__ import annotations

import itertools
import logging
from typing import Any

import numpy as np

from ifs import metrics
from ifs.config import Cfg
from ifs.experiments import common
from ifs.experiments.jobs import run_job, test_targets
from ifs.models.ensemble import combine

log = logging.getLogger(__name__)
GEOMS = ("R", "T", "S")


def _spec(cfg: Cfg, name: str, train_geoms, seed: int, loss: str, save: str | None) -> dict:
    e = cfg.e1
    return {
        "name": name,
        "protocol": "group",
        "kind": "mlp",
        "loss": loss,
        "features": "base",
        "aug": "fixed",
        "train_geoms": list(train_geoms),
        "test_geoms": list(GEOMS),
        "split_seed": e.split_seed,
        "seed": seed,
        "bootstrap": True,
        "training": dict(e.training.to_dict()),
        "return_pred": True,
        "save_model": save,
    }


def analyse(preds: np.ndarray, Y: np.ndarray, cfg: Cfg) -> dict[str, Any]:
    """Accuracy, calibration and error-uncertainty statistics of one ensemble on one set."""
    e = cfg.e1
    mean, sd = combine(preds)
    u = np.hypot(sd[:, 0], sd[:, 1])
    err = np.hypot(*(mean - Y).T)
    ok = np.linalg.norm(Y, axis=1) > 0
    ang = metrics.angle_error_deg(mean, Y)
    mag = metrics.magnitude_error_pct(mean, Y)
    levels = np.array(e.reliability_levels)
    fr = np.array(e.selective_fractions)
    cm = np.linalg.norm(Y, axis=1)
    edges = np.array(e.cl_bins)
    bins = []
    for lo, hi in itertools.pairwise(edges):
        m = (cm >= lo) & (cm < hi)
        if m.sum() == 0:
            continue
        bins.append(
            {
                "lo": lo,
                "hi": hi,
                "n": int(m.sum()),
                "angle50": float(np.nanmedian(ang[m])),
                "mag50": float(np.nanmedian(mag[m])),
                "u50": float(np.median(u[m])),
                "u_rel50": float(np.median(u[m] / cm[m])),
                "err_rel50": float(np.median(err[m] / cm[m])),
                "coverage90": metrics.interval_coverage(mean[m], sd[m], Y[m], 0.9).tolist(),
            }
        )
    return {
        "metrics": metrics.summary(mean, Y),
        "coverage90": metrics.interval_coverage(mean, sd, Y, 0.9).tolist(),
        "reliability": {
            "levels": levels.tolist(),
            "coverage": metrics.reliability_curve(mean, sd, Y, levels).tolist(),
        },
        "spearman_u_err": metrics.spearman(u, err),
        "spearman_u_angle": metrics.spearman(u[ok], ang[ok]),
        "spearman_urel_mag": metrics.spearman(u[ok] / np.linalg.norm(mean[ok], axis=1), mag[ok]),
        "selective": {
            "fractions": fr.tolist(),
            "angle50": metrics.selective_curve(u[ok], ang[ok], fr).tolist(),
            "mag50": metrics.selective_curve(
                u[ok] / np.linalg.norm(mean[ok], axis=1), mag[ok], fr
            ).tolist(),
            "err_mean": metrics.selective_curve(u, err, fr, "mean").tolist(),
        },
        "u50": float(np.median(u)),
        "u_rel50": float(np.median(u[ok] / cm[ok])),
        "bins": bins,
    }


def posthoc(cfg: Cfg) -> dict[str, Any]:
    """Post hoc (added after the E1 results): error against *relative* uncertainty.

    The pre-registered selective curve for the angle error ranks points by the
    absolute predictive spread, which is smallest where |C_L| is small and the
    angle error is largest. Here points are ranked by u / |C_L,pred| instead.
    Uses the saved in-distribution test predictions only; nothing is retrained.
    """
    d = np.load(common.out_dir("e1") / "in_dist_test_predictions.npz")
    P = np.concatenate([d[f"pred_{g}"] for g in GEOMS], 1).astype(float)
    Y = np.concatenate([d[f"y_{g}"] for g in GEOMS]).astype(float)
    mean, sd = combine(P)
    ok = np.linalg.norm(Y, axis=1) > 0
    u_rel = np.hypot(sd[:, 0], sd[:, 1])[ok] / np.linalg.norm(mean[ok], axis=1)
    ang = metrics.angle_error_deg(mean[ok], Y[ok])
    mag = metrics.magnitude_error_pct(mean[ok], Y[ok])
    fr = np.array(cfg.e1.selective_fractions)
    out = {
        "label": "post hoc",
        "spearman_urel_angle": metrics.spearman(u_rel, ang),
        "selective_fractions": fr.tolist(),
        "selective_angle50_by_urel": metrics.selective_curve(u_rel, ang, fr).tolist(),
        "selective_mag50_by_urel": metrics.selective_curve(u_rel, mag, fr).tolist(),
    }
    out["doa_logo"] = doa_logo(cfg)
    common.write_json(common.out_dir("e1") / "posthoc.json", out)
    return out


def doa_logo(cfg: Cfg) -> dict[str, Any]:
    """Post hoc: does the feature-space applicability check of E4 flag an unseen
    geometry? Fitted on the training points of two geometries (group split,
    un-augmented invariants), applied to the test points of all three."""
    from ifs.design.applicability import Applicability
    from ifs.experiments.jobs import make_sets

    res = {}
    for g in GEOMS:
        tr = [x for x in GEOMS if x != g]
        sets = make_sets(
            {
                "protocol": "group",
                "train_geoms": tr,
                "test_geoms": list(GEOMS),
                "split_seed": cfg.e1.split_seed,
                "seed": 0,
                "features": "base",
                "aug": "none",
            },
            cfg,
        )
        doa = Applicability.fit(
            sets["X"], sets["Xv"], int(cfg.e4.doa_k), float(cfg.e4.doa_quantile)
        )
        res[g] = {
            f"frac_outside_{x}": float(1 - doa.inside(sets["test"][x][0]).mean()) for x in GEOMS
        }
    return res


def run(cfg: Cfg, workers: int) -> dict[str, Any]:
    out = common.out_dir("e1")
    e = cfg.e1
    specs = []
    for k in range(e.n_members):
        specs.append(
            _spec(
                cfg,
                f"ens_RTS_m{k}",
                GEOMS,
                e.seed0 + k,
                "mse",
                f"results/models/e1_RTS/member{k}.pt",
            )
        )
    for k in range(e.n_members_hetero):
        specs.append(_spec(cfg, f"het_RTS_m{k}", GEOMS, e.seed0 + k, "nll", None))
    for g in GEOMS:
        tr = [x for x in GEOMS if x != g]
        for k in range(e.n_members_logo):
            specs.append(_spec(cfg, f"logo_{g}_m{k}", tr, e.seed0 + k, "mse", None))
    log.info("E1: %d models", len(specs))
    res = common.run_parallel(run_job, specs, workers)
    by = {r["name"]: r for r in res}
    targets = test_targets(specs[0])
    Y = {g: targets[g][0] for g in GEOMS}

    def stack(prefix: str, n: int, g: str) -> np.ndarray:
        return np.stack([by[f"{prefix}_m{k}"]["pred"][g] for k in range(n)]).astype(float)

    summ: dict[str, Any] = {"members": {}, "in_dist": {}, "hetero": {}, "logo": {}}
    for r in res:
        summ["members"][r["name"]] = {
            "epochs": r["epochs"],
            "seconds": r["seconds"],
            "metrics": r["metrics"],
        }
    allY = np.concatenate([Y[g] for g in GEOMS])
    for label, prefix, n in (
        ("in_dist", "ens_RTS", e.n_members),
        ("hetero", "het_RTS", e.n_members_hetero),
    ):
        P = {g: stack(prefix, n, g) for g in GEOMS}
        summ[label] = {g: analyse(P[g], Y[g], cfg) for g in GEOMS}
        summ[label]["all"] = analyse(np.concatenate([P[g] for g in GEOMS], 1), allY, cfg)
        if label == "in_dist":
            np.savez_compressed(
                out / "in_dist_test_predictions.npz",
                **{f"pred_{g}": P[g].astype(np.float32) for g in GEOMS},
                **{f"y_{g}": Y[g].astype(np.float32) for g in GEOMS},
            )
    ratios = {}
    for g in GEOMS:
        tr = [x for x in GEOMS if x != g]
        Pin = np.concatenate([stack(f"logo_{g}", e.n_members_logo, x) for x in tr], 1)
        Yin = np.concatenate([Y[x] for x in tr])
        Pout = stack(f"logo_{g}", e.n_members_logo, g)
        a_in, a_out = analyse(Pin, Yin, cfg), analyse(Pout, Y[g], cfg)
        r_abs = a_out["u50"] / a_in["u50"]
        r_rel = a_out["u_rel50"] / a_in["u_rel50"]
        # same geometry when it was in the training set (in-distribution ensemble)
        u_seen = summ["in_dist"][g]["u50"]
        ratios[g] = {
            "u50_in": a_in["u50"],
            "u50_out": a_out["u50"],
            "ratio": r_abs,
            "ratio_rel": r_rel,
            "ratio_vs_seen": a_out["u50"] / u_seen,
            "passed": r_abs > e.ood_ratio_threshold,
            "in": a_in,
            "out": a_out,
        }
    summ["logo"] = ratios
    n_pass = sum(v["passed"] for v in ratios.values())
    summ["gate"] = {
        "threshold": e.ood_ratio_threshold,
        "required": e.ood_required,
        "n_pass": n_pass,
        "ratios": {g: ratios[g]["ratio"] for g in GEOMS},
        "passed": n_pass >= e.ood_required,
    }
    common.write_json(out / "summary.json", summ)
    posthoc(cfg)
    return summ
