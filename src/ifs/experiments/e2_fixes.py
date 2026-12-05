"""E2: targeted fixes for the stated limitations, and the data-drift matrix.

Variants (all on the group split, same seeds):
    B            Ward-Bond baseline: MLP on the 6 base features, 36-fold augmentation, MSE.
    EQ           exactly equivariant model (local frame), no augmentation, MSE.
    HYD          baseline + beta_h = a / D_h and Re_h (the authors' suggested features).
    LM           baseline with the direction + log-magnitude loss.
    EQ_HYD       EQ + HYD.
    EQ_HYD_LM    EQ + HYD + LM.
    EQ_HYD_WALL  EQ_HYD + normalised wall distance (gives up geometry-freeness).

Phase 1 trains all variants on the training subsets {R,T}, {R,S}, {T,S} and
{R,T,S}. The best combination is chosen on the validation set of {R,T,S}
(pre-registered rule in configs/default.yaml; never on test data). Phase 2
completes the full train-subset x test-geometry matrix ({R}, {T}, {S} too) for
B and the best combination. Learning curves compare EQ and B on fractions of
the {R,T,S} training points.

Drift (pre-registered): for each test geometry G, training subset S containing
G and added geometry G' not in S, delta = metric(S + G', G) - metric(S, G),
averaged over seeds and then over all (G, G', S). Positive delta means adding
a geometry hurts an existing one.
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

log = logging.getLogger(__name__)
GEOMS = ("R", "T", "S")
VARIANTS = {
    "B": {"kind": "mlp", "features": "base", "loss": "mse", "aug": "fixed"},
    "EQ": {"kind": "equivariant", "features": "base", "loss": "mse", "aug": "none"},
    "HYD": {"kind": "mlp", "features": "hyd", "loss": "mse", "aug": "fixed"},
    "LM": {"kind": "mlp", "features": "base", "loss": "logmag", "aug": "fixed"},
    "EQ_HYD": {"kind": "equivariant", "features": "hyd", "loss": "mse", "aug": "none"},
    "EQ_HYD_LM": {"kind": "equivariant", "features": "hyd", "loss": "logmag", "aug": "none"},
    "EQ_HYD_WALL": {"kind": "equivariant", "features": "hyd_wall", "loss": "mse", "aug": "none"},
}
GEOMETRY_FREE = ("B", "EQ", "HYD", "LM", "EQ_HYD", "EQ_HYD_LM")
ALL_SUBSETS = [s for k in (1, 2, 3) for s in itertools.combinations(GEOMS, k)]


def key(s) -> str:
    return "".join(s)


def _spec(cfg: Cfg, variant: str, subset, seed: int, **extra) -> dict:
    v = VARIANTS[variant]
    e = cfg.e2
    tr = e.training_aug if v["aug"] == "fixed" else e.training_noaug
    return {
        "name": f"{variant}_{key(subset)}_s{seed}" + extra.pop("suffix", ""),
        "protocol": "group",
        "train_geoms": list(subset),
        "test_geoms": list(GEOMS),
        "split_seed": e.split_seed,
        "seed": seed,
        "training": dict(tr.to_dict()),
        **v,
        **extra,
    }


def _mean_metrics(runs: list[dict], g: str) -> dict[str, float]:
    ks = ("mse", "angle50", "angle90", "mag50", "mag90")
    return {
        **{k: float(np.mean([r["metrics"][g][k] for r in runs])) for k in ks},
        **{f"{k}_sd": float(np.std([r["metrics"][g][k] for r in runs], ddof=1)) for k in ks},
    }


def drift(matrix: dict[str, dict[str, dict[str, float]]], metric: str) -> dict[str, Any]:
    """Mean change of ``metric`` on existing geometries when a geometry is added."""
    deltas = []
    for g in GEOMS:
        for s in ALL_SUBSETS:
            if g not in s:
                continue
            for g2 in GEOMS:
                if g2 in s:
                    continue
                s2 = tuple(x for x in GEOMS if x in s or x == g2)
                if key(s) in matrix and key(s2) in matrix:
                    a, b = matrix[key(s)][g][metric], matrix[key(s2)][g][metric]
                    deltas.append(
                        {
                            "test": g,
                            "from": key(s),
                            "to": key(s2),
                            "delta": b - a,
                            "rel": (b - a) / a,
                        }
                    )
    d = np.array([x["delta"] for x in deltas])
    r = np.array([x["rel"] for x in deltas])
    return {
        "mean_delta": float(d.mean()),
        "mean_rel": float(r.mean()),
        "n_worse": int((d > 0).sum()),
        "n": len(d),
        "pairs": deltas,
    }


PHASE1_KEYS = tuple(key(s) for s in ALL_SUBSETS if len(s) >= 2)


def drift_summaries(summ: dict[str, Any]) -> dict[str, Any]:
    """Drift of B and the best combination on the full matrix, and of every
    variant on the phase-1 subsets only (the same pairs for all variants)."""
    out: dict[str, Any] = {}
    for v in sorted({"B", summ["best"]}):
        out[f"drift_{v}"] = {m: drift(summ["ablation"][v], m) for m in ("angle50", "mag50")}
    out["drift_phase1"] = {
        v: {m: drift({k: a[k] for k in PHASE1_KEYS if k in a}, m) for m in ("angle50", "mag50")}
        for v, a in summ["ablation"].items()
    }
    return out


def resummarise(cfg: Cfg) -> dict[str, Any]:
    """Recompute the drift fields of results/e2/summary.json from its own ablation table
    (no training). Used after the phase-1 drift bug fix (docs/DECISIONS.md)."""
    p = common.out_dir("e2") / "summary.json"
    summ = common.read_json(p)
    summ.update(drift_summaries(summ))
    common.write_json(p, summ)
    return summ


def posthoc(cfg: Cfg, workers: int) -> dict[str, Any]:
    """Post hoc (added after the E2 results): the baseline B on {R,T,S} with a
    longer training budget, to separate the effect of the architecture from
    the epoch cap of the augmented runs. Same split, seeds and data."""
    e = cfg.e2
    specs = [
        _spec(
            cfg,
            "B",
            GEOMS,
            sd,
            suffix="_long",
            training=dict(e.posthoc_training_long.to_dict()),
        )
        for sd in e.seeds
    ]
    res = common.run_parallel(run_job, specs, workers)
    out = {
        "label": "post hoc",
        "training": dict(e.posthoc_training_long.to_dict()),
        "B_long_RTS": {g: _mean_metrics(res, g) for g in GEOMS},
        "epochs": [r["epochs"] for r in res],
        "seconds": [r["seconds"] for r in res],
        "val_metrics": [r["val_metrics"] for r in res],
    }
    common.write_json(common.out_dir("e2") / "posthoc.json", out)
    return out


def run(cfg: Cfg, workers: int) -> dict[str, Any]:
    out = common.out_dir("e2")
    e = cfg.e2
    seeds = list(e.seeds)
    phase1_subsets = [s for s in ALL_SUBSETS if len(s) >= 2]
    bins_variants = set(e.bin_variants)
    specs = []
    for v in VARIANTS:
        for s in phase1_subsets:
            for sd in seeds:
                rp = len(s) == 3 and sd == seeds[0]
                specs.append(_spec(cfg, v, s, sd, return_pred=rp))
    # learning curves (EQ against B; the fraction 1.0 point is the phase-1 run)
    for v in e.lc_variants:
        for f in e.lc_fractions:
            if f < 1.0:
                specs.append(_spec(cfg, v, GEOMS, seeds[0], train_fraction=f, suffix=f"_f{f}"))
    log.info("E2 phase 1: %d models", len(specs))
    res = common.run_parallel(run_job, specs, workers)
    by = {r["name"]: r for r in res}

    # pre-registered selection on the validation set of {R,T,S}
    def val_score(v: str) -> float:
        runs = [by[f"{v}_RTS_s{sd}"] for sd in seeds]
        bl = [by[f"B_RTS_s{sd}"] for sd in seeds]
        sc = 0.0
        for m in ("angle50", "mag50"):
            sc += np.mean([r["val_metrics"][m] for r in runs]) / np.mean(
                [r["val_metrics"][m] for r in bl]
            )
        return float(sc / 2)

    scores = {v: val_score(v) for v in GEOMETRY_FREE}
    best = min(scores, key=scores.get)
    log.info("E2 best combination on validation: %s (%s)", best, scores)

    specs2 = []
    for v in sorted({"B", best}):
        for s in ALL_SUBSETS:
            if len(s) == 1:
                for sd in seeds:
                    specs2.append(_spec(cfg, v, s, sd))
    res2 = common.run_parallel(run_job, specs2, workers)
    by.update({r["name"]: r for r in res2})
    common.write_json(
        out / "runs.json",
        [{k: v for k, v in r.items() if k not in ("pred", "val_loss_history")} for r in res + res2],
    )

    summ: dict[str, Any] = {"val_scores": scores, "best": best, "matrix": {}, "ablation": {}}
    for v in VARIANTS:
        summ["ablation"][v] = {}
        for s in ALL_SUBSETS:
            runs = [by.get(f"{v}_{key(s)}_s{sd}") for sd in seeds]
            if any(r is None for r in runs):
                continue
            summ["ablation"][v][key(s)] = {g: _mean_metrics(runs, g) for g in GEOMS}
            summ["ablation"][v][key(s)]["seconds"] = float(np.mean([r["seconds"] for r in runs]))
            summ["ablation"][v][key(s)]["epochs"] = float(np.mean([r["epochs"] for r in runs]))
    for v in sorted({"B", best}):
        summ["matrix"][v] = summ["ablation"][v]
    summ.update(drift_summaries(summ))
    # learning curves
    lc = {}
    for v in e.lc_variants:
        pts = []
        for f in e.lc_fractions:
            r = by[f"{v}_RTS_s{seeds[0]}" + ("" if f >= 1.0 else f"_f{f}")]
            pts.append(
                {
                    "fraction": f,
                    "n_train": r["n_train"],
                    "seconds": r["seconds"],
                    "epochs": r["epochs"],
                    **{g: r["metrics"][g] for g in GEOMS},
                }
            )
        lc[v] = pts
    summ["learning_curves"] = lc
    # error by |C_L| bin on the {R,T,S} test sets (seed 0)
    targets = test_targets(specs[0])
    Y = np.concatenate([targets[g][0] for g in GEOMS])
    edges = np.array(cfg.e1.cl_bins)
    cm = np.linalg.norm(Y, axis=1)
    binres = {}
    for v in VARIANTS:
        if v not in bins_variants and v != best:
            continue
        P = np.concatenate([by[f"{v}_RTS_s{seeds[0]}"]["pred"][g][:, :2] for g in GEOMS]).astype(
            float
        )
        ang = metrics.angle_error_deg(P, Y)
        mag = metrics.magnitude_error_pct(P, Y)
        rows = []
        for lo, hi in itertools.pairwise(edges):
            m = (cm >= lo) & (cm < hi)
            if m.sum():
                rows.append(
                    {
                        "lo": lo,
                        "hi": hi,
                        "n": int(m.sum()),
                        "angle50": float(np.nanmedian(ang[m])),
                        "mag50": float(np.nanmedian(mag[m])),
                        "angle90": float(np.nanpercentile(ang[m], 90)),
                        "mag90": float(np.nanpercentile(mag[m], 90)),
                    }
                )
        binres[v] = rows
    summ["cl_bins"] = binres
    common.write_json(out / "summary.json", summ)
    return summ
