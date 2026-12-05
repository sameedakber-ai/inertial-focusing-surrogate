"""One training job = one model trained and evaluated from a small spec.

Specs are plain dicts so they can be sent to worker processes. Each worker
builds the data sets itself from the processed table (cached per process).

Spec keys:
    name: label.
    protocol: "r0" (un-augmented rectangular set without the 80 centre points,
        exactly n_test test points; Ward-Bond comparison with Su et al.),
        "row" (augment 36-fold, then split rows 70/15/15: the protocol the
        Ward-Bond paper describes) or "group" (split DNS points 70/15/15 and keep
        all 36 copies of a point in one subset; used for E1 and E2).
    train_geoms: list of geometries in the training set.
    test_geoms: list of geometries to evaluate on (their test subsets).
    split_seed: seed of the split.
    kind: "mlp" or "equivariant".  loss: "mse", "nll" or "logmag".
    features: "base", "hyd" (base + beta_h, Re_h) or "hyd_wall" (+ dwall_n).
    aug: "fixed" (train on the 36 stored copies), "online" (one random group
        element per row per batch) or "none".
    seed: training seed.  bootstrap: resample training DNS points with replacement.
    train_fraction: fraction of training DNS points kept (learning curves).
    val_is_test: early stopping on the test set (r0 protocol of the paper's code).
    training: overrides of the ``training`` config section.
    return_pred: also return predictions on the test sets.
    save_model: path to save the state dict and scaling (optional).
"""

from __future__ import annotations

from functools import cache
from typing import Any

import numpy as np
import pandas as pd
import torch

from ifs import metrics
from ifs.config import REPO, Cfg, load
from ifs.data import augment as A
from ifs.data import features as F
from ifs.data import splits
from ifs.training import build_model, predict, train

FEATURE_SETS = {
    "base": F.BASE,
    "hyd": F.BASE + F.EXTRA_HYD,
    "hyd_wall": F.BASE + F.EXTRA_HYD + F.EXTRA_WALL,
}
N_ROT = 18  # rotations by 20 degrees; with reflections 36 copies


@cache
def _table(config_path: str) -> pd.DataFrame:
    cfg = load(config_path or None)
    return pd.read_csv(REPO / cfg.data.processed)


@cache
def _augmented(config_path: str) -> pd.DataFrame:
    return A.augment(_table(config_path), N_ROT, True)


def _labels(df: pd.DataFrame, protocol: str, seed: int, fracs: tuple) -> np.ndarray:
    if protocol == "group":
        return splits.group_split(df, fracs, seed)
    return splits.row_split(df, fracs, seed)


def make_sets(spec: dict[str, Any], cfg: Cfg, config_path: str = "") -> dict[str, Any]:
    """Arrays for training, validation and each test geometry."""
    cols = list(FEATURE_SETS[spec.get("features", "base")])
    tgt = ["clx", "cly"]
    fr = tuple(cfg.splits.fractions)
    if spec["protocol"] == "r0":
        t = _table(config_path)
        r = t[(t.geom == "R") & ~((t.x == 0) & (t.y == 0))].reset_index(drop=True)
        lab = splits.count_split(len(r), int(cfg.e0.r0_n_test), spec["split_seed"])
        tr, te = r[lab == 0], r[lab == 2]
        if spec.get("val_is_test", True):
            va = te
        else:
            rng = np.random.default_rng(spec["split_seed"] + 1)
            m = rng.random(len(tr)) < fr[1] / (fr[0] + fr[1])
            tr, va = tr[~m], tr[m]
        return {
            "X": tr[cols].to_numpy(),
            "Y": tr[tgt].to_numpy(),
            "Xv": va[cols].to_numpy(),
            "Yv": va[tgt].to_numpy(),
            "test": {"R": (te[cols].to_numpy(), te[tgt].to_numpy())},
            "test_meta": {
                "R": te[["geom", "x", "y", "kappa", "Re_c", "AR"]].reset_index(drop=True)
            },
        }
    base = _table(config_path)
    aug = _augmented(config_path)
    seed = spec["split_seed"]
    # Labels are assigned per geometry so that each geometry is split 70/15/15.
    lab_aug = np.empty(len(aug), dtype=np.int8)
    lab_base = np.empty(len(base), dtype=np.int8)
    for k, g in enumerate(sorted(base.geom.unique())):
        mb = (base.geom == g).to_numpy()
        ma = (aug.geom == g).to_numpy()
        if spec["protocol"] == "row":
            lab_aug[ma] = _labels(aug[ma], "row", seed + k, fr)
            lab_base[mb] = -1  # not defined for the row protocol
        else:
            lb = splits.group_split(base[mb], fr, seed + k)
            lab_base[mb] = lb
            idmap = dict(zip(base.loc[mb, "point_id"], lb, strict=True))
            lab_aug[ma] = aug.loc[ma, "point_id"].map(idmap).to_numpy()
    in_train = aug.geom.isin(spec["train_geoms"]).to_numpy()
    rng = np.random.default_rng(spec["seed"] + 1000)
    aug_mode = spec.get("aug", "fixed")
    if spec["protocol"] == "row" or aug_mode == "fixed":
        tr_mask = in_train & (lab_aug == 0)
        tr_df = aug[tr_mask]
        if spec.get("bootstrap") or spec.get("train_fraction", 1.0) < 1.0:
            tr_df = _resample_points(tr_df, spec, rng)
    else:  # online or none: un-augmented training points
        mb = base.geom.isin(spec["train_geoms"]).to_numpy() & (lab_base == 0)
        tr_df = _resample_points(base[mb], spec, rng)
    va_df = aug[in_train & (lab_aug == 1)]
    if spec.get("aug") == "none" and spec["protocol"] == "group":
        mb = base.geom.isin(spec["train_geoms"]).to_numpy() & (lab_base == 1)
        va_df = base[mb]
    test, meta = {}, {}
    for g in spec["test_geoms"]:
        te = aug[(aug.geom == g).to_numpy() & (lab_aug == 2)]
        test[g] = (te[cols].to_numpy(), te[tgt].to_numpy())
        meta[g] = te[["geom", "point_id", "x", "y", "kappa", "Re_c", "AR", "aug_angle_deg"]]
        meta[g] = meta[g].assign(aug_reflect=te["aug_reflect"].to_numpy()).reset_index(drop=True)
    return {
        "X": tr_df[cols].to_numpy(),
        "Y": tr_df[tgt].to_numpy(),
        "Xv": va_df[cols].to_numpy(),
        "Yv": va_df[tgt].to_numpy(),
        "test": test,
        "test_meta": meta,
    }


def _resample_points(df: pd.DataFrame, spec: dict[str, Any], rng: np.random.Generator):
    """Bootstrap and/or subsample DNS points (all augmented copies move together)."""
    frac = spec.get("train_fraction", 1.0)
    ids = df["point_id"].unique()
    if frac < 1.0:
        sub = np.random.default_rng(spec.get("fraction_seed", 0)).permutation(ids)
        ids = sub[: max(1, round(frac * len(ids)))]
    if spec.get("bootstrap"):
        ids = rng.choice(ids, size=len(ids), replace=True)
    counts = pd.Series(ids).value_counts()
    sel = df[df.point_id.isin(counts.index)]
    reps = sel.point_id.map(counts).to_numpy()
    return sel.loc[sel.index.repeat(reps)]


def run_job(spec: dict[str, Any]) -> dict[str, Any]:
    """Train one model and return its metrics (and optionally predictions)."""
    config_path = spec.get("config", "")
    cfg = load(config_path or None)
    sets = make_sets(spec, cfg, config_path)
    tdict = dict(cfg.training.to_dict())
    tdict.update(spec.get("training", {}))
    tcfg = Cfg(tdict)
    loss = spec.get("loss", "mse")
    model = build_model(spec["kind"], sets["X"], list(cfg.model.hidden), loss)
    online = N_ROT if spec.get("aug") == "online" else 0
    res = train(
        model,
        sets["X"],
        sets["Y"],
        sets["Xv"],
        sets["Yv"],
        tcfg,
        loss,
        int(spec["seed"]),
        online_aug=online,
    )
    out: dict[str, Any] = {
        "name": spec["name"],
        "epochs": res.epochs,
        "best_epoch": res.best_epoch,
        "seconds": res.seconds,
        "n_train": len(sets["X"]),
        "metrics": {},
    }
    Pv = predict(res.model, sets["Xv"])
    out["val_metrics"] = metrics.summary(Pv[:, :2], sets["Yv"])
    out["val_loss_history"] = [h[1] for h in res.history]
    preds = {}
    for g, (Xt, Yt) in sets["test"].items():
        P = predict(res.model, Xt)
        out["metrics"][g] = metrics.summary(P[:, :2], Yt)
        if spec.get("return_pred"):
            preds[g] = P.astype(np.float32)
    if spec.get("return_pred"):
        out["pred"] = preds
    if spec.get("save_model"):
        p = REPO / spec["save_model"]
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": res.model.state_dict(), "spec": spec, "kind": spec["kind"]}, p)
    return out


def test_targets(spec: dict[str, Any]) -> dict[str, Any]:
    """Targets and metadata of the test sets of a spec (no training)."""
    config_path = spec.get("config", "")
    cfg = load(config_path or None)
    sets = make_sets(spec, cfg, config_path)
    return {g: (sets["test"][g][1], sets["test_meta"][g]) for g in sets["test"]}
