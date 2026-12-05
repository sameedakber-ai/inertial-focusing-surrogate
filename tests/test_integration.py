"""End-to-end on synthetic data (no download): features from the duct solver,
a synthetic equivariant lift law, training of both model kinds through the job
runner, an ensemble, focusing positions and one BO step. Runs in well under
3 minutes on one CPU thread."""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from ifs import focusing as foc
from ifs.config import DEFAULT_CONFIG, load
from ifs.data import features as F
from ifs.data import loader
from ifs.design import bo
from ifs.experiments import jobs
from ifs.flow import duct_solver
from ifs.models.ensemble import Ensemble, load_members


def synthetic_lift(X: np.ndarray) -> np.ndarray:
    """C = 0.02 g + 0.01 K g with g, K the normalised gradient and Hessian (equivariant)."""
    g = X[:, 1:3]
    K = np.stack([np.stack([X[:, 3], X[:, 5]], -1), np.stack([X[:, 5], X[:, 4]], -1)], -2)
    return 0.02 * g + 0.01 * np.einsum("nij,nj->ni", K, g)


def make_dataset(path: Path, H: float, rho: float, mu: float) -> None:
    rng = np.random.default_rng(0)
    rows = []
    for geom in ("R", "T", "S"):
        poly = loader.cross_section(geom, H)
        flow = duct_solver.solve(poly, 50).set_max_velocity(2.0)
        xmin, xmax, ymin, ymax = poly.bbox
        p = np.column_stack([rng.uniform(xmin, xmax, 3000), rng.uniform(ymin, ymax, 3000)])
        p = p[poly.contains(p)]
        a = rng.choice([0.1, 0.2], len(p)) * H
        keep = poly.wall_distance(p) > a
        p, a = p[keep][:120], a[keep][:120]
        X = F.base_features(flow, p, a, rho, mu)
        Xh = F.hydraulic_features(flow, p, a, rho, mu)
        C = synthetic_lift(X)
        d = pd.DataFrame(X, columns=list(F.BASE))
        for i, n in enumerate(F.EXTRA_HYD + F.EXTRA_WALL):
            d[n] = Xh[:, i]
        d["clx"], d["cly"] = C[:, 0], C[:, 1]
        d["geom"], d["AR"], d["Re_c"], d["kappa"] = geom, 1.0, 100.0, a / H
        d["x"], d["y"] = p[:, 0], p[:, 1]
        d["point_id"] = [f"{geom}{i}" for i in range(len(d))]
        rows.append(d)
    pd.concat(rows).to_csv(path, index=False)


def test_end_to_end(tmp_path):
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    cfg_d = yaml.safe_load(DEFAULT_CONFIG.read_text())
    data = tmp_path / "synthetic.csv"
    cfg_d["data"]["processed"] = str(data)
    cfgp = tmp_path / "cfg.yaml"
    cfgp.write_text(yaml.safe_dump(cfg_d))
    cfg = load(cfgp)
    make_dataset(data, cfg.physics.H, cfg.physics.rho, cfg.physics.mu)

    base = {
        "config": str(cfgp),
        "protocol": "group",
        "train_geoms": ["R", "T"],
        "test_geoms": ["R", "T", "S"],
        "split_seed": 0,
        "loss": "mse",
        "features": "base",
        "training": {"max_epochs": 60, "batch_size": 64, "patience": 60},
    }
    paths = []
    for k in range(2):
        p = tmp_path / f"m{k}.pt"
        r = jobs.run_job(
            {
                **base,
                "name": f"eq{k}",
                "kind": "equivariant",
                "aug": "none",
                "seed": k,
                "bootstrap": True,
                "save_model": str(p),
            }
        )
        paths.append(p)
        assert r["metrics"]["S"]["n"] > 0
    rb = jobs.run_job(
        {
            **base,
            "name": "b",
            "kind": "mlp",
            "aug": "online",
            "seed": 0,
            "training": {"max_epochs": 5, "batch_size": 64},
        }
    )
    assert np.isfinite(rb["metrics"]["R"]["mse"])
    # the synthetic law is learnable: the equivariant model gets the direction roughly right
    assert r["metrics"]["R"]["angle50"] < 20.0

    ens = Ensemble(load_members(paths))
    flow = duct_solver.solve(loader.cross_section("R", cfg.physics.H), 60).set_max_velocity(2.0)
    case = foc.FlowCase(flow, 0.2 * cfg.physics.H, cfg.physics.rho, cfg.physics.mu)
    res = foc.focusing(case, ens, len(ens), 24, 0.5, 0.15 * cfg.physics.H)
    assert res.force_members.shape[0] == 2

    out = bo.maximise(lambda u: (float(-((u[0] - 0.5) ** 2)), {}), 1, 3, 3, 0)
    assert len(out.y) == 6
    assert time.perf_counter() - t0 < 180
