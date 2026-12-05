"""Build the processed dataset: Su DNS lift + duct-solver features.

For each cross-section (and each rectangle aspect ratio) the duct flow is
solved once; features at all particle positions follow from the scaled
solution, since only Re_p depends on the velocity scale U_m.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ifs.config import Cfg
from ifs.data import features as F
from ifs.data import loader
from ifs.flow import duct_solver

log = logging.getLogger(__name__)


def build(cfg: Cfg, raw_dir: Path) -> pd.DataFrame:
    """Return the full processed table (all geometries, un-augmented)."""
    ph = cfg.physics
    parts = []
    for geom in cfg.data.geometries:
        df = loader.load_su(raw_dir, geom, ph.H, ph.rho, ph.mu)
        for AR in sorted(df["AR"].unique()):
            sel = df["AR"] == AR
            d = df[sel].copy()
            poly = loader.cross_section(geom, ph.H, AR)
            n_cells = int(round(cfg.flow.cells_per_H * max(1.0, AR) * (2 if geom == "S" else 1)))
            flow = duct_solver.solve(poly, n_cells)
            wmax = flow.max_scaled()[0]
            pts = d[["x", "y"]].to_numpy()
            inside = poly.contains(pts)
            if not inside.all():
                raise ValueError(f"{(~inside).sum()} {geom} points outside the cross-section")
            dwall = poly.wall_distance(pts)
            if (dwall < d["a"].to_numpy() / 2 * (1 - 1e-9)).any():
                log.warning("%s AR=%g: some particles overlap the wall", geom, AR)
            rows = []
            for Um, idx in d.groupby("U_m").groups.items():
                flow.scale = Um / wmax
                dd = d.loc[idx]
                p = dd[["x", "y"]].to_numpy()
                a = dd["a"].to_numpy()
                X = F.base_features(flow, p, a, ph.rho, ph.mu)
                Xh = F.hydraulic_features(flow, p, a, ph.rho, ph.mu)
                dd = F.add_columns(dd, X, F.BASE)
                dd = F.add_columns(dd, Xh, F.EXTRA_HYD + F.EXTRA_WALL)
                w = flow.eval(p)["w"]
                dd["w"] = w
                cl = loader.convert_lift(
                    dd[["cl_su_x", "cl_su_y"]].to_numpy(), a, dd["U_m"].to_numpy(), w, ph.H
                )
                dd["clx"], dd["cly"] = cl[:, 0], cl[:, 1]
                rows.append(dd)
            parts.append(pd.concat(rows).sort_index())
            log.info("%s AR=%g: %d points, grid h=%.3g um", geom, AR, sel.sum(), flow.h * 1e6)
    out = pd.concat(parts, ignore_index=True)
    out["cl_mag"] = np.hypot(out["clx"], out["cly"])
    return out
