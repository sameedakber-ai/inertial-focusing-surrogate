"""Shared helpers for the experiment drivers: paths, JSON, data access, and a
small process pool for training many single-threaded models in parallel."""

from __future__ import annotations

import json
import logging
import math
import os
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ifs.config import REPO, Cfg

log = logging.getLogger(__name__)

RESULTS = REPO / "results"


def out_dir(name: str) -> Path:
    p = RESULTS / name
    p.mkdir(parents=True, exist_ok=True)
    return p


def _clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(obj), indent=2, allow_nan=False) + "\n")


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text())


def dataset(cfg: Cfg) -> pd.DataFrame:
    """Processed un-augmented table (built by ``ifs data``)."""
    p = REPO / cfg.data.processed
    if not p.exists():
        raise FileNotFoundError(f"{p} missing; run `make data` first")
    return pd.read_csv(p)


def single_thread() -> None:
    """Limit BLAS and torch to one thread in this process."""
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    threadpool_limits(1)


def _init_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    single_thread()


def run_parallel(fn: Callable[[Any], Any], jobs: Iterable[Any], n_workers: int) -> list[Any]:
    """Map ``fn`` over ``jobs`` with ``n_workers`` single-threaded processes (order kept)."""
    jobs = list(jobs)
    if n_workers <= 1 or len(jobs) <= 1:
        single_thread()
        return [fn(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex:
        return list(ex.map(fn, jobs))
