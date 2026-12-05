"""Training loop shared by all models.

Defaults follow the released Ward-Bond et al. code (github.com/jwardbond/MF-lift,
src/model.py and src/train.py): batch size 32, Adam with learning rate 1e-3,
ReduceLROnPlateau on the validation loss (factor 0.5, patience 20, minimum
1e-6), at most 300 epochs, early stopping with patience 30, and the weights of
the best validation epoch are kept. Their paper text names Nesterov SGD; the
released code uses Adam. See docs/DECISIONS.md.

Models take raw (unscaled) features; scaling lives inside the model.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from ifs.config import Cfg
from ifs.models.equivariant import EquivariantLift
from ifs.models.hetero import gaussian_nll
from ifs.models.mlp import MLP


class ScaledMLP(nn.Module):
    """Min-max scaling followed by the MLP. Output: (n, n_out)."""

    def __init__(self, hidden: list[int], lo: np.ndarray, rng: np.ndarray, n_out: int) -> None:
        super().__init__()
        self.net = MLP(len(lo), hidden, n_out)
        self.register_buffer("lo", torch.as_tensor(lo, dtype=torch.float32))
        self.register_buffer("rng", torch.as_tensor(rng, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net((x - self.lo) / self.rng)


def build_model(kind: str, X_train: np.ndarray, hidden: list[int], loss: str) -> nn.Module:
    """Create a model whose input scaling is fitted on ``X_train`` (n, d) raw features.

    Args:
        kind: "mlp" (Ward-Bond baseline) or "equivariant".
        loss: "mse", "logmag" or "nll" (nll adds two log-variance outputs; mlp only).
    """
    if kind == "mlp":
        lo = X_train.min(0)
        rng = X_train.max(0) - lo
        rng = np.where(rng > 0, rng, 1.0)
        return ScaledMLP(hidden, lo, rng, 4 if loss == "nll" else 2)
    if kind == "equivariant":
        if loss == "nll":
            raise ValueError("the heteroscedastic head is implemented for the mlp model only")
        Xt = torch.as_tensor(X_train, dtype=torch.float64)
        inv = EquivariantLift.invariants(Xt).numpy()
        lo = inv.min(0)
        rng = inv.max(0) - lo
        rng = np.where(rng > 0, rng, 1.0)
        return EquivariantLift(
            hidden, X_train.shape[1] - 6, torch.as_tensor(lo), torch.as_tensor(rng)
        )
    raise ValueError(kind)


def loss_fn(name: str, out: torch.Tensor, y: torch.Tensor, cfg: Cfg) -> torch.Tensor:
    """Batch loss.

    - mse: mean over points of |C_hat - C|^2 (eqn 9 of Ward-Bond et al.).
    - nll: Gaussian negative log-likelihood per component, out = (mean, log var).
    - logmag: (1 - cos angle) + lambda (log(|C_hat| + eps) - log(|C| + eps))^2, a
      direction plus log-magnitude loss that weighs relative errors equally at
      all |C| (E2 fix 3).
    """
    if name == "mse":
        return ((out[:, :2] - y) ** 2).sum(1).mean()
    if name == "nll":
        lv = out[:, 2:4].clamp(cfg.nll_logvar_min, cfg.nll_logvar_max)
        return gaussian_nll(out[:, :2], lv, y)
    if name == "logmag":
        eps = cfg.logmag_eps
        pn = torch.sqrt((out[:, :2] ** 2).sum(1) + eps**2)
        tn = torch.sqrt((y**2).sum(1) + eps**2)
        cos = (out[:, :2] * y).sum(1) / (pn * tn)
        return ((1 - cos) + cfg.logmag_lambda * (pn.log() - tn.log()) ** 2).mean()
    raise ValueError(name)


@dataclass
class TrainResult:
    model: nn.Module
    epochs: int
    best_epoch: int
    seconds: float
    history: list[tuple[float, float]] = field(default_factory=list)


def random_transform(
    x: torch.Tensor, y: torch.Tensor, n_rot: int, gen: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply one random element of the augmentation group (n_rot rotations times
    {identity, reflection about x}) to each row; see ``ifs.data.augment``."""
    n = len(x)
    k = torch.randint(0, n_rot, (n,), generator=gen)
    refl = torch.randint(0, 2, (n,), generator=gen).bool()
    t = 2 * math.pi * k.float() / n_rot
    c, s = torch.cos(t), torch.sin(t)
    sg = torch.where(refl, -1.0, 1.0)
    gx, gy = x[:, 1], x[:, 2] * sg
    kxx, kyy, kxy = x[:, 3], x[:, 4], x[:, 5] * sg
    cx, cy = y[:, 0], y[:, 1] * sg
    gx2, gy2 = c * gx - s * gy, s * gx + c * gy
    cx2, cy2 = c * cx - s * cy, s * cx + c * cy
    kxx2 = c * c * kxx - 2 * c * s * kxy + s * s * kyy
    kyy2 = s * s * kxx + 2 * c * s * kxy + c * c * kyy
    kxy2 = c * s * (kxx - kyy) + (c * c - s * s) * kxy
    x2 = torch.cat([x[:, :1], torch.stack([gx2, gy2, kxx2, kyy2, kxy2], -1), x[:, 6:]], -1)
    return x2, torch.stack([cx2, cy2], -1)


def train(
    model: nn.Module,
    X: np.ndarray,
    Y: np.ndarray,
    Xv: np.ndarray,
    Yv: np.ndarray,
    tcfg: Cfg,
    loss: str,
    seed: int,
    max_epochs: int | None = None,
    online_aug: int = 0,
) -> TrainResult:
    """Minibatch training with early stopping on the validation loss.

    Args:
        X, Y: (n, d) raw features and (n, 2) targets for training.
        Xv, Yv: validation set used for early stopping and the LR schedule.
        tcfg: training config (batch_size, lr, optimizer, ...).
        loss: loss name for :func:`loss_fn`.
        online_aug: if > 0, every batch row gets a random element of the group of
            ``online_aug`` rotations times {identity, reflection} (stochastic form
            of the 36-fold augmentation; one epoch is one pass over the
            un-augmented points).
    """
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    Xt = torch.as_tensor(X, dtype=torch.float32)
    Yt = torch.as_tensor(Y, dtype=torch.float32)
    Xvt = torch.as_tensor(Xv, dtype=torch.float32)
    Yvt = torch.as_tensor(Yv, dtype=torch.float32)
    if tcfg.optimizer == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=tcfg.lr)
    elif tcfg.optimizer == "nesterov":
        opt = torch.optim.SGD(model.parameters(), lr=tcfg.lr_sgd, momentum=0.9, nesterov=True)
    else:
        raise ValueError(tcfg.optimizer)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=tcfg.lr_factor, patience=tcfg.lr_patience, min_lr=tcfg.lr_min
    )
    bs = int(tcfg.batch_size)
    n = len(Xt)
    n_epochs = int(max_epochs or tcfg.max_epochs)
    best, best_state, best_epoch, wait = math.inf, None, 0, 0
    hist = []
    t0 = time.perf_counter()
    for ep in range(n_epochs):
        model.train()
        perm = torch.randperm(n, generator=g)
        tot = 0.0
        for s in range(0, n, bs):
            idx = perm[s : s + bs]
            xb, yb = Xt[idx], Yt[idx]
            if online_aug:
                xb, yb = random_transform(xb, yb, online_aug, g)
            opt.zero_grad(set_to_none=True)
            lval = loss_fn(loss, model(xb), yb, tcfg)
            lval.backward()
            opt.step()
            tot += float(lval.detach()) * len(idx)
        model.eval()
        with torch.no_grad():
            vl = float(loss_fn(loss, model(Xvt), Yvt, tcfg))
        hist.append((tot / n, vl))
        sched.step(vl)
        if vl < best:
            best, best_epoch, wait = vl, ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= tcfg.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return TrainResult(model, len(hist), best_epoch, time.perf_counter() - t0, hist)


def predict(model: nn.Module, X: np.ndarray, chunk: int = 200_000) -> np.ndarray:
    """Raw model outputs for (n, d) inputs as a float64 array."""
    model.eval()
    outs = []
    with torch.no_grad():
        for s in range(0, len(X), chunk):
            outs.append(model(torch.as_tensor(X[s : s + chunk], dtype=torch.float32)).numpy())
    return np.concatenate(outs).astype(float)
