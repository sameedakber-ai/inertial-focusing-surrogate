"""Heteroscedastic variant (E1): the Ward-Bond MLP with four outputs, the mean
and the log-variance of each lift component, trained on the Gaussian negative
log-likelihood (Nix and Weigend 1994; Lakshminarayanan et al. 2017)

    NLL = sum_i [ log sigma_i^2 / 2 + (C_i - mu_i)^2 / (2 sigma_i^2) ],  i in {x, y}.

The log-variance is clipped to [nll_logvar_min, nll_logvar_max] for stability.
The model itself is ``ifs.training.ScaledMLP`` with four outputs; the loss is
``ifs.training.loss_fn(\"nll\", ...)``; ensembles combine members with
``ifs.models.ensemble.combine``.
"""

from __future__ import annotations

import torch


def gaussian_nll(mu: torch.Tensor, logvar: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Mean over points of the per-component Gaussian NLL summed over components."""
    return (0.5 * (logvar + (y - mu) ** 2 / logvar.exp())).sum(1).mean()
