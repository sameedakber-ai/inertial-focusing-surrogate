"""Deep ensembles (Lakshminarayanan, Pritzel and Blundell 2017).

Members differ in initialisation seed and in a bootstrap resample of the
training DNS points. For mean-only members the predictive mean is the average
of member predictions and the predictive variance per component is the
variance across members (epistemic only). For heteroscedastic members (each
predicts a mean and a log-variance per component, trained on the Gaussian
negative log-likelihood) the predictive distribution is the moment-matched
mixture: variance = mean of member variances + variance of member means.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ifs.training import ScaledMLP, build_model


def combine(preds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Predictive mean and standard deviation from member outputs.

    Args:
        preds: (M, n, 2) member means, or (M, n, 4) means and log-variances.

    Returns:
        mean (n, 2), sd (n, 2).
    """
    mu = preds[..., :2]
    mean = mu.mean(0)
    var = mu.var(0, ddof=0)
    if preds.shape[-1] == 4:
        var = var + np.exp(preds[..., 2:4]).mean(0)
    return mean, np.sqrt(var)


def load_members(paths: list[Path]) -> list[torch.nn.Module]:
    """Rebuild saved members (state dict holds the input scaling)."""
    out = []
    for p in paths:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        sd = ck["state_dict"]
        kind, spec = ck["kind"], ck["spec"]
        n_in = sd["lo"].numel() if kind == "mlp" else None
        if kind == "mlp":
            hidden = [sd[f"net.stack.{i}.weight"].shape[0] for i in (0, 2, 4)]
            n_out = sd["net.stack.6.weight"].shape[0]
            m = ScaledMLP(hidden, np.zeros(n_in), np.ones(n_in), n_out)
        else:
            hidden = [sd[f"net.stack.{i}.weight"].shape[0] for i in (0, 2, 4)]
            n_feat = sd["net.stack.0.weight"].shape[1] + 1  # invariants are 5 for 6 base features
            dummy = np.zeros((2, n_feat))
            dummy[:, 1] = [1.0, 2.0]
            m = build_model("equivariant", dummy, hidden, spec.get("loss", "mse"))
        m.load_state_dict(sd)
        m.eval()
        out.append(m)
    return out


class Ensemble:
    """Callable returning (M, m, 2) lift predictions for raw features (m, d)."""

    def __init__(self, members: list[torch.nn.Module]) -> None:
        self.members = members

    def __len__(self) -> int:
        return len(self.members)

    def __call__(self, X: np.ndarray) -> np.ndarray:
        xt = torch.as_tensor(np.asarray(X, dtype=np.float32))
        with torch.no_grad():
            return np.stack([m(xt).numpy()[:, :2] for m in self.members]).astype(float)
