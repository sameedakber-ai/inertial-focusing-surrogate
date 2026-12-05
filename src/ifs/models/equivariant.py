"""Exactly rotation- and reflection-equivariant lift model (E2 fix 1).

Let g = (wx_n, wy_n) be the normalised velocity gradient and K the normalised
Hessian (wxx_n, wyy_n, wxy_n). The local frame is e1 = g / |g| and
e2 = e1 rotated by +90 degrees. In that frame the inputs are the invariants

    |g|,  K11 = e1' K e1,  K22 = e2' K e2,  K12 = e1' K e2,

plus Re_p and any scalar extra features. A network f maps them to the lift in
the local frame, (c1, c2), which is rotated back: C = c1 e1 + c2 e2.

Rotations: e1, e2 and C rotate together, the invariants are unchanged, so the
model is exactly rotation-equivariant. Reflections: a reflection maps the
frame (e1, e2) to (e1', -e2'), flips the sign of K12 and of c2. The output is
made exactly reflection-equivariant by symmetrisation,

    f_sym(x) = [f(x) + P f(P x)] / 2,

with P flipping the sign of K12 at the input and of c2 at the output. On a
symmetry line (K12 = 0) this gives c2 = 0 exactly. At |g| = 0 (channel
centre) the frame is undefined; e1 falls back to the x-axis.
"""

from __future__ import annotations

import torch
from torch import nn

from ifs.models.mlp import MLP

EPS_G = 1e-12


def local_frame(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Frame and invariants from raw base features (n, 6) = Re_p, wx, wy, wxx, wyy, wxy.

    Returns:
        e1: (n, 2) unit vectors; inv: (n, 5) = Re_p, |g|, K11, K22, K12; gnorm: (n,).
    """
    re, gx, gy, kxx, kyy, kxy = x.unbind(-1)
    gn = torch.sqrt(gx * gx + gy * gy)
    safe = gn > EPS_G
    ex = torch.where(safe, gx / torch.where(safe, gn, torch.ones_like(gn)), torch.ones_like(gn))
    ey = torch.where(safe, gy / torch.where(safe, gn, torch.ones_like(gn)), torch.zeros_like(gn))
    # e2 = (-ey, ex)
    k11 = ex * ex * kxx + 2 * ex * ey * kxy + ey * ey * kyy
    k22 = ey * ey * kxx - 2 * ex * ey * kxy + ex * ex * kyy
    k12 = -ex * ey * kxx + (ex * ex - ey * ey) * kxy + ex * ey * kyy
    inv = torch.stack([re, gn, k11, k22, k12], -1)
    return torch.stack([ex, ey], -1), inv, gn


class EquivariantLift(nn.Module):
    """Wraps an MLP on frame invariants; input = raw features, output = C in the lab frame.

    Args:
        hidden: hidden-layer widths.
        n_extra: number of scalar extra features appended after the 6 base features.
        lo, rng: (5 + n_extra,) min-max scaling of the invariants (training set).
    """

    K12_INDEX = 4

    def __init__(
        self,
        hidden: list[int],
        n_extra: int,
        lo: torch.Tensor,
        rng: torch.Tensor,
    ) -> None:
        super().__init__()
        self.n_extra = n_extra
        self.net = MLP(5 + n_extra, hidden, 2)
        self.register_buffer("lo", lo.clone().float())
        self.register_buffer("rng", rng.clone().float())

    @staticmethod
    def invariants(x: torch.Tensor) -> torch.Tensor:
        """(n, 5 + n_extra) invariants for raw features x (n, 6 + n_extra)."""
        _, inv, _ = local_frame(x[:, :6])
        return torch.cat([inv, x[:, 6:]], -1)

    def _f(self, inv: torch.Tensor) -> torch.Tensor:
        return self.net((inv - self.lo) / self.rng)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1, inv, _ = local_frame(x[:, :6])
        inv = torch.cat([inv, x[:, 6:]], -1)
        flip = torch.ones(inv.shape[-1], dtype=inv.dtype, device=inv.device)
        flip[self.K12_INDEX] = -1.0
        out_a = self._f(inv)
        out_b = self._f(inv * flip)
        # P on the output: c2 -> -c2
        c1 = 0.5 * (out_a[:, 0] + out_b[:, 0])
        c2 = 0.5 * (out_a[:, 1] - out_b[:, 1])
        ex, ey = e1[:, 0], e1[:, 1]
        cx = c1 * ex - c2 * ey
        cy = c1 * ey + c2 * ex
        return torch.stack([cx, cy], -1)
