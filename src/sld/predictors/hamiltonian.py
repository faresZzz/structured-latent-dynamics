"""Separable Hamiltonian predictors integrated by an exactly symplectic leapfrog.

PROTOCOL.md section 29.1/29.2's ``ham`` and ``ham-D`` arms. No lift: the state
``h = (q, p)`` is the identity-represented state split in halves (oscillators:
``q`` = positions, ``p`` = velocities; pendulum: ``q = theta``, ``p = thetadot``).

``ham``:    ``H(q, p, u) = T(S^-1 p) + V(q, u)``, ``S = diag(exp(sigma))``,
            ``T`` and ``V`` two independent tanh MLPs (width = the budget knob),
            ``u`` fed to ``V`` only. One kick-drift-kick leapfrog step of size
            ``dt`` per call::

                p_half = p - dt/2 dV/dq(q, u)
                q'     = q + dt S^-1 gradT(S^-1 p_half)
                p'     = p_half - dt/2 dV/dq(q', u)

            Its Jacobian determinant is exactly 1 for every parameter, ``u``
            and ``dt``, and the step is time-reversible (``dt -> -dt``).
``ham-D``:  ``ham`` plus learned friction ``D = L L^T`` on ``p``, Strang-split:
            ``p <- exp(-dt D/2) p``, the leapfrog step, ``p <- exp(-dt D/2) p``.
            ``det = exp(-dt tr D)``, uniform over the state.

Gradients are taken with ``torch.autograd.grad(..., create_graph=True)``
during training and with ``grad_outputs=torch.ones_like(V)`` rather than
``V.sum()`` (MPS autograd bug, see FINDINGS/memory).
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from sld.predictors.base import PredictorModule, PredictorState


def _mlp(d_in: int, width: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(d_in, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 1)
    )


class HamiltonianPredictor(PredictorModule):
    """``ham`` (``friction=False``) and ``ham-D`` (``friction=True``).

    Args:
        d_h: state dimension, even (``q`` and ``p`` are its two halves).
        d_u: action dimension (enters ``V`` only).
        dt: the system's step size (a physical constant, no default).
        width: hidden width of ``T`` and ``V`` (the single budget knob).
        friction: add ``D = L L^T`` and the Strang splitting.
        l_init: diagonal initial value of ``L`` (friction only). NOT 0: at
            ``L = 0`` the gradient of ``D = L L^T`` is exactly 0, so ``L``
            could never leave 0. ``1e-3`` makes ``D = 1e-6 I`` (``ham`` to
            1e-6) while keeping a live gradient. ``L = 0`` is a legal setting
            (tests) and then ``ham-D`` equals ``ham`` exactly.
    """

    def __init__(
        self, d_h: int, d_u: int, dt: float, width: int = 32, friction: bool = False,
        l_init: float = 1e-3,
    ) -> None:
        super().__init__()
        if d_h < 2 or d_h % 2:
            raise ValueError(f"d_h must be even and >= 2 (q and p halves), got {d_h}")
        if not (isinstance(dt, (int, float)) and math.isfinite(dt) and dt > 0):
            raise ValueError(f"dt must be finite and > 0, got {dt!r}")
        self.d_h, self.d_u, self.n, self.dt, self.friction = d_h, d_u, d_h // 2, float(dt), friction
        self.T = _mlp(self.n, width)
        self.V = _mlp(self.n + d_u, width)
        self.sigma = nn.Parameter(torch.zeros(self.n))
        if friction:
            # lower-triangular L stored as its n(n+1)/2 free entries
            self.register_buffer("_tril", torch.tril_indices(self.n, self.n), persistent=False)
            L = torch.zeros(self.n, self.n)
            L.diagonal().fill_(l_init)
            self.L_entries = nn.Parameter(L[self._tril[0], self._tril[1]].clone())

    # -- building blocks (exposed so tests can swap T/V or build mutants) -----

    def _grad(self, net: nn.Module, x: Tensor, *rest: Tensor) -> Tensor:
        """``d net(x, rest) / dx`` summed over the (independent) batch."""
        outer = torch.is_grad_enabled()
        with torch.enable_grad():
            if not x.requires_grad:
                x = x.detach().requires_grad_(True)
            out = net(torch.cat([x, *rest], dim=-1))
            (g,) = torch.autograd.grad(out, x, grad_outputs=torch.ones_like(out), create_graph=outer)
        return g if outer else g.detach()

    def grad_T(self, p: Tensor) -> Tensor:
        """``dT/dp = S^-1 gradT(S^-1 p)`` (the velocity)."""
        s_inv = torch.exp(-self.sigma)
        return s_inv * self._grad(self.T, p * s_inv)

    def grad_V(self, q: Tensor, u: Tensor) -> Tensor:
        return self._grad(self.V, q, u)

    def friction_matrix(self) -> Tensor:
        L = torch.zeros(self.n, self.n, dtype=self.L_entries.dtype, device=self.L_entries.device)
        L[self._tril[0], self._tril[1]] = self.L_entries
        return L @ L.T

    def _damp(self, p: Tensor) -> Tensor:
        E = torch.linalg.matrix_exp(-0.5 * self.dt * self.friction_matrix())
        return p @ E.T

    def leapfrog(self, q: Tensor, p: Tensor, u: Tensor) -> tuple[Tensor, Tensor]:
        p_half = p - 0.5 * self.dt * self.grad_V(q, u)
        q_new = q + self.dt * self.grad_T(p_half)
        p_new = p_half - 0.5 * self.dt * self.grad_V(q_new, u)
        return q_new, p_new

    def step(
        self, h: Tensor, u: Tensor, state: PredictorState
    ) -> tuple[Tensor, PredictorState]:
        q, p = h[..., : self.n], h[..., self.n :]
        if self.friction:
            p = self._damp(p)
        q, p = self.leapfrog(q, p, u)
        if self.friction:
            p = self._damp(p)
        return torch.cat([q, p], dim=-1), state
