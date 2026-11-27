"""Linear symplectic reference (PROTOCOL.md 29.3 item 4).

Model ``x_{t+1} = M x_t + b u_t`` with ``M = exp(J S)``, ``S`` symmetric,
``J = [[0, I], [-I, 0]]`` (state ordered ``(q, p)``). ``J S`` is a Hamiltonian
matrix, so ``M^T J M = J`` holds for every ``S`` (one exponential suffices: at
the step ``dt`` the true map is close to the identity). A reference curve, not a
proven floor.
"""

from __future__ import annotations

import numpy as np
import torch


def poisson_J(n_dof: int) -> torch.Tensor:
    eye, Z = torch.eye(n_dof, dtype=torch.float64), torch.zeros(n_dof, n_dof, dtype=torch.float64)
    return torch.cat([torch.cat([Z, eye], 1), torch.cat([-eye, Z], 1)], 0)


def symplectic_M(G: torch.Tensor) -> torch.Tensor:
    """``exp(J (G + G^T)/2)`` for any square ``G``."""
    J = poisson_J(G.shape[0] // 2)
    return torch.linalg.matrix_exp(J @ (G + G.T) / 2)


def rollout(M, b, x0, u):
    """``x0``: (B, d); ``u``: (B, K, 1). Returns (B, K, d), steps 1..K."""
    xs, x = [], x0
    for k in range(u.shape[1]):
        x = x @ M.T + u[:, k] @ b.T
        xs.append(x)
    return torch.stack(xs, dim=1)


def fit(x, u, sigma, steps: int = 3000, lr: float = 1e-2):
    """Fit ``(G, b)`` by Adam on the free-rollout error (``sigma``-normalised)
    over whole training episodes, from a one-step least-squares start projected
    onto the symplectic family. ``x``: (N, T+1, d), ``u``: (N, T, 1). Returns ``(M, b)``."""
    x = torch.as_tensor(x, dtype=torch.float64)
    u = torch.as_tensor(u, dtype=torch.float64)
    sig = torch.as_tensor(sigma, dtype=torch.float64)
    d = x.shape[-1]
    X = torch.cat([x[:, :-1].reshape(-1, d), u.reshape(-1, 1)], 1)
    coef = torch.linalg.lstsq(X, x[:, 1:].reshape(-1, d)).solution.T  # (d, d+1)
    H = torch.as_tensor(np.real(_logm(coef[:, :d].numpy())))
    J = poisson_J(d // 2)
    G = torch.nn.Parameter(-J @ H)  # symmetrised inside symplectic_M
    b = torch.nn.Parameter(coef[:, d:].clone())
    opt = torch.optim.Adam([G, b], lr=lr)
    target = x[:, 1:] / sig
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.mean((rollout(symplectic_M(G), b, x[:, 0], u) / sig - target) ** 2)
        loss.backward()
        opt.step()
    return symplectic_M(G).detach(), b.detach()


def _logm(M: np.ndarray) -> np.ndarray:
    lam, V = np.linalg.eig(M)
    return V @ np.diag(np.log(lam.astype(complex))) @ np.linalg.inv(V)
