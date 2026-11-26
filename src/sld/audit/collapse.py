"""Collapse measures of a free rollout (PROTOCOL.md section 29.3, items 1-3).

Pure functions on already-computed rollouts. ``pred`` and ``true`` are
``(B, H, d)`` arrays in TRUE-state coordinates (index ``k-1`` is step ``k``,
the convention of ``normalized_state_error``); ``sigma`` is the frozen
``sigma_train``. Every ratio is "rollout over truth": 1 = right, < 1 contracts,
> 1 drifts (LeHami App. D.4.2, taken on true states because the representation
is the identity).

``e_h`` is NOT re-implemented here: it is ``audit.rollout.normalized_state_error``.

The Jacobian volume uses the K-step map ``x_0 -> x_K`` under the episode's own
actions. ``|det J|`` is invariant under the same diagonal rescaling applied to
both sides (``D^-1 J D`` has the determinant of ``J``), so it is the same in
raw and in ``sigma``-normalised coordinates and no ``sigma`` enters it.
"""

from __future__ import annotations

import numpy as np
import torch

from sld.audit.rollout import normalized_state_error


def e_h_at(pred, true, sigma, horizons) -> dict[int, float]:
    """``e_h(K)`` for each K in ``horizons`` (12.1's definition, unchanged)."""
    curve = normalized_state_error(pred, true, sigma)
    return {int(K): float(curve[K - 1]) for K in horizons}


def _cloud(x_K, sigma) -> np.ndarray:
    return np.asarray(x_K, dtype=np.float64) / np.asarray(sigma, dtype=np.float64)


def distance_ratio(pred_K, true_K, sigma) -> float:
    """Median over all pairs of episodes of ``||x^_a - x^_b|| / ||x_a - x_b||``."""
    p, t = _cloud(pred_K, sigma), _cloud(true_K, sigma)
    a, b = np.triu_indices(len(t), k=1)
    d_true = np.linalg.norm(t[a] - t[b], axis=1)
    d_pred = np.linalg.norm(p[a] - p[b], axis=1)
    return float(np.median(d_pred / d_true))


def spread(x_K, sigma) -> float:
    """RMS distance of the cloud to its mean."""
    c = _cloud(x_K, sigma)
    return float(np.sqrt(np.mean(np.sum((c - c.mean(axis=0)) ** 2, axis=1))))


def effective_rank(x_K, sigma) -> float:
    """``(sum s)^2 / sum s^2`` over the singular values of the centred cloud.
    A cloud collapsed to one point (all ``s = 0``) has rank 0 by convention."""
    c = _cloud(x_K, sigma)
    s = np.linalg.svd(c - c.mean(axis=0), compute_uv=False)
    den = float(np.sum(s**2))
    return float(np.sum(s) ** 2 / den) if den > 0.0 else 0.0


def spread_ratio(pred_K, true_K, sigma) -> float:
    return spread(pred_K, sigma) / spread(true_K, sigma)


def rank_ratio(pred_K, true_K, sigma) -> float:
    return effective_rank(pred_K, sigma) / effective_rank(true_K, sigma)


def true_energy(system, x) -> np.ndarray:
    """29.3 item 3's energies, per unit mass (oscillators) / per unit ``m L^2``
    (pendulum). Oscillators: ``p.p/2 + q.Kq/2`` with ``K`` the stiffness matrix
    (unit masses required); pendulum: ``thetadot^2/2 + omega0^2 (1 - cos theta)``."""
    x = np.asarray(x, dtype=np.float64)
    if hasattr(system, "k_c"):
        if system.m1 != 1.0 or system.m2 != 1.0:
            raise ValueError("oscillator energy assumes unit masses (p = qdot)")
        K = np.array(
            [[system.k1 + system.k_c, -system.k_c], [-system.k_c, system.k2 + system.k_c]]
        )
        q, p = x[..., :2], x[..., 2:]
        return 0.5 * np.sum(p * p, axis=-1) + 0.5 * np.einsum("...i,ij,...j->...", q, K, q)
    return 0.5 * x[..., 1] ** 2 + system.omega0**2 * (1.0 - np.cos(x[..., 0]))


def energy_drift(pred_K, true_K, system) -> float:
    """``mean |E(x^_K) - E(x_K)| / mean E(x_K)`` over episodes."""
    e_true = true_energy(system, true_K)
    return float(np.mean(np.abs(true_energy(system, pred_K) - e_true)) / np.mean(e_true))


def true_jacobians(system, x0, u, dt, horizons, eps: float = 1e-6) -> dict[int, np.ndarray]:
    """``J_true,K = d x_K / d x_0`` by central finite differences on the
    simulator, per episode under its own actions. ``x0``: ``(B, d)``; ``u``:
    ``(B, >=K, d_u)`` (action ``k`` drives step ``k+1``). Returns ``{K: (B, d, d)}``."""
    x0 = np.asarray(x0, dtype=np.float64)
    K_max = max(horizons)
    B, d = x0.shape
    J = np.empty((B, K_max, d, d))
    for b in range(B):
        for j in range(d):
            e = np.zeros(d)
            e[j] = eps
            plus = system.integrate(x0[b] + e, u[b, :K_max], dt)[1:]
            minus = system.integrate(x0[b] - e, u[b, :K_max], dt)[1:]
            J[b, :, :, j] = (plus - minus) / (2.0 * eps)
    return {int(K): J[:, K - 1] for K in horizons}


def model_jacobians(rollout_fn, x0, u, horizons) -> dict[int, np.ndarray]:
    """``J_model,K`` by autograd through the model's free rollout.
    ``rollout_fn(x0 (B, d), u (K, B, d_u)) -> (K, B, d)`` float64 torch, the
    whole x-space map (encoder, lift, rollout, project, readout). Episodes are
    independent, so one backward per (K, output coordinate) gives every
    episode's row at once. Returns ``{K: (B, d, d)}``."""
    x0 = torch.as_tensor(np.asarray(x0), dtype=torch.float64).clone().requires_grad_(True)
    u_t = torch.as_tensor(np.asarray(u), dtype=torch.float64)  # (B, T, d_u)
    K_max = max(horizons)
    out = rollout_fn(x0, u_t[:, :K_max].transpose(0, 1).contiguous())  # (K_max, B, d)
    d = out.shape[-1]
    res = {}
    for K in horizons:
        rows = [
            torch.autograd.grad(out[K - 1, :, i].sum(), x0, retain_graph=True)[0]
            for i in range(d)
        ]
        res[int(K)] = torch.stack(rows, dim=1).detach().numpy()  # (B, d_out, d_in)
    return res


def volume_ratio(J_model, J_true) -> float:
    """Median over episodes of ``|det J_model|^(1/n) / |det J_true|^(1/n)``."""
    n = J_true.shape[-1]
    lm = np.linalg.slogdet(J_model)[1] / n
    lt = np.linalg.slogdet(J_true)[1] / n
    return float(np.median(np.exp(lm - lt)))


def collapse_measures(pred, true, sigma, horizons, system, J_model, J_true):
    out = {}
    e = e_h_at(pred, true, sigma, horizons)
    for K in horizons:
        p, t = pred[:, K - 1], true[:, K - 1]
        out[K] = {
            "e_h": e[K],
            "distance": distance_ratio(p, t, sigma),
            "jacobian": volume_ratio(J_model[K], J_true[K]),
            "spread": spread_ratio(p, t, sigma),
            "rank": rank_ratio(p, t, sigma),
            "drift": energy_drift(p, t, system),
        }
    return out
