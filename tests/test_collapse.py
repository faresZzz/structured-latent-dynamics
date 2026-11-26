"""Collapse measures (PROTOCOL 29.3), REGLES 7.1 two checks.

Positive: the truth as the rollout reads 1 / 0; finite-difference J_true matches
the closed-form ``exp(A K dt)``; the symplectic parametrisation satisfies
``M^T J M = J``. Negative: a contracting mutant, a merging mutant, a wrong-sign A
and an unconstrained M must each FAIL the same checks.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from sld.audit import collapse as C
from sld.audit.rollout import fit_train_state_scale
from sld.audit.symplectic_reference import poisson_J, symplectic_M
from sld.data.generate import build_dataset
from sld.data.regimes import OURegime
from sld.systems.coupled_oscillators import CoupledOscillators
from sld.systems.damped_pendulum import DampedPendulum

DT, K, HS = 0.05, 30, (10, 30)


@pytest.fixture(scope="module")
def world():
    sysm = CoupledOscillators()
    d = build_dataset(sysm, OURegime(), None, 12, K + 5, DT, 3, split_fractions=(1.0, 0.0, 0.0))["train"]
    x0, u = d["z_true"][:, 1], d["u"][:, 1:]
    return {
        "sys": sysm, "x0": x0, "u": u, "true": d["z_true"][:, 2 : 2 + K],
        "sigma": fit_train_state_scale(d["z_true"]), "J": C.true_jacobians(sysm, x0, u, DT, HS),
    }


def torch_truth(sysm, scale=1.0):
    """The simulator's own RK4 in torch (linear system) -- a model equal to the truth."""
    A = torch.as_tensor(sysm.A_mat)
    B = torch.as_tensor(sysm.B_mat)

    def fn(x, u):
        f = lambda s, a: s @ A.T + a @ B.T  # noqa: E731
        out = []
        for a in u:
            k1 = f(x, a); k2 = f(x + 0.5 * DT * k1, a); k3 = f(x + 0.5 * DT * k2, a); k4 = f(x + DT * k3, a)  # noqa: E702
            x = x + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            out.append(scale * x)
        return torch.stack(out)

    return fn


def measure(w, pred, J_model):
    return C.collapse_measures(pred, w["true"], w["sigma"], HS, w["sys"], J_model, w["J"])


def test_truth_reads_one_and_zero(world):
    Jm = C.model_jacobians(torch_truth(world["sys"]), world["x0"], world["u"], HS)
    for d in measure(world, world["true"], Jm).values():
        assert d["e_h"] == 0 and d["drift"] == 0
        for k in ("distance", "spread", "rank"):
            assert d[k] == pytest.approx(1.0)
        assert d["jacobian"] == pytest.approx(1.0, abs=1e-6)


def test_contracting_mutant_is_below_one(world):
    t = world["true"]
    pred = t.mean(axis=0) + 0.8 * (t - t.mean(axis=0))
    Jm = C.model_jacobians(torch_truth(world["sys"], 0.8), world["x0"], world["u"], HS)
    for d in measure(world, pred, Jm).values():
        assert d["distance"] == pytest.approx(0.8) and d["spread"] == pytest.approx(0.8)
        assert d["jacobian"] == pytest.approx(0.8, abs=1e-6)
        assert d["e_h"] > 0


def test_merging_mutant_has_zero_distance_and_lower_rank(world):
    pred = np.repeat(world["true"][:1], len(world["true"]), axis=0)
    d = C.collapse_measures(pred, world["true"], world["sigma"], HS, world["sys"],
                            C.model_jacobians(torch_truth(world["sys"]), world["x0"], world["u"], HS), world["J"])[K]
    assert d["distance"] == 0.0 and d["rank"] < 1.0 and d["spread"] < 1e-12


def test_fd_jacobian_matches_closed_form_and_wrong_sign_fails():
    sysm = CoupledOscillators(c=0.1)
    x0 = np.random.default_rng(0).uniform(-1, 1, (3, 4))
    J = C.true_jacobians(sysm, x0, np.zeros((3, 25, 1)), DT, (25,))[25]
    A = torch.as_tensor(sysm.A_mat)
    good = torch.linalg.matrix_exp(A * 25 * DT).numpy()
    bad = torch.linalg.matrix_exp(-A * 25 * DT).numpy()
    for j in J:
        assert np.abs(j - good).max() < 1e-5  # RK4 vs exact exponential
        assert np.abs(j - bad).max() > 1e-2


def test_energy_drift_zero_on_truth_and_positive_when_scaled(world):
    assert C.energy_drift(world["true"][:, -1], world["true"][:, -1], world["sys"]) == 0.0
    assert C.energy_drift(1.1 * world["true"][:, -1], world["true"][:, -1], world["sys"]) == pytest.approx(0.21)


def test_pendulum_energy_matches_system_energy():
    p = DampedPendulum()
    x = np.random.default_rng(1).uniform(-2, 2, (5, 2))
    assert np.allclose(C.true_energy(p, x), p.energy(x))


def test_symplectic_parametrisation_positive_and_unconstrained_negative():
    G = torch.randn(4, 4, dtype=torch.float64) * 0.3
    J = poisson_J(2)
    M = symplectic_M(G)
    assert (M.T @ J @ M - J).abs().max() < 1e-8
    M_free = torch.linalg.matrix_exp(G)  # unconstrained: not symplectic
    assert (M_free.T @ J @ M_free - J).abs().max() > 1e-2
