"""PROTOCOL.md section 29: the ``ham`` / ``ham-D`` predictors (REGLES 7.1: every
property has a positive test against an independent reference AND a negative
test on a deliberately wrong mutant that must fail)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from torch import nn

from sld.experiments.factorial import expand
from sld.predictors.base import PredictorState
from sld.predictors.hamiltonian import HamiltonianPredictor
from sld.predictors.registry import FAMILIES, HAMILTONIAN_FAMILIES, get_predictor
from sld.systems.coupled_oscillators import CoupledOscillators
from sld.systems.representability import representability_distance
from sld.training.budget import count_params, match_budget

CONFIGS = Path(__file__).resolve().parents[2] / "src/sld/experiments/configs"
S0 = PredictorState()
DTS = (0.02, 0.05, 0.2)


def _model(friction=False, d_h=4, dt=0.05, seed=0, cls=HamiltonianPredictor, scale=1.5):
    torch.manual_seed(seed)
    m = cls(d_h=d_h, d_u=1, dt=dt, width=12, friction=friction).double()
    with torch.no_grad():  # random weights, not the near-zero init
        for p in m.parameters():
            p.normal_(0.0, 0.5 * scale)
    return m


class EulerHam(HamiltonianPredictor):
    """Mutant: explicit Euler with the SAME T and V."""

    def step(self, h, u, state):
        q, p = h[..., : self.n], h[..., self.n :]
        return torch.cat([q + self.dt * self.grad_T(p), p - self.dt * self.grad_V(q, u)], -1), state


def _det(model, h, u):
    J = torch.autograd.functional.jacobian(lambda x: model.step(x[None], u[None], S0)[0][0], h)
    return torch.linalg.det(J).item()


def _dets(model, n=6):
    g = torch.Generator().manual_seed(1)
    return [
        _det(model, torch.randn(4, generator=g, dtype=torch.float64), torch.randn(1, generator=g, dtype=torch.float64))
        for _ in range(n)
    ]


# -- volume preservation ------------------------------------------------------


@pytest.mark.parametrize("dt", DTS)
@pytest.mark.parametrize("seed", (0, 1, 2))
def test_ham_step_has_unit_jacobian_determinant(dt, seed) -> None:
    m = _model(dt=dt, seed=seed)
    assert all(abs(d - 1.0) < 1e-6 for d in _dets(m))


@pytest.mark.parametrize("dt", DTS)
def test_euler_mutant_fails_the_determinant_check(dt) -> None:
    m = _model(dt=dt, cls=EulerHam)
    assert max(abs(d - 1.0) for d in _dets(m)) > 1e-4


# -- time reversibility ----------------------------------------------------------


def _roundtrip_error(m, dt):
    h = torch.randn(5, 4, dtype=torch.float64)
    u = torch.randn(5, 1, dtype=torch.float64)
    h1, _ = m.step(h, u, S0)
    m.dt = -dt
    h2, _ = m.step(h1, u, S0)
    m.dt = dt
    return (h2 - h).abs().max().item()


@pytest.mark.parametrize("dt", DTS)
def test_ham_step_then_reverse_step_returns_the_start(dt) -> None:
    assert _roundtrip_error(_model(dt=dt), dt) < 1e-5


@pytest.mark.parametrize("dt", DTS)
def test_euler_mutant_fails_the_round_trip(dt) -> None:
    assert _roundtrip_error(_model(dt=dt, cls=EulerHam), dt) > 1e-5


# -- energy -------------------------------------------------------------------


class _Quad(nn.Module):
    """``0.5 x^T K x`` on the first ``K.shape[0]`` coordinates (ignores the rest, i.e. u)."""

    def __init__(self, K):
        super().__init__()
        self.K = torch.as_tensor(K, dtype=torch.float64)

    def forward(self, x):
        z = x[..., : self.K.shape[0]]
        return 0.5 * ((z @ self.K) * z).sum(-1, keepdim=True)


_K = [[1.5, -0.5], [-0.5, 2.0]]


def _max_energy_drift(cls, steps=1000):
    m = cls(d_h=4, d_u=1, dt=0.02, width=4).double()
    m.T, m.V = _Quad(np.eye(2)), _Quad(_K)
    h = torch.tensor([[1.0, -0.5, 0.3, 0.2]], dtype=torch.float64)
    u = torch.zeros(1, 1, dtype=torch.float64)

    def energy(h):
        q, p = h[:, :2], h[:, 2:]
        return 0.5 * (p * p).sum() + 0.5 * ((q @ torch.tensor(_K, dtype=torch.float64)) * q).sum()

    e0, worst = energy(h).item(), 0.0
    for _ in range(steps):
        h, _ = m.step(h, u, S0)
        worst = max(worst, abs(energy(h).item() - e0) / e0)
    return worst


def test_leapfrog_energy_drift_is_bounded_on_the_true_oscillator() -> None:
    assert _max_energy_drift(HamiltonianPredictor) < 1e-3


def test_euler_mutant_drifts_in_energy() -> None:
    assert _max_energy_drift(EulerHam) > 5e-2


# -- ham-D ----------------------------------------------------------------------


@pytest.mark.parametrize("dt", DTS)
def test_ham_d_determinant_is_exp_minus_dt_trace_D(dt) -> None:
    m = _model(friction=True, dt=dt, seed=3, scale=0.7)
    want = math.exp(-dt * torch.trace(m.friction_matrix()).item())
    assert want < 0.999  # friction is actually present
    assert all(abs(d - want) < 1e-6 for d in _dets(m))


class _DoubleFriction(HamiltonianPredictor):
    """Mutant: the full-step friction applied at BOTH ends (twice too much)."""

    def _damp(self, p):
        return p @ torch.linalg.matrix_exp(-self.dt * self.friction_matrix()).T


def test_double_friction_mutant_fails_the_determinant_check() -> None:
    m = _model(friction=True, dt=0.05, seed=3, scale=0.7, cls=_DoubleFriction)
    want = math.exp(-0.05 * torch.trace(m.friction_matrix()).item())
    assert max(abs(d - want) for d in _dets(m)) > 1e-3


def test_ham_d_with_L_zero_equals_ham_exactly() -> None:
    ham = _model(friction=False, seed=4)
    hamd = HamiltonianPredictor(d_h=4, d_u=1, dt=0.05, width=12, friction=True).double()
    hamd.load_state_dict(ham.state_dict(), strict=False)
    with torch.no_grad():
        hamd.L_entries.zero_()
    h, u = torch.randn(7, 4, dtype=torch.float64), torch.randn(7, 1, dtype=torch.float64)
    assert torch.equal(ham.step(h, u, S0)[0], hamd.step(h, u, S0)[0])


def test_friction_matrix_is_psd_and_L_has_a_live_gradient_at_init() -> None:
    m = HamiltonianPredictor(d_h=4, d_u=1, dt=0.05, width=12, friction=True)
    assert torch.linalg.eigvalsh(m.friction_matrix()).min() >= 0
    h, _ = m.step(torch.randn(3, 4), torch.randn(3, 1), S0)
    h.pow(2).sum().backward()
    assert m.L_entries.grad.abs().max() > 0
    # why l_init is not 0: at L = 0 the gradient of D = L L^T vanishes exactly
    z = HamiltonianPredictor(d_h=4, d_u=1, dt=0.05, width=12, friction=True, l_init=0.0)
    out, _ = z.step(torch.randn(3, 4), torch.randn(3, 1), S0)
    out.pow(2).sum().backward()
    assert z.L_entries.grad.abs().max() == 0


# -- contract -----------------------------------------------------------------


def test_contract_shapes_rollout_and_no_lift() -> None:
    m = HamiltonianPredictor(d_h=4, d_u=1, dt=0.05, width=8)
    out = m.rollout(torch.randn(3, 4), torch.randn(6, 3, 1))
    assert out.shape == (6, 3, 4) and not hasattr(m, "lift")
    with torch.no_grad():  # eval path: no graph kept, same numbers
        assert not m.rollout(torch.randn(3, 4), torch.randn(6, 3, 1)).requires_grad


@pytest.mark.parametrize("bad", ({"d_h": 3}, {"dt": 0.0}, {"dt": float("nan")}, {"dt": -0.1}))
def test_bad_construction_is_refused(bad) -> None:
    with pytest.raises(ValueError):
        HamiltonianPredictor(**{"d_h": 4, "d_u": 1, "dt": 0.05, **bad})


# -- budget and registry --------------------------------------------------------


@pytest.mark.parametrize("family", HAMILTONIAN_FAMILIES)
@pytest.mark.parametrize("d_z,dt", ((4, 0.05), (2, 0.02)))
def test_budget_is_reached_within_5_percent(family, d_z, dt) -> None:
    kw = match_budget(family, d_z, 1, target_params=10_000, dt=dt)
    n = count_params(get_predictor(family, d_z, 1, 10_000, dt=dt))
    assert abs(n - 10_000) / 10_000 <= 0.05 and kw["dt"] == dt


def test_hamiltonian_families_are_outside_the_seven_and_unknown_family_still_raises() -> None:
    assert not set(HAMILTONIAN_FAMILIES) & set(FAMILIES) and len(FAMILIES) == 7
    for bad in ("ham2", "hamiltonian", ""):
        with pytest.raises(ValueError, match="unknown family"):
            match_budget(bad, 4, 1, dt=0.05)
    with pytest.raises(ValueError, match="dt"):
        match_budget("ham", 4, 1)


# -- the Phase F configs ------------------------------------------------------------


@pytest.mark.parametrize(
    "name,n_cells",
    (("phaseF_oscillators", 50), ("phaseF_oscillators_oracle", 5), ("phaseF_pendulum", 50), ("phaseF_vicreg", 15)),
)
def test_phase_f_configs_resolve(name, n_cells) -> None:
    cfg = yaml.safe_load((CONFIGS / f"{name}.yaml").read_text())
    cells = expand(cfg, dry_run=True)
    assert len(cells) == n_cells
    assert len({c["run_dir"] if "run_dir" in c else c["index"] for c in cells}) == n_cells


def test_oracle_basis_block_diagonalises_the_undamped_generator_and_a_wrong_one_does_not() -> None:
    cfg = yaml.safe_load((CONFIGS / "phaseF_oscillators_oracle.yaml").read_text())
    T = np.array(cfg["arms"][0]["overrides"]["psi_matrix"], dtype=float)
    A = CoupledOscillators(c=0.0).A_mat
    assert representability_distance(T @ A @ np.linalg.inv(T))[0] < 1e-12
    wrong = CoupledOscillators(c=0.1).A_mat  # the damped generator is not in this basis
    assert representability_distance(T @ wrong @ np.linalg.inv(T))[0] > 1e-3
