"""29.3 item 4: best linear symplectic model of the c = 0.1 oscillator, scored on
its 29.2 evaluation set.  python scripts/phaseF_symplectic_reference.py
Training data = primary_factorial's c010_n32 (26 episodes of T = 120), so the
fit rolls out 120 steps, not K_long (the data end there)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from sld.audit import collapse as C
from sld.audit.rollout import fit_train_state_scale
from sld.audit.symplectic_reference import fit, rollout
from sld.data.eval_sets import HORIZONS_SHORT, load_or_build
from sld.data.generate import build_dataset
from sld.data.regimes import OURegime
from sld.systems.coupled_oscillators import CoupledOscillators

OUT = Path("results_phaseF/symplectic_reference.json")


def main() -> dict:
    tr = build_dataset(CoupledOscillators(), OURegime(theta_ou=1.0), None, 32, 120, 0.05, 0)["train"]
    sigma = fit_train_state_scale(tr["z_true"])
    M, b = fit(tr["z_true"][:, 1:], tr["u"][:, 1:], sigma)
    J = torch.cat([torch.cat([torch.zeros(2, 2), torch.eye(2)], 1), torch.cat([-torch.eye(2), torch.zeros(2, 2)], 1)], 0).double()
    sympl_err = float((M.T @ J @ M - J).abs().max())

    es = load_or_build("osc_c010")
    K_long, hs = es["K_long"], (*HORIZONS_SHORT, es["K_long"])
    x0 = torch.as_tensor(es["z_true"][:, 1])
    u = torch.as_tensor(es["u"][:, 1 : 1 + K_long])
    pred = rollout(M, b, x0, u).numpy()
    true = es["z_true"][:, 2 : 2 + K_long]
    Mn, bn = M.numpy(), b.numpy()

    def fn(x, uu):  # (K, B, d_u) time-major, same contract as the models
        return rollout(torch.as_tensor(Mn), torch.as_tensor(bn), x, uu.transpose(0, 1)).transpose(0, 1)

    Jm = C.model_jacobians(fn, es["z_true"][:, 1], es["u"][:, 1:], hs)
    res = {"symplectic_error": sympl_err, "M": Mn.tolist(), "b": bn.tolist()}
    for K, d in C.collapse_measures(pred, true, sigma, hs, es["system"], Jm, es["J_true"]).items():
        res[str(K)] = d
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    print(json.dumps({k: v for k, v in main().items() if k not in ("M", "b")}, indent=1))
