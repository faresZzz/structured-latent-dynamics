"""Phase F evaluation sets (PROTOCOL.md section 29.2).

100 episodes per system and damping level, same generator and OU regime as
``primary_factorial.yaml`` (``OURegime(theta_ou=1.0)``, wide ICs), a data seed
disjoint from every seed in ``experiments/configs`` (dataset seeds and model
seed lists), length ``T_eval = K_long + 10``. Deterministic; fingerprinted with
``loading.data_hash_of`` like every training dataset. ``J_true`` (finite
differences on the simulator) is stored beside the episodes.

``python -m sld.data.eval_sets [root]`` builds all four under ``root``
(default ``results_phaseF/eval_sets``, gitignored).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml

from sld.audit.collapse import true_jacobians
from sld.data.generate import build_dataset
from sld.data.regimes import OURegime
from sld.experiments.loading import data_hash_of
from sld.systems.coupled_oscillators import CoupledOscillators
from sld.systems.damped_pendulum import DampedPendulum

HORIZONS_SHORT = (25, 70)
N_EPISODES = 100
# name -> (system factory, dt, K_long, data seed)
EVAL_SPECS = {
    "osc_c0": (lambda: CoupledOscillators(c=0.0), 0.05, 346, 9001),
    "osc_c010": (lambda: CoupledOscillators(c=0.1), 0.05, 346, 9002),
    "pend_z0": (lambda: DampedPendulum(zeta=0.0), 0.02, 301, 9003),
    "pend_z010": (lambda: DampedPendulum(zeta=0.1), 0.02, 301, 9004),
}
_CONFIGS = Path(__file__).resolve().parents[1] / "experiments" / "configs"


def training_seeds() -> set[int]:
    """Every dataset seed and model seed declared by any experiment config."""
    seeds: set[int] = set()
    for path in _CONFIGS.glob("*.yaml"):
        cfg = yaml.safe_load(path.read_text()) or {}
        for ds in (cfg.get("datasets") or {}).values():
            if isinstance(ds, dict) and "seed" in ds:
                seeds.add(int(ds["seed"]))
        seeds.update(int(s) for s in (cfg.get("seeds") or []))
    return seeds


def build_eval_set(name: str) -> dict:
    """``{"x","u","z_true","J_true": {K: (B,d,d)}, "meta", "hash", "K_long", "system"}``."""
    factory, dt, K_long, seed = EVAL_SPECS[name]
    if seed in training_seeds():
        raise AssertionError(f"eval seed {seed} collides with a training seed")
    system = factory()
    T = K_long + 10
    ds = build_dataset(
        system, OURegime(theta_ou=1.0), None, N_EPISODES, T, dt, seed,
        split_fractions=(1.0, 0.0, 0.0),
    )
    split = ds["train"]
    horizons = (*HORIZONS_SHORT, K_long)
    J = true_jacobians(system, split["z_true"][:, 1], split["u"][:, 1:], dt, horizons)  # gate convention: x_0 = index 1
    return {
        **split, "J_true": J, "meta": ds["meta"], "hash": data_hash_of(ds["meta"]),
        "K_long": K_long, "system": system, "dt": dt, "name": name,
    }


def load_or_build(name: str, root: str | Path = "results_phaseF/eval_sets") -> dict:
    """Build once, cache as ``root/<name>/eval.npz`` + ``meta.json``; rebuild
    the (cheap) system object either way."""
    d = Path(root) / name
    npz = d / "eval.npz"
    if not npz.exists():
        es = build_eval_set(name)
        d.mkdir(parents=True, exist_ok=True)
        np.savez(
            npz, x=es["x"], u=es["u"], z_true=es["z_true"],
            **{f"J_{K}": J for K, J in es["J_true"].items()},
        )
        (d / "meta.json").write_text(
            json.dumps({"hash": es["hash"], "K_long": es["K_long"], **es["meta"]}, indent=2)
        )
        return es
    factory, dt, K_long, _ = EVAL_SPECS[name]
    z = np.load(npz)
    meta = json.loads((d / "meta.json").read_text())
    return {
        "x": z["x"], "u": z["u"], "z_true": z["z_true"],
        "J_true": {K: z[f"J_{K}"] for K in (*HORIZONS_SHORT, K_long)},
        "hash": meta["hash"], "K_long": K_long, "system": factory(), "dt": dt, "name": name,
    }


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "results_phaseF/eval_sets"
    for n in EVAL_SPECS:
        es = load_or_build(n, root)
        print(n, "seed", EVAL_SPECS[n][3], "hash", es["hash"], es["z_true"].shape)
