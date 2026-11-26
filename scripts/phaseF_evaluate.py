"""Phase F evaluation (PROTOCOL.md 29.3 / 29.7): free rollouts of K_long steps on
a 29.2 evaluation set, every 29.3 measure at K in {25, 70, K_long}, the full e_h
curve, and 12's positive-control gate, one CSV row per run.

    python scripts/phaseF_evaluate.py ROOT [ROOT ...] --eval-set osc_c010 --out results_phaseF/primary

ROOT is a directory holding index.csv, the run dirs and representations/.
Writes ``<out>.csv`` and ``<out>.json`` only; nothing is written under ROOT.
tau_1 is the stratum's frozen one (``e_1_pers`` of the representation), as in 27's gate.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from sld.audit import collapse as C
from sld.data.eval_sets import HORIZONS_SHORT, load_or_build
from sld.encoders.pretrain import load_frozen_representation, representation_digest
from sld.experiments import protocol as P
from sld.experiments.gate import (
    RolloutDivergence,
    _lift_project,
    evaluate_free_rollout,
    load_run_double,
)
from sld.experiments.loading import read_index


def x_space_map(encoder, predictor, W):
    """x_0 -> (x_1..x_K) through the exact path of evaluate_free_rollout."""
    lift, project = _lift_project(predictor)
    W_t = torch.as_tensor(W, dtype=torch.float64)

    def fn(x0, u):
        z = project(predictor.rollout(lift(encoder(x0)), u))
        return torch.cat([z, torch.ones(*z.shape[:-1], 1, dtype=z.dtype)], dim=-1) @ W_t

    return fn


def evaluate_root(root: Path, es: dict, curves: dict, dataset: str | None = None) -> list[dict]:
    reps = {}
    for f in sorted((root / "representations").glob("*.pt")):
        art = load_frozen_representation(f)
        reps[representation_digest(art)] = art
    K_long = es["K_long"]
    horizons = (*HORIZONS_SHORT, K_long)
    split = {k: es[k] for k in ("x", "u", "z_true")}
    true = es["z_true"][:, 2 : 2 + K_long]
    rows = []
    for r in read_index(root.parent, root.name):
        if dataset is not None and r["regime"] != dataset:
            continue  # a root can hold several datasets (e.g. c000_n32 and c010_n32)
        run_dir = Path(r["run_dir"])
        cfg = torch.load(run_dir / "ckpt.pt", map_location="cpu", weights_only=False)["config"]
        rep = reps[cfg["representation_digest"]]
        enc, pred, _ = load_run_double(run_dir, rep)
        row = {"run_dir": str(run_dir), "family": r["family"], "structure": r["structure"], "seed": r["seed"],
               "eval_set": es["name"], "eval_hash": es["hash"]}
        try:
            res = evaluate_free_rollout(
                enc, pred, split, W=rep.readout.W, sigma_train=rep.sigma_train, horizon=K_long,
                tau=P.TAU_VPT, h_gate=P.H_GATE, gamma=P.GAMMA, tau_1=P.tau_1(rep.manifest["e_1_pers"]),
            )
        except RolloutDivergence as exc:
            row.update(status="divergence", first_step=exc.first_step)
            rows.append(row)
            continue
        Jm = C.model_jacobians(
            x_space_map(enc, pred, rep.readout.W), es["z_true"][:, 1], es["u"][:, 1:], horizons
        )
        m = C.collapse_measures(res.model_pred_x, true, rep.sigma_train, horizons, es["system"], Jm, es["J_true"])
        pc = res.positive_control
        row.update(status=pc.verdict, m_low=pc.m_low, m_high=pc.m_high)
        for K, d in m.items():
            row.update({f"{k}_{K}": v for k, v in d.items()})
        rows.append(row)
        curves[str(run_dir)] = res.e_h.tolist()
        print(run_dir.name, r["family"], r["structure"], r["seed"], pc.verdict,
              f"e_h@{K_long}={m[K_long]['e_h']:.3f}", flush=True)
    return rows


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+", type=Path)
    ap.add_argument("--eval-set", required=True)
    ap.add_argument("--out", type=Path, default=Path("results_phaseF/eval"))
    ap.add_argument("--eval-root", default="results_phaseF/eval_sets")
    ap.add_argument("--dataset", default=None, help="only runs of this dataset key (index.csv column regime)")
    a = ap.parse_args(argv)
    es = load_or_build(a.eval_set, a.eval_root)
    curves: dict = {}
    rows = [row for root in a.roots for row in evaluate_root(root, es, curves, a.dataset)]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    cols = list(dict.fromkeys(k for row in rows for k in row))
    with open(a.out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    a.out.with_suffix(".json").write_text(json.dumps({"eval_hash": es["hash"], "e_h_curves": curves}))


if __name__ == "__main__":
    main()
