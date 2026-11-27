"""Phase F reading (PROTOCOL.md 29.4-29.6, 29.10 item 11), applied mechanically to the
evaluation CSVs written by ``scripts/phaseF_evaluate.py``.

    python scripts/phaseF_read.py BASE [--out results_phaseF/reading]

BASE is the folder that holds ``results_phaseF/`` (and ``results_phaseF_basis_rerun/``) as
fetched, e.g. ``results_phaseF_vast1``. Nothing is written under BASE.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from sld.encoders.pretrain import load_frozen_representation, representation_digest
from sld.experiments import protocol as P
from sld.experiments.factorial import _build_dataset_for
from sld.experiments.gate import evaluate_free_rollout, load_run_double

K_LONG = {"osc_c0": 346, "osc_c010": 346, "pend_z0": 301, "pend_z010": 301}


def arm_of(cfg: dict) -> str:
    """The 29.2 arm name of a run, from its own resolved config."""
    fam = cfg["family"]
    if fam == "mlp":
        return "off-noVIC" if cfg.get("w_var", 1.0) == 0 and cfg.get("w_cov", 1.0) == 0 else "off"
    if fam in ("ham", "ham_d"):
        return {"ham": "ham", "ham_d": "ham-D"}[fam]
    if fam.endswith("_k"):
        bb = fam[: -len("_k")]
        if cfg.get("lift") == "frozen":
            return f"koop-oracle-{cfg.get('radius')}"
        name = f"koop-{cfg.get('radius')}"
        if cfg.get("w_var", 1.0) == 0 and cfg.get("w_cov", 1.0) == 0:
            name += "-noVIC"
        return name if bb == "mlp" else f"{bb}:{name}"
    return fam


def load_eval(base: Path, name: str) -> list[dict]:
    rows = list(csv.DictReader(open(base / "results_phaseF" / "eval" / f"{name}.csv")))
    for r in rows:
        run_dir = base / r["run_dir"]
        cfg = yaml.safe_load(open(run_dir / "config.yaml"))
        r["arm"], r["seed"] = arm_of(cfg), int(cfg["seed"])
        if r["family"].startswith("transformer") and not r["arm"].startswith("transformer"):
            r["arm"] = "transformer:" + r["arm"]
        r["_dir"] = run_dir
    return rows


def paired(rows, a: str, b: str, key: str) -> dict:
    A = {r["seed"]: float(r[key]) for r in rows if r["arm"] == a and r.get(key) not in (None, "")}
    B = {r["seed"]: float(r[key]) for r in rows if r["arm"] == b and r.get(key) not in (None, "")}
    seeds = sorted(set(A) & set(B))
    d = np.array([A[s] - B[s] for s in seeds])
    if len(d) == 0:
        return {"n": 0, "verdict": "not run"}
    neg, pos = int((d < 0).sum()), int((d > 0).sum())
    se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")
    if d.mean() < 0 and neg >= 4:
        v = f"{a} beats {b}"
    elif d.mean() > 0 and pos >= 4:
        v = f"{b} beats {a}"
    else:
        v = "indeterminate"
    return {"n": len(d), "mean": float(d.mean()), "se": se, "neg": neg, "pos": pos,
            "diffs": [round(float(x), 4) for x in d], "verdict": v}


def collapse_word(rows, arm: str, K: int) -> str:
    x = np.array([float(r[f"distance_{K}"]) for r in rows if r["arm"] == arm and r.get(f"distance_{K}")])
    if len(x) == 0:
        return "n/a"
    if x.mean() < 0.9 and (x < 1).sum() >= 4:
        return f"contracts ({x.mean():.2f})"
    if x.mean() > 1.1 and (x > 1).sum() >= 4:
        return f"drifts ({x.mean():.2f})"
    return f"neither ({x.mean():.2f})"


def arm_table(rows, K: int) -> list[str]:
    out = ["| arm | n | e_h(25) | e_h(70) | e_h(K_long) | distance | jacobian | spread | rank | drift | gate learns |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm in sorted({r["arm"] for r in rows}):
        rs = [r for r in rows if r["arm"] == arm]
        ok = [r for r in rs if r["status"] != "divergence"]
        def med(k):
            v = [float(r[k]) for r in ok if r.get(k) not in (None, "")]
            return f"{np.mean(v):.3f}" if v else "—"
        out.append(f"| {arm} | {len(rs)} ({len(rs) - len(ok)} div.) | {med('e_h_25')} | {med('e_h_70')} | "
                   f"{med(f'e_h_{K}')} | {med(f'distance_{K}')} | {med(f'jacobian_{K}')} | {med(f'spread_{K}')} | "
                   f"{med(f'rank_{K}')} | {med(f'drift_{K}')} | {sum(r['status'] == 'learns' for r in rs)}/{len(rs)} |")
    return out


def e_H_27_split(run_dir: Path, root: Path, data: dict) -> float:
    """e_H = e_h(25) on 27's own 3-episode test split, through the gate's free rollout."""
    cfg = torch.load(run_dir / "ckpt.pt", map_location="cpu", weights_only=False)["config"]
    reps = {representation_digest(a): a for a in
            (load_frozen_representation(f) for f in (root / "representations").glob("*.pt"))}
    rep = reps[cfg["representation_digest"]]
    enc, pred, _ = load_run_double(run_dir, rep)
    t = data["test"]
    res = evaluate_free_rollout(enc, pred, {k: t[k] for k in ("x", "u", "z_true")}, W=rep.readout.W,
                                sigma_train=rep.sigma_train, horizon=P.H_GATE, tau=P.TAU_VPT, h_gate=P.H_GATE,
                                gamma=P.GAMMA, tau_1=P.tau_1(rep.manifest["e_1_pers"]))
    return float(res.e_h[P.H_GATE - 1])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("base", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results_phaseF/reading"))
    a = ap.parse_args(argv)
    md, js = [], {}

    cells = {"osc_c0": ["PF1"], "osc_c010": ["PF2"], "pend_z0": ["PF3"], "pend_z010": ["PF4"]}
    tests = {
        "PF1": [("ham", "off"), ("koop-unit", "off"), ("ham", "koop-unit"), ("ham", "koop-oracle-unit"),
                ("koop-unit", "koop-oracle-unit")],
        "PF2": [("koop-bounded", "ham"), ("koop-bounded", "koop-unit"), ("ham-D", "ham")],
        "PF3": [("ham", "koop-bounded"), ("ham", "koop-unit"), ("ham", "off")],
        "PF4": [("ham-D", "ham"), ("ham-D", "koop-bounded"), ("ham-D", "koop-unit"), ("ham-D", "off")],
    }
    for name, preds in cells.items():
        f = a.base / "results_phaseF" / "eval" / f"{name}.csv"
        if not f.exists():
            md.append(f"\n## {name}: evaluation not available yet\n")
            continue
        rows = load_eval(a.base, name)
        if name == "osc_c010":  # 28's oracle re-run lives in its own root
            g = a.base / "results_phaseF" / "eval" / "basis_rerun.csv"
            if g.exists():
                rows += [r for r in load_eval(a.base, "basis_rerun") if r["arm"].startswith("koop-oracle")]
        K = K_LONG[name]
        md += [f"\n## {name} (K_long = {K})\n", *arm_table(rows, K), ""]
        for p in preds:
            md.append(f"**{p}**, e_h at K_long, seed-paired (A − B):")
            for A, B in tests[p]:
                res = paired(rows, A, B, f"e_h_{K}")
                js[f"{p}:{A}-{B}"] = res
                md.append(f"- {A} − {B}: " + (f"{res['mean']:+.4f} ± {res['se']:.4f}, signs {res['neg']}−/{res['pos']}+, "
                          f"**{res['verdict']}**" if res["n"] else "not run"))
        md.append("- collapse at K_long (PF5 reads off and ham; PF1 reads koop-bounded): " + "; ".join(
            f"{arm} {collapse_word(rows, arm, K)}" for arm in sorted({r["arm"] for r in rows})))
        if name == "osc_c010":
            for arm in ("ham", "ham-D"):
                d = [float(r[f"drift_{K}"]) for r in rows if r["arm"] == arm]
                md.append(f"- energy drift at K_long, {arm}: {np.mean(d):.3f}" if d else f"- {arm}: n/a")

    # 29.6 VICReg control and 29.10 item 11 platform rule, both on 27's own e_H (3-episode test split)
    pf = yaml.safe_load(open("src/sld/experiments/configs/primary_factorial.yaml"))
    data = _build_dataset_for(pf["datasets"]["c010_n32"])
    eH: dict[tuple[str, int], float] = {}
    for sub in ("phaseF_vicreg", "phaseF_oscillators"):
        root = a.base / "results_phaseF" / sub
        for r in csv.DictReader(open(root / "index.csv")):
            if r.get("regime") != "c010_n32":
                continue
            run_dir = a.base / r["run_dir"]
            cfg = yaml.safe_load(open(run_dir / "config.yaml"))
            arm = arm_of(cfg)
            if cfg["family"].startswith("transformer"):
                arm = "transformer:" + arm.split(":")[-1]
            if sub == "phaseF_oscillators" and arm not in ("off", "koop-bounded"):
                continue
            eH[(f"{sub}:{arm}", int(cfg["seed"]))] = e_H_27_split(run_dir, root, data)
    ref = {}
    for d in Path("results_primary_factorial/primary_factorial").glob("*-*"):
        g = json.load(open(d / "gate.json"))
        arm = g["identity"]["arm"]
        ref[(arm["backbone"], arm["structure"], g["identity"]["seed"])] = g["measures"]["e_h_gate"]
    md.append("\n## 29.10 item 11: platform rule (re-runs of 27 against 27's e_H)\n")
    worst = 0.0
    for (key, seed), v in sorted(eH.items()):
        sub, arm = key.split(":", 1)
        bb, st = ("transformer", arm.split(":")[1]) if arm.startswith("transformer:") else ("mlp", arm)
        st27 = {"off": "off", "koop-bounded": "on"}.get(st.replace("-noVIC", ""))
        if st.endswith("noVIC") and st != "off-noVIC" or st27 is None:
            continue
        r27 = ref.get((bb, st27, seed))
        rel = abs(v - r27) / r27
        worst = max(worst, rel)
        md.append(f"- {sub} {bb} {st} seed {seed}: e_H {v:.6f} vs 27 {r27:.6f}, rel. diff {rel:.2e}")
    md.append(f"- **worst relative difference {worst:.2e}: platform "
              f"{'equivalent' if worst <= 1e-3 else 'NOT equivalent (reported beside every verdict)'}**")

    md.append("\n## 29.6 VICReg control (e_H on 27's test split)\n")
    for bb in ("mlp", "transformer"):
        pre = "" if bb == "mlp" else "transformer:"
        on = {s: v for (k, s), v in eH.items() if k == f"phaseF_vicreg:{pre}koop-bounded-noVIC"}
        on27 = {s: ref[(bb, "on", s)] for s in range(5)}
        off27 = {s: ref[(bb, "off", s)] for s in range(5)}
        seeds = sorted(on)
        if not seeds:
            md.append(f"- {bb}: not run")
            continue
        d = np.array([on[s] - off27[s] for s in seeds])
        share = np.array([(on27[s] - on[s]) / (on27[s] - off27[s]) for s in seeds])
        pos = int((d > 0).sum())
        verdict = ("27's headline stands" if d.mean() > 0 and pos >= 4 else
                   "27's headline CONFOUNDED by VICReg on this backbone")
        md.append(f"- {bb}: on-noVIC − off = {d.mean():+.4f} ± {d.std(ddof=1) / np.sqrt(len(d)):.4f} "
                  f"({pos}+/{len(d) - pos}−); share of 27's penalty removed = {share.mean():.2f} ± "
                  f"{share.std(ddof=1) / np.sqrt(len(share)):.2f}; **{verdict}**")
        js[f"vicreg:{bb}"] = {"diff": d.tolist(), "share": share.tolist(), "verdict": verdict}
    js["eH"] = {f"{k}|{s}": v for (k, s), v in eH.items()}

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".md").write_text("\n".join(md) + "\n")
    a.out.with_suffix(".json").write_text(json.dumps(js, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
