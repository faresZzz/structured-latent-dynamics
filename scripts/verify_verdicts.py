"""Recompute the published verdicts of the study from a minimal set of result files.

    python scripts/verify_verdicts.py --root DIR [--strict]

``DIR`` is laid out like the repository root and holds only the files listed in
``evidence/verdict_files.txt`` (gate.json of the primary factorial and of the basis root, the
Phase F evaluation CSVs and run configs, the six index.csv of the earlier roots, and the 25
checkpoints Phase F's platform/VICReg rules re-evaluate). Nothing else is read from ``DIR``.

Every number is recomputed with the repository's own reading code, never with a second
implementation of a reading rule:

* primary factorial (PROTOCOL 27.8-27.9, FINDINGS 4): ``sld.viz.results`` and
  ``sld.viz.ingest``, the modules the figures read through;
* basis root (PROTOCOL 28.3, 28.7): ``sld.viz.figH_basis_oracle`` (arm labels, paired contrast,
  verdict rule);
* Phase F (PROTOCOL 29.4, 29.11): ``scripts/phaseF_read.py`` itself, run end to end (``main``) on a
  base folder rebuilt from ``DIR`` with symbolic links, as ``results_phaseF_combined/`` was; its
  ``reading.md`` / ``reading.json`` are parsed, and ``phaseF_read.load_eval`` / ``paired`` give the
  arm-minus-off table.

One thing is not in the repository's code and is written here: the aggregation of the several
contrasts of a prediction into one PF1-PF5 verdict, which PROTOCOL 29.11 states in prose only
("supported iff every contrast is supported; contradicted iff at least one returns the opposite
verdict; indeterminate otherwise"). For a collapse prediction "X contracts", only "drifts" is the
opposite word; "neither" is indeterminate. Read literally, this rule gives PF5 "indeterminate",
not the "contradicted" printed in 29.11.1 (`off` contracts in no cell but drifts in none either);
the correction is dated in PROTOCOL 29.13 (2026-11-30).

Exit status: 0 when every check agrees with the published value, 1 on any mismatch or any section
that cannot be computed. ``--strict`` also fails on the documentation-count warning (FINDINGS 92).
Run with the project's interpreter (``.venv/bin/python``); CPU only, a few seconds.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import importlib.util
import io
import json
import os
import re
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent

CHECKS: list[dict] = []


def _fmt(x) -> str:
    if isinstance(x, float):
        return f"{x:.6g}"
    return str(x)


def num(section: str, label: str, computed: float, published: float, dp: int) -> None:
    """Numeric check at the precision the document prints (half a unit of the last digit)."""
    ok = abs(float(computed) - float(published)) <= 0.5 * 10 ** (-dp) + 1e-9
    CHECKS.append({"s": section, "label": label, "pub": f"{published:.{dp}f}", "got": f"{computed:.{dp + 2}f}", "ok": ok})


def eq(section: str, label: str, computed, published, warn: bool = False) -> None:
    ok = computed == published
    CHECKS.append({"s": section, "label": label, "pub": _fmt(published), "got": _fmt(computed), "ok": ok, "warn": warn})


def fail(section: str, label: str, why: str) -> None:
    CHECKS.append({"s": section, "label": label, "pub": "(computable)", "got": why, "ok": False})


# ----------------------------------------------------------------------------------------------
# 1. primary factorial, PROTOCOL 27.8 - 27.9, FINDINGS 4
# ----------------------------------------------------------------------------------------------
FAMILIES = ("mlp", "transformer", "mlp_k", "min_ssm", "transformer_k", "ssm_k")
# 27.8 table: e_H mean, SE, m_low median, gate verdict
P27_FAMILY = {
    "mlp": (0.0702, 0.0040, 0.2624, "learns"),
    "transformer": (0.1197, 0.0106, 0.4464, "learns"),
    "mlp_k": (0.2153, 0.0329, 0.9029, "does_not_learn"),
    "min_ssm": (0.3353, 0.0542, 1.4218, "does_not_learn"),
    "transformer_k": (0.3681, 0.0673, 1.3101, "does_not_learn"),
    "ssm_k": (0.6189, 0.2021, 1.5229, "does_not_learn"),
}
# 27.8.2: arm-neutral lower bound passed (of 5), upper bound passed (of 5), near_miss (of 5)
P27_BOUNDS = {"mlp": (5, 5, 0), "transformer": (5, 5, 0), "mlp_k": (4, 0, 3),
              "transformer_k": (2, 0, 0), "min_ssm": (2, 0, 0), "ssm_k": (0, 0, 0)}
# 27.8.3 / 27.9 / FINDINGS 4: mean, SE, positive seeds, per-seed contrasts
P27_CONTRAST = {
    "mlp": (0.1451, 0.0351, 5, [0.0294, 0.0982, 0.2122, 0.1915, 0.1942]),
    "transformer": (0.2484, 0.0670, 5, [0.1119, 0.2596, 0.2667, 0.4822, 0.1213]),
    "ssm": (0.2836, 0.2379, 3, [0.0016, 1.2141, -0.0005, 0.2412, -0.0384]),
}
# 27.8.4: the nine exploratory paired differences (eligibility ignored): mean, SE
P27_NINE = {
    ("ssm_k", "transformer_k"): (0.2508, 0.2071), ("transformer_k", "mlp_k"): (0.1528, 0.0661),
    ("ssm_k", "mlp_k"): (0.4036, 0.2148), ("min_ssm", "transformer"): (0.2155, 0.0588),
    ("transformer", "mlp"): (0.0496, 0.0097), ("min_ssm", "mlp"): (0.2651, 0.0534),
    ("mlp_k", "mlp"): (0.1451, 0.0351), ("transformer_k", "transformer"): (0.2484, 0.0670),
    ("ssm_k", "min_ssm"): (0.2836, 0.2379),
}


def check_primary(root: Path) -> dict:
    from sld.viz import ingest
    from sld.viz import results as RES

    S = "1 primary factorial"
    res_root = root / "results_primary_factorial"
    rows = RES.build_primary_results_table(res_root, "primary_factorial")
    eq(S, "runs with a readable gate.json (27.8: 30/30)", sum(r["status"] in ("ok", "does_not_learn") for r in rows), 30)
    eq(S, "runs divergent or missing (27.8: 0)", sum(r["status"] in ("divergence", "missing") for r in rows), 0)

    n_dnl = sum(r["status"] == "does_not_learn" for r in rows)
    eq(S, "runs failing the positive control, gate verdict does_not_learn (27.8.1/27.8.4: 20 of 30)", n_dnl, 20)

    scal, _ = ingest.load_gate(res_root / "primary_factorial")
    fam_means = {}
    for fam in FAMILIES:
        fr = [r for r in rows if r["family"] == fam]
        mean, se = RES._mean_se([r["e_h_gate"] for r in fr])
        fam_means[fam] = mean
        pm, pse, pml, pv = P27_FAMILY[fam]
        num(S, f"{fam}: e_H mean over 5 seeds (27.8)", mean, pm, 4)
        num(S, f"{fam}: e_H SE (27.8)", se, pse, 4)
        num(S, f"{fam}: m_low median (27.8)", float(np.median([r["m_low"] for r in fr])), pml, 4)
        eq(S, f"{fam}: cell gate verdict (27.8)", "learns" if all(r["status"] == "ok" for r in fr) else "does_not_learn", pv)
        sf = scal[scal["family"] == fam]
        lb, ub, nm = P27_BOUNDS[fam]
        eq(S, f"{fam}: seeds passing the arm-neutral lower bound (27.8.2)", int(sf["lower_bound"].sum()), lb)
        eq(S, f"{fam}: seeds passing the upper bound tau_1 (27.8.2)", int(sf["upper_bound"].sum()), ub)
        eq(S, f"{fam}: near_miss seeds (27.8.2)", int(sf["near_miss"].sum()), nm)
    eq(S, "mlp e_H mean = 0.0702 (the value an audit quotes; 27.8 and 28.7)", round(fam_means["mlp"], 4), 0.0702)
    # FINDINGS 4: ssm column, both arms fail the lower bound on 5/5 (ssm_k) and 3/5 (min_ssm) seeds
    eq(S, "ssm_k seeds failing the lower bound (FINDINGS 4: 5/5)", 5 - int(scal[scal["family"] == "ssm_k"]["lower_bound"].sum()), 5)
    eq(S, "min_ssm seeds failing the lower bound (FINDINGS 4: 3/5)", 5 - int(scal[scal["family"] == "min_ssm"]["lower_bound"].sum()), 3)
    eq(S, "runs failing the arm-neutral lower bound (all families; not the same count as the 20)",
       int((~scal["lower_bound"].astype(bool)).sum()), 12)

    contrasts = RES.paired_structure_contrasts(rows)
    for bb, (pm, pse, ppos, pdiffs) in P27_CONTRAST.items():
        c = contrasts[bb]
        num(S, f"{bb}: paired on-off contrast mean (27.8.3, FINDINGS 4)", c["mean"], pm, 4)
        num(S, f"{bb}: paired contrast SE", c["se"], pse, 4)
        eq(S, f"{bb}: seeds with a positive contrast (27.9)", sum(d > 0 for d in c["contrasts"]), ppos)
        for i, (d, p) in enumerate(zip(c["contrasts"], pdiffs)):
            num(S, f"{bb}: per-seed contrast, seed {i}", d, p, 4)
    ssm = contrasts["ssm"]["contrasts"]
    num(S, "ssm: median per-seed contrast (27.9: +0.0016)", float(np.median(ssm)), 0.0016, 4)
    num(S, "ssm: mean without the extremum (27.9: +0.0510)", float(np.mean([d for d in ssm if d != max(ssm)])), 0.0510, 4)

    orders = RES.evaluate_preregistered_orders(rows)
    verdicts = [v["verdict"] for v in orders.values()]
    eq(S, "pre-registered verdicts: contradicted (27.8.1: 1)", verdicts.count("contradicted"), 1)
    eq(S, "pre-registered verdicts: indeterminate (27.8.1: 8)", verdicts.count("indeterminate"), 8)
    eq(S, "pre-registered verdicts: not_tested (27.8.1: 1)", verdicts.count("not_tested"), 1)
    eq(S, "the contradicted relation is transformer>mlp (27.8.1)", orders["transformer>mlp"]["verdict"], "contradicted")
    num(S, "transformer>mlp paired diff (27.8.1: +0.0496)", orders["transformer>mlp"]["mean"], 0.0496, 4)
    num(S, "transformer>mlp paired SE (27.8.1: 0.0097)", orders["transformer>mlp"]["se"], 0.0097, 4)

    by_key = {(r["backbone"], r["structure"], r["seed"]): r for r in rows}
    elig = {f: True for f in FAMILIES}
    for (x, y), (pm, pse) in P27_NINE.items():
        r = RES._evaluate_relation(x, y, by_key, elig)
        num(S, f"27.8.4 exploratory {x} - {y}: mean", r["mean"], pm, 4)
        num(S, f"27.8.4 exploratory {x} - {y}: SE", r["se"], pse, 4)
        eq(S, f"27.8.4 exploratory {x} - {y}: contradicted at +-1 SE", r["verdict"], "contradicted")
    return {"mlp_contrast": contrasts["mlp"]["contrasts"], "e_h_mlp_off": [r["e_h_gate"] for r in rows if r["family"] == "mlp"]}


# ----------------------------------------------------------------------------------------------
# 2. basis root, PROTOCOL 28.3 / 28.7
# ----------------------------------------------------------------------------------------------
def check_basis(root: Path, prim: dict) -> None:
    from sld.viz import figH_basis_oracle as H

    S = "2 basis root"
    df = H._load_arms(root / "results_basis")
    eq(S, "runs (28.7: 15)", len(df), 15)
    for arm, pm, learns in (("off", 0.0702, 5), ("on-learned", 0.2153, 0), ("on-oracle", 0.0851, 5)):
        a = df[df["arm"] == arm]
        eq(S, f"{arm}: runs", len(a), 5)
        num(S, f"{arm}: e_H mean (28.7)", float(a["e_h_gate"].mean()), pm, 4)
        eq(S, f"{arm}: seeds with gate verdict learns (28.7: {learns}/5)", int((a["status"] == "learns").sum()), learns)
    pub = {
        "P1": (0.1451, 0.0351, 5, 0, "supported", [0.029, 0.098, 0.212, 0.192, 0.194]),
        "P2": (-0.1302, 0.0340, 0, 5, "supported", [-0.066, -0.039, -0.185, -0.144, -0.217]),
        "P3": (0.0149, 0.0189, 3, 2, "indeterminate", [-0.036, 0.059, 0.027, 0.047, -0.022]),
    }
    for name, minuend, subtrahend, sign in H.PREDICTIONS:
        diffs, mean, se = H._contrast(df, minuend, subtrahend)
        pm, pse, ppos, pneg, pv, pdiffs = pub[name]
        num(S, f"{name} {minuend} - {subtrahend}: mean", mean, pm, 4)
        num(S, f"{name}: SE", se, pse, 4)
        eq(S, f"{name}: per-seed signs +/-", f"{int((diffs > 0).sum())}+/{int((diffs < 0).sum())}-", f"{ppos}+/{pneg}-")
        eq(S, f"{name}: verdict (28.3 rule, predicted sign {sign})", H._verdict(mean, se, sign), pv)
        for i, (d, p) in enumerate(zip(diffs, pdiffs)):
            num(S, f"{name}: per-seed difference, seed {i}", float(d), p, 3)
        if name == "P1":
            gap = float(np.max(np.abs(np.asarray(diffs) - np.asarray(prim["mlp_contrast"]))))
            eq(S, "P1 reproduces 27.8.3's mlp contrast to the printed precision (28.7: determinism); max |gap| < 5e-5", gap < 5e-5, True)


# ----------------------------------------------------------------------------------------------
# 3. Phase F, PROTOCOL 29.4 / 29.11
# ----------------------------------------------------------------------------------------------
# 29.11.1: contrast -> (mean, SE, negative seeds, positive seeds, verdict text of phaseF_read)
PF_CONTRASTS = {
    "PF1:ham-off": (1.132, 0.063, 0, 5, "off beats ham"),
    "PF1:koop-unit-off": (1.263, 0.143, 0, 5, "off beats koop-unit"),
    "PF1:ham-koop-unit": (-0.131, 0.185, 3, 2, "indeterminate"),
    "PF1:ham-koop-oracle-unit": (None, None, 0, 5, "koop-oracle-unit beats ham"),
    "PF2:koop-bounded-ham": (-1.498, 0.206, 5, 0, "koop-bounded beats ham"),
    "PF2:koop-bounded-koop-unit": (-1.106, 0.087, 5, 0, "koop-bounded beats koop-unit"),
    "PF2:ham-D-ham": (-1.924, 0.127, 5, 0, "ham-D beats ham"),
    "PF3:ham-koop-bounded": (-2.039, 0.916, 5, 0, "ham beats koop-bounded"),
    "PF3:ham-koop-unit": (-4.886, 0.966, 5, 0, "ham beats koop-unit"),
    "PF3:ham-off": (-0.336, 0.301, 3, 2, "indeterminate"),
    "PF4:ham-D-ham": (-3.407, 0.197, 5, 0, "ham-D beats ham"),
    "PF4:ham-D-koop-bounded": (-0.443, 0.130, 5, 0, "ham-D beats koop-bounded"),
    "PF4:ham-D-koop-unit": (-3.112, 1.248, 5, 0, "ham-D beats koop-unit"),
    "PF4:ham-D-off": (0.091, 0.150, 3, 2, "indeterminate"),
}
# 29.11.1 second table: cell -> arm -> (mean, SE, seeds below 0 of arm - off)
PF_VS_OFF = {
    "osc_c0": {"koop-oracle-unit": (-0.165, 0.012, 5), "koop-bounded": (0.827, 0.149, 0), "ham-D": (0.958, 0.031, 0),
               "ham": (1.132, 0.063, 0), "koop-unit": (1.263, 0.143, 0)},
    "osc_c010": {"ham-D": (0.131, 0.025, 0), "koop-bounded": (0.557, 0.110, 0), "koop-unit": (1.663, 0.140, 0), "ham": (2.056, 0.138, 0)},
    "pend_z0": {"ham": (-0.336, 0.301, 3), "koop-bounded": (1.703, 0.720, 0), "koop-unit": (4.550, 1.089, 0)},
    "pend_z010": {"ham-D": (0.091, 0.150, 3), "koop-bounded": (0.534, 0.189, 0), "koop-unit": (3.203, 1.209, 0), "ham": (3.498, 0.187, 0)},
}
# 29.11.2: e_h(K_long) mean, seeds that learn (of 5)
PF_MEANS = {
    "osc_c0": {"off": (0.225, 5), "koop-bounded": (1.052, 0), "koop-unit": (1.488, 0), "koop-oracle-unit": (0.060, 5),
               "ham": (1.357, 5), "ham-D": (1.182, 5)},
    "osc_c010": {"off": (0.122, 5), "koop-bounded": (0.679, 0), "koop-unit": (1.785, 0), "koop-oracle-bounded": (0.223, 5),
                 "ham": (2.178, 4), "ham-D": (0.253, 5)},
    "pend_z0": {"off": (1.858, 3), "koop-bounded": (3.562, 0), "koop-unit": (6.408, 0), "ham": (1.522, 4), "ham-D": (1.522, 4)},
    "pend_z010": {"off": (0.633, 5), "koop-bounded": (1.168, 0), "koop-unit": (3.837, 0), "ham": (4.132, 0), "ham-D": (0.724, 3)},
}
# 29.11.1 PF5 row: distance ratios at K_long, cells in this order
PF_CELLS = ("osc_c0", "osc_c010", "pend_z0", "pend_z010")
PF5_OFF = (0.96, 1.04, 0.94, 0.97)
PF5_HAM = (1.00, 2.14, 1.04, 8.93)
PF_VERDICT = {"PF1": "contradicted", "PF2": "supported", "PF3": "indeterminate", "PF4": "indeterminate",
              "PF5": "indeterminate"}  # 29.11.1 printed "contradicted"; corrected in 29.13 (2026-11-30)


def _load_phaseF_read():
    spec = importlib.util.spec_from_file_location("phaseF_read", REPO / "scripts" / "phaseF_read.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(src.resolve(), dst)


def _build_base(root: Path, base: Path) -> None:
    """results_phaseF_combined/ rebuilt from the files of ``root``: the rented oscillator roots and the
    Mac pendulum root side by side under ``base/results_phaseF`` (29.11 provenance)."""
    vast = root / "results_phaseF_vast1" / "results_phaseF"
    for name in ("osc_c0", "osc_c010", "basis_rerun"):
        _link(vast / "eval" / f"{name}.csv", base / "results_phaseF" / "eval" / f"{name}.csv")
    for name in ("pend_z0", "pend_z010"):
        _link(root / "results_phaseF" / "eval" / f"{name}.csv", base / "results_phaseF" / "eval" / f"{name}.csv")
    for sub in ("phaseF_oscillators", "phaseF_oscillators_oracle", "phaseF_vicreg"):
        if (vast / sub).exists():
            _link(vast / sub, base / "results_phaseF" / sub)
    _link(root / "results_phaseF" / "phaseF_pendulum", base / "results_phaseF" / "phaseF_pendulum")
    _link(root / "results_phaseF_vast1" / "results_phaseF_basis_rerun", base / "results_phaseF_basis_rerun")


def _parse_md(md: str) -> dict:
    cells: dict = {}
    cur = None
    for line in md.splitlines():
        m = re.match(r"## (\w+) \(K_long = (\d+)\)", line)
        if m:
            cur = cells.setdefault(m.group(1), {"K": int(m.group(2)), "arms": {}, "collapse": {}, "drift": {}})
            continue
        if line.startswith("## "):
            cur = None
            continue
        if cur is None:
            continue
        m = re.match(r"\| ([\w-]+) \| (\d+) \((\d+) div\.\) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| (\d+)/(\d+) \|", line)
        if m:
            cur["arms"][m.group(1)] = {"n": int(m.group(2)), "div": int(m.group(3)), "e_h_K": float(m.group(6)),
                                       "distance": float(m.group(7)), "learns": int(m.group(12))}
            continue
        if line.startswith("- collapse at K_long"):
            for arm, word, val in re.findall(r"([\w-]+) (contracts|drifts|neither) \(([\d.]+)\)", line.split(":", 1)[1]):
                cur["collapse"][arm] = (word, float(val))
        m = re.match(r"- energy drift at K_long, ([\w-]+): ([\d.]+)", line)
        if m:
            cur["drift"][m.group(1)] = float(m.group(2))
    return cells


def check_phaseF(root: Path, workdir: Path) -> None:
    S = "3 Phase F"
    PF = _load_phaseF_read()
    # The 25 checkpoints of the platform rule and the VICReg control are model weights: they stay out of git (the
    # publication gate refuses weights) and live in the off-machine copy. Without them, those checks are skipped,
    # shown as SKIP, and every other Phase F verdict is still recomputed from the CSVs.
    has_ckpt = any(root.rglob("ckpt.pt"))
    if not has_ckpt:
        PF.e_H_27_split = lambda *args, **kw: float("nan")
    base = workdir / "combined"
    _build_base(root, base)
    # phaseF_read reads two cwd-relative paths: the 27 config under src/ and the 27 gate.json files.
    cwd = workdir / "cwd"
    cwd.mkdir()
    _link(REPO / "src", cwd / "src")
    _link(root / "results_primary_factorial", cwd / "results_primary_factorial")
    out = workdir / "out" / "reading"
    old = Path.cwd()
    os.chdir(cwd)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            PF.main([str(base), "--out", str(out)])
        rows_by_cell = {n: PF.load_eval(base, n) for n in PF_CELLS}
    finally:
        os.chdir(old)
    md = out.with_suffix(".md").read_text()
    js = json.loads(out.with_suffix(".json").read_text())
    cells = _parse_md(md)

    # arm means and positive-control counts (29.11.2)
    for cell, arms in PF_MEANS.items():
        K = cells[cell]["K"]
        for arm, (pm, plearn) in arms.items():
            got = cells[cell]["arms"].get(arm)
            if got is None:
                fail(S, f"{cell} {arm}: arm present", "missing from reading.md")
                continue
            eq(S, f"{cell} {arm}: runs, divergences (29.11: 5, 0)", (got["n"], got["div"]), (5, 0))
            num(S, f"{cell} {arm}: e_h(K_long={K}) mean (29.11.2)", got["e_h_K"], pm, 3)
            eq(S, f"{cell} {arm}: seeds that learn (29.11.2)", got["learns"], plearn)
    off_fail = sorted(r["seed"] for r in rows_by_cell["pend_z0"] if r["arm"] == "off" and r["status"] == "does_not_learn")
    eq(S, "pend_z0 off: seeds failing the positive control (29.11.2: seeds 1 and 3)", off_fail, [1, 3])
    for arm in ("koop-bounded", "koop-unit"):
        eq(S, f"{arm}: seeds that learn over the 4 cells (29.11.2: 0/20)", sum(cells[c]["arms"][arm]["learns"] for c in PF_CELLS), 0)

    # contrasts (29.11.1)
    for key, (pm, pse, pneg, ppos, pv) in PF_CONTRASTS.items():
        r = js.get(key)
        if r is None:
            fail(S, f"{key}: contrast present", "missing from reading.json")
            continue
        if pm is not None:
            num(S, f"{key}: seed-paired mean A-B at K_long", r["mean"], pm, 3)
            num(S, f"{key}: SE", r["se"], pse, 3)
        eq(S, f"{key}: seeds below/above zero", f"{r['neg']}-/{r['pos']}+", f"{pneg}-/{ppos}+")
        eq(S, f"{key}: phaseF_read verdict", r["verdict"], pv)
    for cell, arms in PF_VS_OFF.items():
        K = cells[cell]["K"]
        for arm, (pm, pse, pneg) in arms.items():
            r = PF.paired(rows_by_cell[cell], arm, "off", f"e_h_{K}")
            num(S, f"{cell}: {arm} - off mean (29.11.1 table)", r["mean"], pm, 3)
            num(S, f"{cell}: {arm} - off SE", r["se"], pse, 3)
            eq(S, f"{cell}: {arm} - off, seeds below 0", r["neg"], pneg)

    # collapse and drift (PF5, PF2)
    for i, cell in enumerate(PF_CELLS):
        num(S, f"PF5 {cell}: off distance ratio at K_long", cells[cell]["collapse"]["off"][1], PF5_OFF[i], 2)
        num(S, f"PF5 {cell}: ham distance ratio at K_long", cells[cell]["collapse"]["ham"][1], PF5_HAM[i], 2)
    eq(S, "PF1 osc_c0: koop-bounded distance ratio (29.11.1: 0.86, contracts)", cells["osc_c0"]["collapse"]["koop-bounded"], ("contracts", 0.86))
    num(S, "PF2 energy drift ham (29.11.1: 11.62)", cells["osc_c010"]["drift"]["ham"], 11.62, 2)
    num(S, "PF2 energy drift ham-D (29.11.1: 0.134)", cells["osc_c010"]["drift"]["ham-D"], 0.134, 3)

    # PF1-PF5 aggregation (written here; the rule is 29.11's prose)
    def beats(pred: str, a: str, b: str) -> str:
        v = js[f"{pred}:{a}-{b}"]["verdict"]
        return "sup" if v == f"{a} beats {b}" else "opp" if v == f"{b} beats {a}" else "ind"

    def word(cell: str, arm: str) -> str:
        return cells[cell]["collapse"][arm][0]

    def contracts(cell: str, arm: str) -> str:
        """Prediction "arm contracts": supported, opposite only if it drifts, else indeterminate."""
        w = word(cell, arm)
        return "sup" if w == "contracts" else "opp" if w == "drifts" else "ind"

    parts = {
        "PF1": [beats("PF1", "ham", "off"), beats("PF1", "koop-unit", "off"), contracts("osc_c0", "koop-bounded")],
        "PF2": [beats("PF2", "koop-bounded", "ham"), beats("PF2", "koop-bounded", "koop-unit"), beats("PF2", "ham-D", "ham"),
                "sup" if cells["osc_c010"]["drift"]["ham"] > cells["osc_c010"]["drift"]["ham-D"] > 0 else "opp"],
        "PF3": [beats("PF3", "ham", b) for b in ("koop-bounded", "koop-unit", "off")],
        "PF4": [beats("PF4", "ham-D", b) for b in ("ham", "koop-bounded", "koop-unit", "off")],
        # "off contracts": only "drifts" is the opposite word (see module docstring)
        "PF5": [contracts(c, "off") for c in PF_CELLS]
               + ["opp" if word(c, "ham") == "contracts" else "sup" for c in PF_CELLS],
    }
    for pred, p in parts.items():
        got = "supported" if all(x == "sup" for x in p) else "contradicted" if "opp" in p else "indeterminate"
        eq(S, f"{pred}: verdict by 29.11's aggregation rule (parts: {','.join(p)})", got, PF_VERDICT[pred])

    # platform rule (29.10 item 11, 29.11.4) and VICReg control (29.11.7), re-evaluated from the checkpoints
    if not has_ckpt:
        CHECKS.append({"s": S, "label": "platform rule (29.11.4) and VICReg control (29.11.7)", "pub": "(needs the 25 "
                       "checkpoints of the off-machine copy)", "got": "not run", "ok": True, "skip": True})
        return
    m = re.search(r"worst relative difference ([\d.e+-]+): platform (NOT equivalent|equivalent)", md)
    num(S, "platform rule: worst relative difference of 27's e_H on the re-runs (29.11.4: 1.65e-3)", float(m.group(1)) * 1e3, 1.65, 2)
    eq(S, "platform rule: verdict (29.11.4: not equivalent)", m.group(2), "NOT equivalent")
    off_vals = [v for k, v in js["eH"].items() if k.startswith("phaseF_vicreg:off-noVIC|")]
    eq(S, "off-noVIC re-runs of 27's mlp off: runs", len(off_vals), 5)
    num(S, "off-noVIC e_H mean on 27's split = 0.0702 (the audit's value)", float(np.mean(off_vals)), 0.0702, 4)
    pub_v = {"mlp": ("+0.1188", "0.0461", "4+/1-", "-0.65", "1.22", "27's headline stands"),
             "transformer": ("+0.1725", "0.0126", "5+/0-", "0.08", "0.23", "27's headline stands")}
    for bb, (d, se, signs, sh, shse, verdict) in pub_v.items():
        mm = re.search(rf"- {bb}: on-noVIC . off = ([+-][\d.]+) ± ([\d.]+) \((\d)\+/(\d)[^)]*\); share of 27's penalty removed = ([+-]?[\d.]+) ± ([\d.]+); \*\*(.+?)\*\*", md)
        if mm is None:
            fail(S, f"VICReg {bb}", "line not found in reading.md")
            continue
        # published to 3 decimals in 29.11.7 (+0.119 ± 0.046 and +0.173 ± 0.013)
        num(S, f"VICReg {bb}: on-noVIC - off mean (29.11.7)", float(mm.group(1)), float(d), 3)
        num(S, f"VICReg {bb}: SE (29.11.7)", float(mm.group(2)), float(se), 3)
        eq(S, f"VICReg {bb}: signs (29.11.7)", f"{mm.group(3)}+/{mm.group(4)}-", signs)
        num(S, f"VICReg {bb}: share of 27's penalty removed (29.11.7)", float(mm.group(5)), float(sh), 2)
        num(S, f"VICReg {bb}: share SE (29.11.7)", float(mm.group(6)), float(shse), 2)
        eq(S, f"VICReg {bb}: verdict (29.11.7)", mm.group(7), verdict)


# ----------------------------------------------------------------------------------------------
# 4. cell count of FINDINGS line 92
# ----------------------------------------------------------------------------------------------
SIX_ROOTS = {  # root -> (index.csv path, family of the question)
    "results_sweep_osc": "results_sweep_osc/sweep_osc_lr/index.csv",
    "results_osc_n": "results_osc_n/osc_sample_size/index.csv",
    "results_osc_delta": "results_osc_delta/osc_misspecification/index.csv",
    "results_osc_decomp": "results_osc_decomp/osc_decomp/index.csv",
    "results_osc_hfr": "results_osc_hfr/osc_hfr_regime/index.csv",
    "results_ssm_delta": "results_ssm_delta/ssm_delta/index.csv",
}
LAUNCHED = {"results_sweep_osc": 9, "results_osc_n": 45, "results_osc_delta": 60, "results_osc_decomp": 30,
            "results_osc_hfr": 20, "results_ssm_delta": 20}
COMPLETE = {"results_sweep_osc": 9, "results_osc_n": 44, "results_osc_delta": 58, "results_osc_decomp": 30,
            "results_osc_hfr": 20, "results_ssm_delta": 10}


def check_counts(root: Path) -> None:
    S = "4 cell count (FINDINGS 92)"
    launched, complete = {}, {}
    for name, rel in SIX_ROOTS.items():
        rows = list(csv.DictReader(open(root / rel)))
        launched[name] = len(rows)
        complete[name] = sum(r["status"] == "complete" for r in rows)
        eq(S, f"{name}: cells launched (index.csv rows)", launched[name], LAUNCHED[name])
        eq(S, f"{name}: cells complete", complete[name], COMPLETE[name])
    five = [r for r in SIX_ROOTS if r != "results_ssm_delta"]
    eq(S, "five mlp roots (PROTOCOL 27.0's 'existing 164 cells'): cells launched", sum(launched[r] for r in five), 164)
    # FINDINGS §4 (corrected 2026-11-30, PROTOCOL 29.13): "six earlier roots, 171 further completed cells (184 launched)"
    tl, tc = sum(launched.values()), sum(complete.values())
    CHECKS.append({"s": S, "label": "FINDINGS §4 'six earlier roots, 171 completed (184 launched)'",
                   "pub": "184 launched / 171 complete", "got": f"{tl} launched / {tc} complete",
                   "ok": (tl, tc) == (184, 171), "warn": True})


# ----------------------------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, required=True, help="folder laid out like the repo root, holding the selected files")
    ap.add_argument("--strict", action="store_true", help="also fail on the FINDINGS 92 count warning")
    a = ap.parse_args(argv)
    root = a.root.resolve()
    if not root.is_dir():
        print(f"--root {root} is not a directory", file=sys.stderr)
        return 2
    prim: dict = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, fn in (("1 primary factorial", lambda: prim.update(check_primary(root))),
                         ("2 basis root", lambda: check_basis(root, prim)),
                         ("3 Phase F", lambda: check_phaseF(root, Path(tmp))),
                         ("4 cell count (FINDINGS 92)", lambda: check_counts(root))):
            try:
                fn()
            except Exception as e:  # a section that cannot run is a failure, never a pass
                traceback.print_exc()
                fail(name, "section could not be computed", f"{type(e).__name__}: {e}")
    cur = None
    for c in CHECKS:
        if c["s"] != cur:
            cur = c["s"]
            print(f"\n== {cur}")
        flag = "SKIP" if c.get("skip") else "ok  " if c["ok"] else ("WARN" if c.get("warn") else "FAIL")
        print(f"[{flag}] {c['label']}: published {c['pub']} | recomputed {c['got']}")
    bad = [c for c in CHECKS if not c["ok"] and not c.get("warn")]
    warn = [c for c in CHECKS if not c["ok"] and c.get("warn")]
    skip = [c for c in CHECKS if c.get("skip")]
    print(f"\n{len(CHECKS)} checks: {len(CHECKS) - len(bad) - len(warn) - len(skip)} ok, {len(bad)} FAIL, "
          f"{len(warn)} WARN, {len(skip)} SKIP")
    if warn:
        print("WARN = published text that disagrees with the files (does not change the exit status unless --strict).")
    return 1 if bad or (a.strict and warn) else 0


if __name__ == "__main__":
    sys.exit(main())
