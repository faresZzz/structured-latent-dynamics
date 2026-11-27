"""Fig PF -- Phase F: three figures read from ``results_phaseF_combined/``.

PROTOCOL.md section 29.11 is the source of every number these figures show. The
module only re-plots what ``results_phaseF/eval/<cell>.{csv,json}`` already
hold; it computes seed means, standard errors and the eigenvalues of the learned
friction ``D = L L^T`` and nothing else.

- ``figPF1_long_horizon``  -- e_h at K_long, five seeds per arm, per cell;
- ``figPF2_error_growth``  -- e_h(t) over the rollout, mean +- 1 SE over seeds;
- ``figPF3_learned_friction`` -- eigenvalues of the learned ``D`` of the ``ham-D`` arm.

torch is imported lazily and only to read ``ckpt.pt`` / to name arms
(``sld.experiments.phasef_arms``); everything that computes is numpy.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import yaml

from sld.viz.style import (
    INK_FAINT,
    INK_MUTED,
    INK_PRIMARY,
    PHASEF_ARM_COLORS,
    apply_style,
    save_fig,
    write_sidecar_csv,
)

DEFAULT_ROOT = "results_phaseF_combined"
DEFAULT_OUT_DIR = "assets"

CELLS: tuple[str, ...] = ("osc_c0", "osc_c010", "pend_z0", "pend_z010")
K_LONG = {"osc_c0": 346, "osc_c010": 346, "pend_z0": 301, "pend_z010": 301}
CELL_TITLES = {
    "osc_c0": "Coupled oscillators, undamped (c = 0)",
    "osc_c010": "Coupled oscillators, damped (c = 0.1)",
    "pend_z0": "Pendulum, undamped (ζ = 0)",
    "pend_z010": "Pendulum, damped (ζ = 0.1)",
}
CELL_SHORT = {
    "osc_c0": "Oscillators\nc = 0",
    "osc_c010": "Oscillators\nc = 0.1",
    "pend_z0": "Pendulum\nζ = 0",
    "pend_z010": "Pendulum\nζ = 0.1",
}
# True linear friction per cell: c / m = c on the oscillators, 2 zeta omega0 on the pendulum.
OMEGA0 = float(np.sqrt(9.81))
TRUE_FRICTION = {"osc_c0": 0.0, "osc_c010": 0.1, "pend_z0": 0.0, "pend_z010": 2 * 0.1 * OMEGA0}
FRICTION_DIM = {"osc_c0": 2, "osc_c010": 2, "pend_z0": 1, "pend_z010": 1}

ARM_ORDER: tuple[str, ...] = ("off", "koop-bounded", "koop-unit", "koop-oracle", "ham", "ham-D")
ARM_NAMES = {
    "off": "free MLP (off)",
    "koop-bounded": "Koopman, r ≤ 1",
    "koop-unit": "Koopman, r = 1",
    "koop-oracle": "Koopman, basis given",
    "ham": "Hamiltonian",
    "ham-D": "Hamiltonian + friction",
}
_RAW_TO_DISPLAY = {
    "off": "off",
    "koop-bounded": "koop-bounded",
    "koop-unit": "koop-unit",
    "koop-oracle-unit": "koop-oracle",
    "koop-oracle-bounded": "koop-oracle",
    "ham": "ham",
    "ham-D": "ham-D",
}
SOURCE = "Source: PROTOCOL.md §29.11, results_phaseF_combined/ (five seeds per arm)."


# --- pure functions -------------------------------------------------------------


def display_arm(raw_arm: str) -> str | None:
    """Display slot of a 29.2 arm name, or ``None`` for arms the figures ignore."""
    return _RAW_TO_DISPLAY.get(raw_arm)


def long_horizon_rows(cell: str, runs: list[dict], k_long: int) -> list[dict]:
    """One row per run of ``cell``: ``runs`` holds ``arm``, ``seed``, ``status``,
    ``e_h_long``. Arms outside the display set are dropped; order is
    (ARM_ORDER, seed)."""
    rows = []
    for r in runs:
        arm = display_arm(r["arm"])
        if arm is None:
            continue
        rows.append(
            {
                "cell": cell,
                "arm": arm,
                "seed": int(r["seed"]),
                "K_long": k_long,
                "e_h_K_long": float(r["e_h_long"]),
                "gate_status": r["status"],
            }
        )
    rows.sort(key=lambda x: (ARM_ORDER.index(x["arm"]), x["seed"]))
    return rows


def aggregate_curves(cell: str, runs: list[dict]) -> list[dict]:
    """Per arm and step: mean over seeds and SE = std(ddof=1)/sqrt(n).
    ``runs`` holds ``arm``, ``seed``, ``curve`` (e_h at step 1..K). A run is only
    ever averaged with runs of the same arm of this one cell."""
    by_arm: dict[str, list[np.ndarray]] = {}
    for r in runs:
        arm = display_arm(r["arm"])
        if arm is not None:
            by_arm.setdefault(arm, []).append(np.asarray(r["curve"], dtype=float))
    rows = []
    for arm in ARM_ORDER:
        if arm not in by_arm:
            continue
        stack = np.stack(by_arm[arm])
        n = stack.shape[0]
        mean = stack.mean(axis=0)
        se = stack.std(axis=0, ddof=1) / np.sqrt(n) if n > 1 else np.full(stack.shape[1], np.nan)
        for t in range(stack.shape[1]):
            rows.append(
                {"cell": cell, "arm": arm, "step": t + 1, "mean": float(mean[t]), "se": float(se[t]), "n": n}
            )
    return rows


def friction_eigenvalues(l_entries, n: int) -> np.ndarray:
    """Eigenvalues (ascending) of ``D = L L^T``, ``L`` lower triangular with the
    ``n(n+1)/2`` entries of ``l_entries`` placed at ``tril_indices(n, n)`` (row-major)."""
    entries = np.asarray(l_entries, dtype=float).ravel()
    if entries.size != n * (n + 1) // 2:
        raise ValueError(f"L_entries has {entries.size} entries, expected {n * (n + 1) // 2} for n={n}")
    L = np.zeros((n, n))
    rows, cols = np.tril_indices(n)
    L[rows, cols] = entries
    return np.linalg.eigvalsh(L @ L.T)


def friction_rows(cell: str, per_seed_entries: dict[int, object], n: int, true_value: float) -> list[dict]:
    rows = []
    for seed in sorted(per_seed_entries):
        for i, ev in enumerate(friction_eigenvalues(per_seed_entries[seed], n)):
            rows.append(
                {"cell": cell, "seed": seed, "eig_index": i, "eigenvalue": float(ev), "true_value": true_value}
            )
    return rows


# --- loading --------------------------------------------------------------------


def _check_root(root: str | Path) -> Path:
    root = Path(root)
    if not (root / "results_phaseF" / "eval").is_dir():
        raise FileNotFoundError(
            f"{root}: no results_phaseF/eval/ here -- the Phase F evaluation roots are gitignored; "
            "fetch or link them first (PROTOCOL.md 29.11 provenance)"
        )
    return root


def merge_oracle_runs(runs: list[dict], extra: list[dict]) -> list[dict]:
    """``runs`` plus the ``koop-oracle-*`` runs of ``extra`` and nothing else.

    osc_c010's oracle arm lives in ``basis_rerun`` (PROTOCOL 29.11.1), which also
    repeats ``off`` and ``koop-bounded`` runs already in the cell's own file;
    taking only the oracle arm keeps those from being counted twice."""
    return runs + [r for r in extra if r["arm"].startswith("koop-oracle")]


def _load_runs(root: Path, cell: str, stem: str | None = None) -> list[dict]:
    """Runs of ``cell`` with arm, seed, status, e_h at K_long, and the full curve.
    ``stem`` is the eval file name (default: the cell's own); osc_c010 also gets
    the oracle runs of ``basis_rerun`` merged in."""
    from sld.experiments.phasef_arms import arm_of

    ev = root / "results_phaseF" / "eval"
    k = K_LONG[cell]
    name = stem or cell
    curves = json.loads((ev / f"{name}.json").read_text())["e_h_curves"]
    runs = []
    with (ev / f"{name}.csv").open() as f:
        for r in csv.DictReader(f):
            cfg = yaml.safe_load((root / r["run_dir"] / "config.yaml").read_text())
            runs.append(
                {
                    "run_dir": r["run_dir"],
                    "arm": arm_of(cfg),
                    "seed": int(cfg["seed"]),
                    "status": r["status"],
                    "e_h_long": float(r[f"e_h_{k}"]),
                    "curve": curves[r["run_dir"]],
                }
            )
    if stem is None and cell == "osc_c010":
        runs = merge_oracle_runs(runs, _load_runs(root, cell, "basis_rerun"))
    return runs


def _load_friction(root: Path, runs: list[dict]) -> dict[int, np.ndarray]:
    import torch

    out = {}
    for r in runs:
        if r["arm"] != "ham-D":
            continue
        ck = torch.load(root / r["run_dir"] / "ckpt.pt", map_location="cpu", weights_only=False)
        found = [t for k, t in _walk(ck) if k.endswith("L_entries")]
        if len(found) != 1:
            raise ValueError(f"{r['run_dir']}: expected one L_entries tensor, found {len(found)}")
        out[r["seed"]] = found[0].detach().cpu().numpy()
    return out


def _walk(obj, prefix=""):
    import torch

    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk(v, f"{prefix}/{k}")
    elif torch.is_tensor(obj):
        yield prefix, obj


# --- plotting -------------------------------------------------------------------


def _suptitle(fig, title: str, caption: str) -> None:
    fig.suptitle(title, fontsize=13, color=INK_PRIMARY, x=0.01, ha="left", y=0.995)
    fig.text(0.01, 0.005, caption, fontsize=8, color=INK_MUTED, ha="left", va="top", wrap=True)


def make_figPF1(root: str | Path = DEFAULT_ROOT, out: str | Path = f"{DEFAULT_OUT_DIR}/figPF1_long_horizon.png") -> str:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter

    root = _check_root(root)
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.4), sharey=False)
    all_rows: list[dict] = []
    rng = np.random.default_rng(0)
    for ax, cell in zip(axes.ravel(), CELLS, strict=True):
        rows = long_horizon_rows(cell, _load_runs(root, cell), K_LONG[cell])
        all_rows += rows
        arms = [a for a in ARM_ORDER if any(r["arm"] == a for r in rows)]
        for x, arm in enumerate(arms):
            sub = [r for r in rows if r["arm"] == arm]
            vals = np.array([r["e_h_K_long"] for r in sub])
            jit = rng.uniform(-0.12, 0.12, len(sub))
            for r, j in zip(sub, jit, strict=True):
                learns = r["gate_status"] == "learns"
                c = PHASEF_ARM_COLORS[arm]
                ax.scatter(x + j, r["e_h_K_long"], s=34, zorder=3,
                           facecolor=c if learns else "white", edgecolor=c, linewidth=1.4)
            ax.hlines(vals.mean(), x - 0.28, x + 0.28, color=INK_PRIMARY, linewidth=2, zorder=4)
        off = [r["e_h_K_long"] for r in rows if r["arm"] == "off"]
        ax.axhline(np.mean(off), color=INK_MUTED, linestyle="--", linewidth=1, zorder=1)
        ax.annotate("free MLP mean", xy=(0.42, np.mean(off)), xycoords="data",
                    xytext=(0, 3), textcoords="offset points", ha="left", va="bottom",
                    fontsize=7.5, color=INK_MUTED)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}" if v / 10 ** np.floor(np.log10(v)) in (2, 5) else ""))
        ax.tick_params(axis="y", which="minor", labelsize=7, labelcolor=INK_MUTED)
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels([ARM_NAMES[a].replace(", ", ",\n").replace(" + ", "\n+ ").replace(" (", "\n(")
                            for a in arms], fontsize=7)
        ax.set_xlim(-0.6, len(arms) - 0.4)
        ax.set_title(f"{CELL_TITLES[cell]}   (K = {K_LONG[cell]})", fontsize=10, loc="left", color=INK_PRIMARY)
        ax.set_ylabel("e_h at K  (log; lower is better)", fontsize=8.5)
        ax.grid(axis="x", visible=False)
    handles = [
        Line2D([], [], marker="o", linestyle="", markerfacecolor=INK_MUTED, markeredgecolor=INK_MUTED,
               label="seed passes the gate (\"learns\")"),
        Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor=INK_MUTED,
               label="seed does not pass the gate"),
        Line2D([], [], color=INK_PRIMARY, linewidth=2, label="seed mean"),
    ]
    fig.legend(handles=handles, loc="upper right", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.99, 0.985))
    _suptitle(fig, "Long-horizon rollout error, five seeds per arm",
              "Each dot is one training seed: e_h after K rollout steps from the evaluation set, lower is better. "
              "Hollow dots: the run's gate verdict is not \"learns\".\n" + SOURCE)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    save_fig(fig, out)
    plt.close(fig)
    out = Path(out)
    return write_sidecar_csv(all_rows, ["cell", "arm", "seed", "K_long", "e_h_K_long", "gate_status"],
                             out.with_suffix(".csv"))


def _spread_labels(ys: list[float], min_gap: float, lo: float, hi: float) -> list[float]:
    """Push label positions (log10 units) apart so none is closer than ``min_gap``,
    moving neighbours symmetrically and keeping everything inside [lo, hi]."""
    out = np.array(ys, dtype=float)
    order = np.argsort(out)
    for _ in range(200):
        moved = False
        for a, b in zip(order[:-1], order[1:], strict=True):
            d = out[b] - out[a]
            if d < min_gap - 1e-9:
                push = (min_gap - d) / 2
                out[a] -= push
                out[b] += push
                moved = True
        out = np.clip(out, lo, hi)
        if not moved:
            break
    return out.tolist()


def make_figPF2(root: str | Path = DEFAULT_ROOT, out: str | Path = f"{DEFAULT_OUT_DIR}/figPF2_error_growth.png") -> str:
    import matplotlib.pyplot as plt

    root = _check_root(root)
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6))
    all_rows: list[dict] = []
    for ax, cell in zip(axes.ravel(), CELLS, strict=True):
        rows = aggregate_curves(cell, _load_runs(root, cell))
        all_rows += rows
        k = K_LONG[cell]
        ends = {}
        for arm in ARM_ORDER:
            sub = [r for r in rows if r["arm"] == arm]
            if not sub:
                continue
            t = np.array([r["step"] for r in sub])
            m = np.array([r["mean"] for r in sub])
            se = np.array([r["se"] for r in sub])
            c = PHASEF_ARM_COLORS[arm]
            ax.plot(t, m, color=c, linewidth=1.8, zorder=3)
            ax.fill_between(t, np.maximum(m - se, 1e-6), m + se, color=c, alpha=0.2, linewidth=0, zorder=2)
            ends[arm] = m[-1]
        ax.axvline(25, color=INK_MUTED, linestyle=":", linewidth=1)
        ax.annotate("training window", xy=(25, 1), xycoords=("data", "axes fraction"), xytext=(3, -3),
                    textcoords="offset points", ha="left", va="top", fontsize=7.5, color=INK_MUTED)
        ax.set_yscale("log")
        ax.set_xlim(0, k * 1.0)
        ymin, ymax = ax.get_ylim()
        span = np.log10(ymax) - np.log10(ymin)
        lab = _spread_labels([np.log10(v) for v in ends.values()], 0.065 * span,
                             np.log10(ymin) + 0.03 * span, np.log10(ymax) - 0.03 * span)
        for (arm, v), ly in zip(ends.items(), lab, strict=True):
            ax.annotate(
                ARM_NAMES[arm], xy=(k, v), xycoords="data", xytext=(k * 1.03, 10**ly), textcoords="data",
                fontsize=7.5, color=INK_PRIMARY, va="center", annotation_clip=False,
                arrowprops={"arrowstyle": "-", "color": INK_FAINT, "linewidth": 0.6, "shrinkA": 0, "shrinkB": 1})
            ax.plot([k], [v], "o", color=PHASEF_ARM_COLORS[arm], markersize=4, zorder=4, clip_on=False)
        ax.set_ylim(ymin, ymax)
        ax.set_title(CELL_TITLES[cell], fontsize=10, loc="left", color=INK_PRIMARY)
        ax.set_xlabel("rollout step", fontsize=8.5)
        ax.set_ylabel("e_h(t)  (log; lower is better)", fontsize=8.5)
        ax.margins(x=0)
    _suptitle(fig, "Rollout error growth, mean over five seeds",
              "Line: mean over seeds of e_h at each rollout step; band: ±1 standard error (std with ddof = 1, "
              "over √n). Lower is better.\n" + SOURCE)
    fig.tight_layout(rect=(0, 0.045, 0.99, 0.96))
    fig.subplots_adjust(right=0.80, wspace=0.62)
    save_fig(fig, out)
    plt.close(fig)
    out = Path(out)
    return write_sidecar_csv(all_rows, ["cell", "arm", "step", "mean", "se", "n"], out.with_suffix(".csv"))


def make_figPF3(root: str | Path = DEFAULT_ROOT, out: str | Path = f"{DEFAULT_OUT_DIR}/figPF3_learned_friction.png") -> str:
    import matplotlib.pyplot as plt

    root = _check_root(root)
    apply_style()
    fig, ax = plt.subplots(figsize=(8, 5))
    all_rows: list[dict] = []
    rng = np.random.default_rng(0)
    c = PHASEF_ARM_COLORS["ham-D"]
    for x, cell in enumerate(CELLS):
        runs = _load_runs(root, cell)
        rows = friction_rows(cell, _load_friction(root, runs), FRICTION_DIM[cell], TRUE_FRICTION[cell])
        all_rows += rows
        xs = x + rng.uniform(-0.1, 0.1, len(rows))
        ax.scatter(xs, [r["eigenvalue"] for r in rows], s=34, color=c, edgecolor=INK_PRIMARY,
                   linewidth=0.6, zorder=3)
        ax.hlines(TRUE_FRICTION[cell], x - 0.3, x + 0.3, color=INK_PRIMARY, linewidth=1.6, zorder=4)
        ax.annotate("true friction" if x == 0 else f"{TRUE_FRICTION[cell]:.3g}",
                    xy=(x + 0.3, TRUE_FRICTION[cell]), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK_PRIMARY)
    ax.set_xticks(range(len(CELLS)))
    ax.set_xticklabels([CELL_SHORT[cell] for cell in CELLS])
    ax.set_xlim(-0.6, len(CELLS) - 0.4)
    ax.set_ylabel("eigenvalue of learned D = L Lᵀ", fontsize=9)
    ax.grid(axis="x", visible=False)
    _suptitle(fig, "Friction learned by the Hamiltonian + friction arm",
              "Dots: eigenvalues of the learned D = L Lᵀ read from each seed's checkpoint (one dot per seed and "
              "eigenvalue); bars: the system's true friction.\n" + SOURCE)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    save_fig(fig, out)
    plt.close(fig)
    out = Path(out)
    return write_sidecar_csv(all_rows, ["cell", "seed", "eig_index", "eigenvalue", "true_value"],
                             out.with_suffix(".csv"))


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    a = ap.parse_args()
    d = Path(a.out_dir)
    for name, fn in (("figPF1_long_horizon", make_figPF1), ("figPF2_error_growth", make_figPF2),
                     ("figPF3_learned_friction", make_figPF3)):
        digest = fn(a.root, d / f"{name}.png")
        print(f"{name}: sidecar sha256 {digest}")


if __name__ == "__main__":
    main()
