"""Tests for ``sld.viz.figPF_phaseF`` -- PROTOCOL.md section 29.11's three figures.

Only the pure functions are tested, on small synthetic inputs (the real roots are
gitignored). Each has a positive test (the right answer) and a negative test that
a realistic wrong implementation fails: the wrong value is computed in the test
and shown to differ from the expected one, so the positive assertion cannot pass
by accident. The mutants named in the comments were also run against the real
code (see the report of the session that wrote this file).
"""

from __future__ import annotations

import numpy as np
import pytest

from sld.viz.figPF_phaseF import (
    ARM_ORDER,
    aggregate_curves,
    friction_eigenvalues,
    friction_rows,
    long_horizon_rows,
    make_figPF1,
    make_figPF2,
    make_figPF3,
    merge_oracle_runs,
)


def _run(arm, seed, status="learns", e_h_long=1.0, curve=(1.0, 2.0)):
    return {"arm": arm, "seed": seed, "status": status, "e_h_long": e_h_long, "curve": list(curve)}


# --- long-horizon rows ------------------------------------------------------------


def test_long_horizon_rows_maps_arms_orders_and_keeps_status():
    runs = [
        _run("ham-D", 1, "does_not_learn", 0.5),
        _run("koop-oracle-unit", 0, "learns", 0.06),
        _run("off", 1, "learns", 0.2),
        _run("off", 0, "learns", 0.3),
        _run("off-noVIC", 0, "learns", 9.0),  # not a display arm: dropped
    ]
    rows = long_horizon_rows("osc_c0", runs, 346)
    assert [(r["arm"], r["seed"]) for r in rows] == [
        ("off", 0), ("off", 1), ("koop-oracle", 0), ("ham-D", 1),
    ]
    assert all(r["cell"] == "osc_c0" and r["K_long"] == 346 for r in rows)
    assert rows[-1]["gate_status"] == "does_not_learn" and rows[-1]["e_h_K_long"] == 0.5
    assert rows[0]["e_h_K_long"] == 0.3  # seed 0's value stays with seed 0


def test_long_horizon_rows_negative_wrong_variants_would_differ():
    runs = [_run("off", 1, e_h_long=0.2), _run("off", 0, e_h_long=0.3)]
    rows = long_horizon_rows("pend_z0", runs, 301)
    # wrong: file order instead of seed order; wrong: the other oracle name left unmapped
    assert [r["seed"] for r in rows] != [r["seed"] for r in runs]
    assert {r["arm"] for r in long_horizon_rows("x", [_run("koop-oracle-bounded", 0)], 1)} == {"koop-oracle"}
    assert "off-noVIC" not in {r["arm"] for r in long_horizon_rows("x", [_run("off-noVIC", 0)], 1)}


# --- curve aggregation ------------------------------------------------------------


def test_aggregate_curves_mean_and_se_use_ddof_1():
    runs = [_run("off", s, curve=[v, 10 * v]) for s, v in enumerate([1.0, 2.0, 3.0])]
    rows = aggregate_curves("osc_c0", runs)
    assert [r["step"] for r in rows] == [1, 2]
    assert rows[0]["mean"] == pytest.approx(2.0)
    assert rows[0]["se"] == pytest.approx(1.0 / np.sqrt(3))  # std(ddof=1) = 1
    assert rows[1]["se"] == pytest.approx(10.0 / np.sqrt(3))
    assert all(r["n"] == 3 and r["arm"] == "off" and r["cell"] == "osc_c0" for r in rows)


def test_aggregate_curves_negative_ddof0_and_wrong_n_are_not_equal():
    x = np.array([1.0, 2.0, 3.0])
    ddof0 = x.std(ddof=0) / np.sqrt(3)
    assert ddof0 != pytest.approx(1.0 / np.sqrt(3))  # the biased SE is a different number
    rows = aggregate_curves("c", [_run("off", s, curve=[v]) for s, v in enumerate(x)])
    assert rows[0]["se"] != pytest.approx(ddof0)
    assert rows[0]["se"] != pytest.approx(x.std(ddof=1))  # SE is not the std either


def test_aggregate_curves_arms_do_not_leak_between_cells():
    a = aggregate_curves("A", [_run("off", 0, curve=[1.0]), _run("off", 1, curve=[3.0])])
    b = aggregate_curves("B", [_run("off", 0, curve=[100.0]), _run("off", 1, curve=[300.0])])
    a_again = aggregate_curves("A", [_run("off", 0, curve=[1.0]), _run("off", 1, curve=[3.0])])
    assert a[0]["mean"] == pytest.approx(2.0) and b[0]["mean"] == pytest.approx(200.0)
    assert a_again == a and a[0]["n"] == 2  # a call after B's is unchanged: no shared state
    # negative: pooling the two cells would give another mean and n
    pooled = np.mean([1.0, 3.0, 100.0, 300.0])
    assert pooled != pytest.approx(a[0]["mean"])


def test_aggregate_curves_skips_absent_arms_and_orders_like_arm_order():
    rows = aggregate_curves("c", [_run("ham", 0), _run("ham", 1), _run("off", 0), _run("off", 1)])
    arms = [r["arm"] for r in rows]
    assert sorted(set(arms), key=ARM_ORDER.index) == ["off", "ham"]
    assert "koop-unit" not in arms


# --- friction eigenvalues ---------------------------------------------------------


def test_friction_eigenvalues_n1_is_l_squared():
    assert friction_eigenvalues([0.7773], 1) == pytest.approx([0.7773**2])


def test_friction_eigenvalues_n2_tril_row_major():
    # entries (a, b, c) -> L = [[a, 0], [b, c]]; D = L L^T = [[1, 2], [2, 13]]
    ev = friction_eigenvalues([1.0, 2.0, 3.0], 2)
    assert ev == pytest.approx([7 - np.sqrt(40), 7 + np.sqrt(40)])
    assert list(ev) == sorted(ev)


def test_friction_eigenvalues_negative_wrong_orderings_and_formulas_differ():
    good = friction_eigenvalues([1.0, 2.0, 3.0], 2)
    # wrong: diagonal-first fill (a, c, b) -> L = [[1,0],[3,2]]
    L = np.array([[1.0, 0.0], [3.0, 2.0]])
    assert not np.allclose(np.linalg.eigvalsh(L @ L.T), good)
    # wrong: eigenvalues of L itself instead of L L^T
    assert not np.allclose(sorted([1.0, 3.0]), good)
    # wrong: squaring the entries instead of D = L L^T
    assert not np.allclose(sorted(np.array([1.0, 3.0]) ** 2), good)


def test_friction_eigenvalues_rejects_wrong_size():
    with pytest.raises(ValueError):
        friction_eigenvalues([1.0, 2.0], 2)


def test_friction_rows_fields_and_seed_order():
    rows = friction_rows("osc_c010", {1: [1.0, 0.0, 1.0], 0: [2.0, 0.0, 2.0]}, 2, 0.1)
    assert [(r["seed"], r["eig_index"]) for r in rows] == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert [r["eigenvalue"] for r in rows[:2]] == pytest.approx([4.0, 4.0])
    assert all(r["true_value"] == 0.1 and r["cell"] == "osc_c010" for r in rows)


# --- oracle merge (osc_c010 / basis_rerun) -------------------------------------------


def test_merge_oracle_runs_adds_only_the_oracle_arm():
    base = [_run("off", 0, e_h_long=0.1), _run("koop-bounded", 0, e_h_long=0.7)]
    extra = [
        _run("off", 0, e_h_long=0.1),
        _run("koop-bounded", 0, e_h_long=0.7),
        _run("koop-oracle-bounded", 0, e_h_long=0.1873),
        _run("koop-oracle-bounded", 1, e_h_long=0.2931),
    ]
    rows = long_horizon_rows("osc_c010", merge_oracle_runs(base, extra), 346)
    arms = [r["arm"] for r in rows]
    assert arms.count("koop-oracle") == 2 and arms.count("off") == 1 and arms.count("koop-bounded") == 1
    assert [r["e_h_K_long"] for r in rows if r["arm"] == "koop-oracle"] == [0.1873, 0.2931]
    curves = aggregate_curves("osc_c010", merge_oracle_runs(base, extra))
    assert {r["n"] for r in curves if r["arm"] == "off"} == {1}


def test_merge_oracle_runs_negative_naive_concat_would_double_arms():
    base = [_run("off", 0), _run("koop-bounded", 0)]
    extra = [_run("off", 0), _run("koop-bounded", 0), _run("koop-oracle-bounded", 0)]
    naive = long_horizon_rows("c", base + extra, 346)
    assert [r["arm"] for r in naive].count("off") == 2  # what the merge must not do
    merged = long_horizon_rows("c", merge_oracle_runs(base, extra), 346)
    assert [r["arm"] for r in merged].count("off") == 1
    assert merge_oracle_runs(base, [_run("koop-oracle-unit", 3)])[-1]["arm"] == "koop-oracle-unit"
    assert merge_oracle_runs(base, [_run("ham", 3)]) == base


# --- absent root ------------------------------------------------------------------


@pytest.mark.parametrize("fn", [make_figPF1, make_figPF2, make_figPF3])
def test_make_functions_raise_on_absent_root(fn, tmp_path):
    with pytest.raises(FileNotFoundError, match="results_phaseF/eval"):
        fn(tmp_path / "nope", tmp_path / "out.png")
    assert not (tmp_path / "out.png").exists()
