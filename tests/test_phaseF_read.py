"""Phase F reading rule (PROTOCOL 29.4), checked on the real functions of scripts/phaseF_read.py and on defective
copies that must fail (audit of 2026-11-30: the script that renders the Phase F verdicts had no test)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("phaseF_read", ROOT / "scripts/phaseF_read.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)


def rows_from(a_vals, b_vals, key="e_h_346"):
    rows = [{"arm": "A", "seed": s, key: str(v)} for s, v in enumerate(a_vals)]
    rows += [{"arm": "B", "seed": s, key: str(v)} for s, v in enumerate(b_vals)]
    return rows


# ------------------------------------------------------------------ paired verdict (29.4)

def paired_three_of_five(rows, a, b, key):
    """Mutant: 3 of 5 negative seeds are enough."""
    out = R.paired(rows, a, b, key)
    d = np.array(out["diffs"])
    if d.mean() < 0 and (d < 0).sum() >= 3:
        out["verdict"] = f"{a} beats {b}"
    return out


def paired_sign_flipped(rows, a, b, key):
    """Mutant: the winner named from the wrong sign (a lower error read as a loss)."""
    out = R.paired(rows, a, b, key)
    swap = {f"{a} beats {b}": f"{b} beats {a}", f"{b} beats {a}": f"{a} beats {b}"}
    out["verdict"] = swap.get(out["verdict"], out["verdict"])
    return out


def check_paired(fn):
    k = "e_h_346"
    # 5 of 5 lower for A
    assert fn(rows_from([1, 1, 1, 1, 1], [2, 2, 2, 2, 2]), "A", "B", k)["verdict"] == "A beats B"
    # 4 of 5 lower, mean negative
    assert fn(rows_from([1, 1, 1, 1, 3], [2, 2, 2, 2, 2]), "A", "B", k)["verdict"] == "A beats B"
    # 3 of 5 lower, mean negative: indeterminate under 29.4
    assert fn(rows_from([1, 1, 1, 3, 3], [2.5, 2.5, 2.5, 2, 2]), "A", "B", k)["verdict"] == "indeterminate"
    # 4 of 5 lower but mean positive (one large loss): indeterminate
    assert fn(rows_from([1.9, 1.9, 1.9, 1.9, 9], [2, 2, 2, 2, 2]), "A", "B", k)["verdict"] == "indeterminate"
    # the symmetric case
    assert fn(rows_from([3, 3, 3, 3, 3], [2, 2, 2, 2, 2]), "A", "B", k)["verdict"] == "B beats A"
    # unpaired seeds are dropped
    rows = rows_from([1, 1, 1, 1, 1], [2, 2, 2, 2, 2]) + [{"arm": "A", "seed": 7, k: "0"}]
    assert fn(rows, "A", "B", k)["n"] == 5


def test_paired_real():
    check_paired(R.paired)


@pytest.mark.parametrize("mutant", [paired_three_of_five, paired_sign_flipped])
def test_paired_mutants(mutant):
    with pytest.raises(AssertionError):
        check_paired(mutant)


# ------------------------------------------------------------------ collapse word (29.4)

def collapse_any_seed(rows, arm, K):
    """Mutant: contracts on the mean alone, without the 4-of-5 condition."""
    x = np.array([float(r[f"distance_{K}"]) for r in rows if r["arm"] == arm])
    return f"contracts ({x.mean():.2f})" if x.mean() < 0.9 else R.collapse_word(rows, arm, K)


def check_collapse(fn):
    K = 346

    def mk(xs):
        return [{"arm": "off", f"distance_{K}": str(x)} for x in xs]

    assert fn(mk([0.5, 0.6, 0.7, 0.8, 0.9]), "off", K).startswith("contracts")
    assert fn(mk([1.2, 1.3, 1.4, 1.5, 0.9]), "off", K).startswith("drifts")
    # mean below 0.9 but only 3 seeds below 1: neither
    assert fn(mk([0.1, 0.2, 0.3, 1.05, 1.1]), "off", K).startswith("neither")
    assert fn([], "off", K) == "n/a"


def test_collapse_real():
    check_collapse(R.collapse_word)


def test_collapse_any_seed_mutant():
    with pytest.raises(AssertionError):
        check_collapse(collapse_any_seed)
