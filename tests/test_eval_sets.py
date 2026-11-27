"""PROTOCOL 29.2's evaluation sets: deterministic, hashed like training data, seeds disjoint."""

import numpy as np
import pytest

import sld.data.eval_sets as es


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(es, "N_EPISODES", 2)
    return es


def test_eval_set_is_deterministic_and_carries_its_jacobians(small):
    a, b = small.build_eval_set("pend_z010"), small.build_eval_set("pend_z010")
    assert a["hash"] == b["hash"] and np.array_equal(a["z_true"], b["z_true"])
    assert a["z_true"].shape[1] >= a["K_long"] + 2  # x_{-1}, x_0, then K_long steps
    assert set(a["J_true"]) == {25, 70, a["K_long"]}


def test_eval_seeds_are_disjoint_from_training_seeds():
    assert not {spec[3] for spec in es.EVAL_SPECS.values()} & es.training_seeds()


def test_a_colliding_seed_is_refused(small, monkeypatch):
    """Negative: an evaluation seed equal to a training seed must be refused."""
    factory, dt, K, _ = es.EVAL_SPECS["pend_z010"]
    monkeypatch.setitem(es.EVAL_SPECS, "pend_z010", (factory, dt, K, 0))  # 0 is 27's data seed
    with pytest.raises(AssertionError, match="collides"):
        small.build_eval_set("pend_z010")
