import numpy as np
import pytest

from commitment import predict_online
from example import TRAIN, clear, replay
from market import load_market


def test_sample():
    m = load_market()
    for x in (m.load, m.renewable, m.coal, m.gas, m.online):
        assert x.shape == (840, 2)
        assert np.isfinite(x).all() and (x >= 0).all()
    assert (m.online <= m.gas).all()


def test_no_holdout_label_leakage():
    m = load_market()
    expected = predict_online(m, TRAIN)
    m.online[TRAIN:] = np.nan
    for actual, target in zip(predict_online(m, TRAIN), expected):
        np.testing.assert_allclose(actual, target)
        assert ((0 <= actual) & (actual <= m.gas)).all()


def test_replay():
    m = load_market()
    _, ridge = predict_online(m, TRAIN)
    results = replay(m, ridge)
    assert len(results) == 168
    for t, r in enumerate(results, TRAIN):
        assert r.q.sum() == pytest.approx(m.load[t].sum())
        assert r.flows[0] == pytest.approx(r.q[0] - m.load[t, 0])
        assert abs(r.flows[0]) <= 3000.00001


def solve(limit=30., load=(50., 50.), gas=(120., 120.)):
    return clear(np.array(load), np.zeros(2), np.zeros(2), np.array(gas), limit)


def test_congested():
    r = solve()
    np.testing.assert_allclose(r.q, [80, 20])
    np.testing.assert_allclose(r.lmp, [35, 45])
    assert r.total_cost == pytest.approx(80 * 35 + 20 * 45)


def test_uncongested():
    r = solve(limit=100.)
    np.testing.assert_allclose(r.q, [100, 0])
    np.testing.assert_allclose(r.lmp, [35, 35])


def test_reverse_flow():
    r = solve(gas=(40., 120.))
    np.testing.assert_allclose(r.flows, [-10])


def test_gas_shortage():
    r = solve(gas=(120., 16.))
    assert r.lmp[1] == pytest.approx(150)
    assert r.total_cost == pytest.approx(80 * 35 + 16 * 45 + 4 * 150)


def test_duals_against_cost_changes():
    r = solve()
    assert r.total_cost - solve(limit=31).total_cost == pytest.approx(r.mu[0])
    for i in range(2):
        load = [50., 50.]
        load[i] += 1
        assert solve(load=load).total_cost - r.total_cost == pytest.approx(r.lmp[i])
