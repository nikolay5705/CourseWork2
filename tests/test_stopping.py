import numpy as np
import pytest

from src.experiments.pairs import make_pair
from src.icp import core
from src.icp.core import icp


@pytest.fixture
def pair(cloud):
    return make_pair(cloud, np.random.default_rng(5), 3000, 0.002, 0.0, 1.0, 10, 0.02)[:2]


class _Swinging:
    def __init__(self, period):
        self.shifts = [0.01] * (period - 1) + [-0.01 * (period - 1)]
        self.k = 0

    def prepare(self, S, Q):
        return None

    def step(self, ctx, X, Qm, si, qi, R):
        dt = np.array([self.shifts[self.k % len(self.shifts)], 0.0, 0.0])
        self.k += 1

        return np.eye(3), dt


@pytest.mark.parametrize("period", [2, 5, 17])
def test_cycle_is_detected(pair, monkeypatch, period):
    monkeypatch.setitem(core.VARIANTS, "p2p", _Swinging(period))
    _, _, iters, stop, _ = icp("p2p", *pair)

    assert stop == "cycle"
    assert iters == period + 1


def test_limit_is_reported(pair):
    _, _, iters, stop, _ = icp("p2p", *pair, max_iter=3)

    assert stop == "limit"
    assert iters == 3


def test_few_pairs_is_failure(pair):
    S, Q = pair

    assert icp("p2p", S + 10.0, Q)[3] == "failed"
