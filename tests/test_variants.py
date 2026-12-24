import numpy as np

import config
from src.evaluation.metrics import errors
from src.experiments.pairs import make_pair
from src.icp.core import icp


def test_clean_pair_all_variants_succeed(cloud):
    rng = np.random.default_rng(5)
    S, Q, S_clean, R_gt, t_gt, c = make_pair(cloud, rng, 8000, 0.002, 0.0, 1.0, 10, 0.02)

    for v in config.VARIANTS:
        R, t, iters, stop, ms = icp(v, S, Q)
        e_r, e_t, _ = errors(R, t, R_gt, t_gt, S_clean, c)

        assert stop == "converged", (v, stop)
        assert e_r < 2.0 and e_t < 2.0, (v, e_r, e_t)


def test_robust_beats_plane_with_outliers(cloud):
    wins = {"huber": 0, "tukey": 0}

    for seed in range(10):
        rng = np.random.default_rng(100 + seed)
        S, Q, S_clean, R_gt, t_gt, c = make_pair(cloud, rng, 8000, 0.002, 0.3, 1.0, 10, 0.02)
        base = errors(*icp("p2plane", S, Q)[:2], R_gt, t_gt, S_clean, c)[0]

        for v in wins:
            er = errors(*icp(v, S, Q)[:2], R_gt, t_gt, S_clean, c)[0]
            wins[v] += er < base

    assert wins["huber"] >= 8

    assert wins["tukey"] >= 8
