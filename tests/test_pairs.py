import numpy as np

from src.experiments.pairs import make_pair
from src.evaluation.metrics import effective_translation, errors


def rows_set(A):
    return set(map(tuple, np.round(A, 12)))


def test_disjoint_and_ground_truth(cloud):
    rng = np.random.default_rng(0)
    S, Q, S_clean, R_gt, t_gt, c = make_pair(cloud, rng, 5000, 0.0, 0.0, 1.0, 10, 0.02)
    t_eff = effective_translation(R_gt, t_gt, c)
    back = S_clean @ R_gt.T + t_eff

    assert not (rows_set(back) & rows_set(Q))
    from scipy.spatial import cKDTree
    d, _ = cKDTree(cloud).query(back)

    assert d.max() < 1e-9

    assert not (rows_set(S_clean) & rows_set(Q))


def test_overlap_fraction(cloud):
    n = 8000

    for ov in (0.5, 0.7, 0.9):
        rng = np.random.default_rng(1)
        S, Q, S_clean, R_gt, t_gt, c = make_pair(cloud, rng, n, 0.0, 0.0, ov, 10, 0.02)
        a = (1 + ov) / 2

        assert abs(len(Q) / n - a) < 0.05

        assert abs(len(S) / n - a) < 0.05

        assert abs((len(Q) + len(S)) / n - 1 - ov) < 0.05


def test_outliers_and_noise_count(cloud):
    rng = np.random.default_rng(2)
    S, Q, S_clean, *_ = make_pair(cloud, rng, 5000, 0.01, 0.3, 1.0, 10, 0.02)
    moved = np.linalg.norm(S - S_clean, axis=1) > 0.05

    assert 0.25 < moved.mean() < 0.4


def test_errors_zero_for_gt(cloud):
    rng = np.random.default_rng(3)
    S, Q, S_clean, R_gt, t_gt, c = make_pair(cloud, rng, 3000, 0.0, 0.0, 1.0, 10, 0.02)
    e = errors(R_gt, effective_translation(R_gt, t_gt, c), R_gt, t_gt, S_clean, c)

    assert max(e) < 1e-9
