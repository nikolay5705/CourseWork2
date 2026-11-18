import numpy as np
import pytest

import config
from src.geometry.transform import random_rotation, rotation_error_deg
from src.icp.variants import VARIANTS


@pytest.mark.parametrize("variant", config.VARIANTS)
def test_ideal_correspondences(variant):
    rng = np.random.default_rng(7)
    Q = rng.uniform(-0.5, 0.5, size=(3000, 3))
    R_gt = random_rotation(rng, 5)
    t_gt = np.array([0.01, -0.008, 0.005])
    S = (Q - t_gt) @ R_gt
    v = VARIANTS[variant]
    ctx = v.prepare(S, Q)
    idx = np.arange(len(S))
    R = np.eye(3)
    t = np.zeros(3)

    for _ in range(20):
        X = S @ R.T + t
        dR, dt = v.step(ctx, X, Q, idx, idx, R)
        R = dR @ R
        t = dR @ t + dt

    assert rotation_error_deg(R, R_gt) < 1e-3

    assert np.linalg.norm(t - t_gt) < 1e-4
