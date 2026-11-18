import numpy as np

from config import OUTLIER_MARGIN
from src.geometry.transform import random_rotation, random_unit


def make_pair(P, rng, n, sigma, rho, overlap, theta, tau):
    perm = rng.permutation(len(P))
    Q = P[perm[:n]]
    S0 = P[perm[n:2 * n]]

    if overlap < 1.0:
        u = random_unit(rng)
        a = (1.0 + overlap) / 2.0
        proj = P @ u
        hi = np.quantile(proj, a)
        lo = np.quantile(proj, 1.0 - a)
        Q = Q[Q @ u <= hi]
        S0 = S0[S0 @ u >= lo]

    c = P.mean(axis=0)
    R_gt = random_rotation(rng, theta)
    t_gt = random_unit(rng) * tau
    S = (S0 - c - t_gt) @ R_gt + c
    S_clean = S.copy()

    if sigma > 0:
        S = S + rng.normal(0.0, sigma, S.shape)
        Q = Q + rng.normal(0.0, sigma, Q.shape)

    if rho > 0:
        k = int(round(rho * len(S)))
        idx = rng.choice(len(S), size=k, replace=False)
        lo_b = P.min(axis=0) - OUTLIER_MARGIN
        hi_b = P.max(axis=0) + OUTLIER_MARGIN
        S = S.copy()
        S[idx] = rng.uniform(lo_b, hi_b, size=(k, 3))

    return S, Q, S_clean, R_gt, t_gt, c
