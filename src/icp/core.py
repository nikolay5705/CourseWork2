import time

import numpy as np
from scipy.spatial import cKDTree

from config import DMAX, MAX_ITER, TOL_ROT, TOL_TRANS
from src.geometry.transform import rotation_angle_deg
from src.icp.variants import VARIANTS

MIN_PAIRS = 10


def icp(variant, S, Q, dmax=DMAX, max_iter=MAX_ITER, tol_rot=TOL_ROT, tol_trans=TOL_TRANS):
    v = VARIANTS[variant]
    t0 = time.perf_counter()
    ctx = v.prepare(S, Q)
    tree = cKDTree(Q)
    R = np.eye(3)
    t = np.zeros(3)
    converged = False
    iters = 0

    for iters in range(1, max_iter + 1):
        X = S @ R.T + t
        d, qi = tree.query(X, distance_upper_bound=dmax)
        mask = np.isfinite(d)

        if int(mask.sum()) < MIN_PAIRS:
            break
        si = np.flatnonzero(mask)
        qi = qi[mask]

        try:
            dR, dt = v.step(ctx, X[si], Q[qi], si, qi, R)
        except np.linalg.LinAlgError:
            break

        if not (np.all(np.isfinite(dR)) and np.all(np.isfinite(dt))):
            break
        R = dR @ R
        t = dR @ t + dt

        if rotation_angle_deg(dR) < np.degrees(tol_rot) and np.linalg.norm(dt) < tol_trans:
            converged = True
            break
    elapsed = (time.perf_counter() - t0) * 1000.0

    return R, t, iters, converged, elapsed
