import numpy as np
import open3d as o3d
import pandas as pd

import config
from src.data.prepare import load_prepared
from src.experiments.pairs import make_pair
from src.geometry.transform import rotation_error_deg
from src.icp.core import icp

reg = o3d.pipelines.registration

VERIFY_CLOUD = "sfm_patchmatch"


def _pcd(points):
    p = o3d.geometry.PointCloud()
    p.points = o3d.utility.Vector3dVector(points)

    return p


def _criteria(max_iter):
    return reg.ICPConvergenceCriteria(
        relative_fitness=1e-12, relative_rmse=1e-12, max_iteration=max_iter
    )


def _run_o3d(variant, source, target, max_iter):
    if variant == "p2p":
        est = reg.TransformationEstimationPointToPoint()
    elif variant == "p2plane":
        est = reg.TransformationEstimationPointToPlane()
    else:
        est = reg.TransformationEstimationForGeneralizedICP(epsilon=config.GICP_EPS)

    return reg.registration_icp(
        source, target, config.DMAX, np.eye(4), est, _criteria(max_iter)
    )


def _iterations_o3d(variant, source, target, final):
    res = _run_o3d(variant, source, target, config.MAX_ITER)
    n = getattr(res, "num_iterations", None)

    if n is not None:
        return int(n), res
    prev = None

    for k in range(1, config.MAX_ITER + 1):
        r = _run_o3d(variant, source, target, k)

        if prev is not None and np.max(np.abs(r.transformation - prev)) < 1e-12:
            return k - 1, res
        prev = r.transformation

    return config.MAX_ITER, res


def run_verification(results_dir, quick=False, seed=0):
    P = load_prepared(VERIFY_CLOUD)["points"]
    n = config.n_work_for(len(P), quick)
    rng = np.random.default_rng(seed)
    S, Q, S_clean, R_gt, t_gt, c = make_pair(
        P, rng, n, sigma=0.0, rho=0.0, overlap=1.0, theta=10, tau=0.02
    )
    src = _pcd(S)
    tgt = _pcd(Q)
    knn = o3d.geometry.KDTreeSearchParamKNN(config.PCA_K)
    tgt.estimate_normals(knn)
    src.estimate_covariances(knn)
    tgt.estimate_covariances(knn)

    rows = []

    for variant in ["p2p", "p2plane", "gicp"]:
        R, t, iters, _, _ = icp(variant, S, Q)
        n_o3d, res = _iterations_o3d(variant, src, tgt, None)
        T = res.transformation
        d_r = rotation_error_deg(R, T[:3, :3])
        d_t = float(np.linalg.norm(t - T[:3, 3]) * 100.0)
        rows.append(
            dict(variant=variant, dR_deg=d_r, dt_pct=d_t, iters_own=iters, iters_o3d=n_o3d)
        )
    df = pd.DataFrame(rows)
    results_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(results_dir / "verification.csv", index=False)
    print(df.to_string(index=False), flush=True)

    return df
