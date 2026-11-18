from dataclasses import dataclass
from typing import Callable

from config import GICP_EPS, HUBER_K, PCA_K, TUKEY_C
from src.geometry.features import pca_covariances, pca_normals
from src.icp.losses import huber_weights, tukey_weights
from src.icp.solvers import (
    plane_residuals,
    solve_gauss_newton_plane,
    solve_gicp,
    solve_point_to_point,
)


@dataclass(frozen=True)
class Variant:
    name: str
    label: str
    prepare: Callable
    step: Callable


def _prepare_none(S, Q):
    return {}


def _prepare_plane(S, Q):
    normals, _, _ = pca_normals(Q, PCA_K)

    return {"N": normals}


def _prepare_gicp(S, Q):
    return {
        "CQ": pca_covariances(Q, PCA_K, GICP_EPS),
        "CS": pca_covariances(S, PCA_K, GICP_EPS),
    }


def _step_p2p(ctx, X, Qm, si, qi, R):
    return solve_point_to_point(X, Qm)


def _step_p2plane(ctx, X, Qm, si, qi, R):
    return solve_gauss_newton_plane(X, Qm, ctx["N"][qi])


def _step_huber(ctx, X, Qm, si, qi, R):
    N = ctx["N"][qi]
    r = plane_residuals(X, Qm, N)

    return solve_gauss_newton_plane(X, Qm, N, huber_weights(r, HUBER_K), r)


def _step_tukey(ctx, X, Qm, si, qi, R):
    N = ctx["N"][qi]
    r = plane_residuals(X, Qm, N)

    return solve_gauss_newton_plane(X, Qm, N, tukey_weights(r, TUKEY_C), r)


def _step_gicp(ctx, X, Qm, si, qi, R):
    return solve_gicp(X, Qm, ctx["CS"][si], ctx["CQ"][qi], R)


VARIANTS = {
    "p2p": Variant("p2p", "Point-to-point", _prepare_none, _step_p2p),
    "p2plane": Variant("p2plane", "Point-to-plane", _prepare_plane, _step_p2plane),
    "gicp": Variant("gicp", "GICP", _prepare_gicp, _step_gicp),
    "huber": Variant("huber", "Huber", _prepare_plane, _step_huber),
    "tukey": Variant("tukey", "Tukey", _prepare_plane, _step_tukey),
}
