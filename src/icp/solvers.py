import numpy as np

from src.geometry.transform import rodrigues


def _solve_spd(H, g):
    H = H + 1e-12 * np.trace(H) * np.eye(H.shape[0]) + 1e-15 * np.eye(H.shape[0])

    try:
        return np.linalg.solve(H, g)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(H, g, rcond=None)[0]


def solve_point_to_point(X, Q):
    mx = X.mean(axis=0)
    mq = Q.mean(axis=0)
    H = (X - mx).T @ (Q - mq)
    U, _, Vt = np.linalg.svd(H)
    V = Vt.T
    D = np.diag([1.0, 1.0, np.linalg.det(V @ U.T)])
    dR = V @ D @ U.T
    dt = mq - dR @ mx

    return dR, dt


def plane_residuals(X, Q, N):
    return np.einsum("ij,ij->i", N, X - Q)


def solve_gauss_newton_plane(X, Q, N, w=None, r=None):
    if r is None:
        r = plane_residuals(X, Q, N)
    A = np.hstack([np.cross(X, N), N])

    if w is None:
        H = A.T @ A
        g = A.T @ r
    else:
        Aw = A * w[:, None]
        H = Aw.T @ A
        g = Aw.T @ r
    xi = _solve_spd(H, -g)

    return rodrigues(xi[:3]), xi[3:]


def solve_gicp(X, Q, CS, CQ, R):
    n = X.shape[0]
    Sigma = CQ + np.einsum("ij,njk,lk->nil", R, CS, R)
    M = np.linalg.inv(Sigma)
    d = X - Q
    J = np.zeros((n, 3, 6))
    J[:, 0, 1] = X[:, 2]
    J[:, 0, 2] = -X[:, 1]
    J[:, 1, 0] = -X[:, 2]
    J[:, 1, 2] = X[:, 0]
    J[:, 2, 0] = X[:, 1]
    J[:, 2, 1] = -X[:, 0]
    J[:, 0, 3] = 1.0
    J[:, 1, 4] = 1.0
    J[:, 2, 5] = 1.0
    MJ = M @ J
    Jr = J.reshape(3 * n, 6)
    H = Jr.T @ MJ.reshape(3 * n, 6)
    g = Jr.T @ np.einsum("nij,nj->ni", M, d).reshape(3 * n)
    xi = _solve_spd(H, -g)

    return rodrigues(xi[:3]), xi[3:]
