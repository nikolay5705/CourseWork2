import numpy as np
from scipy.spatial import cKDTree


def pca_normals(P, k):
    tree = cKDTree(P)
    _, idx = tree.query(P, k=k)
    nb = P[idx]
    nb = nb - nb.mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", nb, nb) / k
    vals, vecs = np.linalg.eigh(cov)

    return vecs[:, :, 0], vecs, vals


def pca_covariances(P, k, eps):
    _, U, _ = pca_normals(P, k)
    d = np.array([eps, 1.0, 1.0])

    return np.einsum("nij,j,nkj->nik", U, d, U)
