import numpy as np

from src.geometry.features import pca_covariances, pca_normals
from src.geometry.transform import random_rotation, rodrigues, rotation_error_deg


def test_rodrigues_orthogonal():
    rng = np.random.default_rng(0)

    for _ in range(20):
        R = rodrigues(rng.normal(size=3))

        assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)

        assert np.isclose(np.linalg.det(R), 1.0)


def test_rotation_error_zero():
    R = random_rotation(np.random.default_rng(1), 25)

    assert rotation_error_deg(R, R) == 0.0


def test_rotation_error_known_angle():
    rng = np.random.default_rng(2)
    R = random_rotation(rng, 30)

    for deg in (1.0, 10.0, 45.0):
        Rd = random_rotation(rng, deg)

        assert np.isclose(rotation_error_deg(Rd @ R, R), deg, atol=1e-6)


def test_random_rotation_angle():
    R = random_rotation(np.random.default_rng(3), 17)

    assert np.isclose(rotation_error_deg(R, np.eye(3)), 17, atol=1e-6)


def test_pca_normals_plane():
    rng = np.random.default_rng(4)
    P = np.c_[rng.uniform(size=(500, 2)), np.zeros(500)]
    N, _, _ = pca_normals(P, 15)

    assert np.allclose(np.abs(N[:, 2]), 1.0, atol=1e-6)
    C = pca_covariances(P, 15, 1e-3)

    assert np.allclose(C[:, 2, 2], 1e-3, atol=1e-6)
