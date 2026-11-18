import numpy as np


def skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def rodrigues(w):
    w = np.asarray(w, dtype=float)
    theta = np.linalg.norm(w)
    K = skew(w)

    if theta < 1e-12:
        return np.eye(3) + K
    K = K / theta

    return np.eye(3) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


def random_unit(rng):
    v = rng.normal(size=3)

    return v / np.linalg.norm(v)


def random_rotation(rng, deg):
    return rodrigues(random_unit(rng) * np.radians(deg))


def rotation_angle_deg(R):
    c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)

    return float(np.degrees(np.arccos(c)))


def rotation_error_deg(R_est, R_gt):
    return rotation_angle_deg(R_gt.T @ R_est)
