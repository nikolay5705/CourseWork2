import numpy as np
import pytest


def synthetic_cloud(n=60000, seed=123):
    rng = np.random.default_rng(seed)
    u = rng.uniform(0, 2 * np.pi, n)
    v = np.arccos(rng.uniform(-1, 1, n))
    r = 1.0 + 0.25 * np.sin(3 * u) * np.cos(2 * v) + 0.15 * np.cos(5 * v)
    pts = np.stack(
        [1.4 * r * np.sin(v) * np.cos(u), 0.9 * r * np.sin(v) * np.sin(u), 0.6 * r * np.cos(v) + 0.1 * np.sin(4 * u)],
        axis=1,
    )
    pts = pts - pts.mean(axis=0)
    diag = np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))

    return pts / diag


@pytest.fixture(scope="session")
def cloud():
    return synthetic_cloud()
