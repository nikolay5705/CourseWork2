import numpy as np

from config import SIGMA_FLOOR


def mad_scale(r):
    return max(1.4826 * float(np.median(np.abs(r))), SIGMA_FLOOR)


def huber_weights(r, k):
    s = mad_scale(r)
    a = np.abs(r)

    return np.where(a <= k * s, 1.0, k * s / np.maximum(a, 1e-300))


def tukey_weights(r, c):
    s = mad_scale(r)
    u = r / (c * s)

    return np.where(np.abs(u) < 1.0, (1.0 - u * u) ** 2, 0.0)
