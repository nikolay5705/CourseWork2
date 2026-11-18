import numpy as np

from config import SUCCESS_ROT_DEG, SUCCESS_TRANS_PCT
from src.geometry.transform import rotation_error_deg


def effective_translation(R_gt, t_gt, c):
    return c + t_gt - R_gt @ c


def errors(R, t, R_gt, t_gt, S_clean, c):
    t_eff = effective_translation(R_gt, t_gt, c)
    e_r = rotation_error_deg(R, R_gt)
    e_t = float(np.linalg.norm(t - t_eff) * 100.0)
    diff = (S_clean @ R.T + t) - (S_clean @ R_gt.T + t_eff)
    e_pts = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))) * 100.0)

    return e_r, e_t, e_pts


def is_success(e_r, e_t):
    return bool(e_r <= SUCCESS_ROT_DEG and e_t <= SUCCESS_TRANS_PCT)
