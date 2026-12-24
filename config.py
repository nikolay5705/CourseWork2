from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PREPARED = ROOT / "data" / "prepared"
RESULTS = ROOT / "results"
RESULTS_QUICK = ROOT / "results_quick"

DEFAULT_SRC = "~/Course_Work_Data/outputs"
SRC_FILES = {
    "sfm_patchmatch": "sfm_patchmatch/result.ply",
    "sfm": "sfm/result.ply",
    "stereo": "stereo/result.ply",
}

VARIANTS = ["p2p", "p2plane", "gicp", "huber", "tukey"]
CLOUDS = ["sfm_patchmatch", "sfm", "stereo"]

N_WORK = 20000
MIN_DENSE_POINTS = 100000
VOXEL_PRE = None
SOR_NEIGHBORS = 20
SOR_STD_RATIO = 2.0
STEREO_PERCENTILES = (1.0, 99.0)

SEEDS = 20
DMAX = 0.2
MAX_ITER = 1000
TOL_ROT = 2e-5
TOL_TRANS = 2e-5
CYCLE_TOL = 1e-6
PCA_K = 15
GICP_EPS = 1e-3
HUBER_K = 1.345
TUKEY_C = 4.685
SIGMA_FLOOR = 1e-9
SUCCESS_ROT_DEG = 2.0
SUCCESS_TRANS_PCT = 2.0
OUTLIER_MARGIN = 0.1

QUICK_SEEDS = 2
QUICK_N_WORK = 5000

BASE = dict(sigma=0.002, rho=0.0, overlap=1.0, theta=10, tau=0.02)
SWEEPS = {
    "noise": ("sigma", [0.0, 0.002, 0.005, 0.01, 0.02, 0.03]),
    "outliers": ("rho", [0.0, 0.05, 0.1, 0.2, 0.3, 0.4]),
    "overlap": ("overlap", [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]),
    "init": ("theta", [5, 10, 20, 30, 45, 60]),
}
TAU_BY_THETA = {5: 0.01, 10: 0.02, 20: 0.05, 30: 0.08, 45: 0.12, 60: 0.16}

BASELINE_SIGMA = 0.002

RAW_COLUMNS = [
    "cloud", "scenario", "level", "level_value", "seed", "variant",
    "E_R_deg", "E_t_pct", "E_pts_pct", "iters", "time_ms", "stop", "converged", "success",
]


def results_dir(quick=False):
    return RESULTS_QUICK if quick else RESULTS


def n_work_for(n_points, quick=False):
    base = QUICK_N_WORK if quick else N_WORK
    return min(base, n_points // 2)
