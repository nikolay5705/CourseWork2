import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
from src.data.prepare import load_prepared
from src.experiments.pairs import make_pair
from src.icp.core import icp

DPI = 200
CLOUD_TITLES = {
    "sfm_patchmatch": "SfM + PatchMatch",
    "sfm": "SfM",
    "stereo": "Stereo",
}


def _style(ax, points, elev=20, azim=-60):
    lo = points.min(axis=0)
    hi = points.max(axis=0)
    mid = (lo + hi) / 2
    half = float((hi - lo).max()) / 2
    ax.set_xlim(mid[0] - half, mid[0] + half)
    ax.set_ylim(mid[1] - half, mid[1] + half)
    ax.set_zlim(mid[2] - half, mid[2] + half)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()


def _cloud_snapshot(name, out_dir, max_points=30000):
    P = load_prepared(name)["points"]
    rng = np.random.default_rng(0)
    sub = P[rng.choice(len(P), min(max_points, len(P)), replace=False)]
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(sub[:, 0], sub[:, 1], sub[:, 2], c=sub[:, 2], cmap="viridis", s=0.6, linewidths=0)
    _style(ax, sub)
    ax.set_title(CLOUD_TITLES[name])
    fig.tight_layout()
    fig.savefig(out_dir / f"cloud_{name}.png", dpi=DPI)
    plt.close(fig)


def _pair_snapshots(out_dir, cloud="sfm_patchmatch", variant="tukey"):
    P = load_prepared(cloud)["points"]
    rng = np.random.default_rng(1)
    n = config.n_work_for(len(P))
    S, Q, _, _, _, _ = make_pair(P, rng, n, **config.BASE)
    R, t, _, _, _ = icp(variant, S, Q)
    aligned = S @ R.T + t
    allp = np.vstack([S, Q])
    for fname, src, title in [
        ("pair_before.png", S, "До реєстрації"),
        ("pair_after.png", aligned, "Після реєстрації"),
    ]:
        fig = plt.figure(figsize=(6, 6))
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(Q[:, 0], Q[:, 1], Q[:, 2], c="#1f77b4", s=0.8, linewidths=0, label="Ціль Q")
        ax.scatter(src[:, 0], src[:, 1], src[:, 2], c="#d62728", s=0.8, linewidths=0, label="Джерело S")
        _style(ax, allp)
        ax.set_title(title)
        ax.legend(loc="lower left", markerscale=8)
        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=DPI)
        plt.close(fig)


def make_snapshots(results_dir):
    out_dir = results_dir / "figures" / "clouds"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in config.CLOUDS:
        _cloud_snapshot(name, out_dir)
    _pair_snapshots(out_dir)
