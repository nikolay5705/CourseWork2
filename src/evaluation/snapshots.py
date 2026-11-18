import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
from src.data.prepare import load_prepared
from src.experiments.pairs import make_pair
from src.geometry.transform import rodrigues
from src.icp.core import icp

DPI = 200
FONT = 12
POINT_SIZE = 3.0
MARGIN = 0.04
CANVAS_WIDTH = 7.0
MIN_HEIGHT = 3.5
MAX_HEIGHT = 9.0
VIEW = {"azim": 35.0, "elev": 25.0}
S_COLOR = "#d62728"
Q_COLOR = "#1f77b4"


def _view_matrix(azim, elev):
    Rz = rodrigues(np.array([0.0, 0.0, np.radians(azim)]))
    Rx = rodrigues(np.array([np.radians(elev - 90.0), 0.0, 0.0]))

    return Rx @ Rz


def _project(points, M):
    p = points @ M.T

    return p[:, 0], p[:, 2]


def _limits(xs, ys):
    x0, x1 = min(a.min() for a in xs), max(a.max() for a in xs)
    y0, y1 = min(a.min() for a in ys), max(a.max() for a in ys)
    dx = (x1 - x0) * MARGIN
    dy = (y1 - y0) * MARGIN

    return (x0 - dx, x1 + dx), (y0 - dy, y1 + dy)


def _canvas(xlim, ylim, extra_height=0.0):
    aspect = (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])
    height = float(np.clip(CANVAS_WIDTH * aspect, MIN_HEIGHT, MAX_HEIGHT))
    fig, ax = plt.subplots(figsize=(CANVAS_WIDTH, height + extra_height))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)

    return fig, ax


def _save(fig, path):
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def _cloud_snapshot(name, out_dir, max_points=40000):
    P = load_prepared(name)["points"]
    rng = np.random.default_rng(0)
    sub = P[rng.choice(len(P), min(max_points, len(P)), replace=False)]
    M = _view_matrix(**VIEW)
    x, y = _project(sub, M)
    xlim, ylim = _limits([x], [y])
    fig, ax = _canvas(xlim, ylim)
    ax.scatter(x, y, c=y, cmap="viridis", s=POINT_SIZE, linewidths=0)
    _save(fig, out_dir / f"cloud_{name}.png")


def _pair_figure(Q, S, xlim, ylim, M, path):
    fig, ax = _canvas(xlim, ylim, extra_height=0.5)
    qx, qy = _project(Q, M)
    sx, sy = _project(S, M)
    ax.scatter(qx, qy, c=Q_COLOR, s=POINT_SIZE, alpha=0.6, linewidths=0, label="Ціль Q")
    ax.scatter(sx, sy, c=S_COLOR, s=POINT_SIZE, alpha=0.6, linewidths=0, label="Джерело S")
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=FONT,
        frameon=False, markerscale=4,
    )
    _save(fig, path)


def _pair_snapshots(out_dir, cloud="sfm_patchmatch", variant="tukey"):
    P = load_prepared(cloud)["points"]
    rng = np.random.default_rng(1)
    n = config.n_work_for(len(P))
    S, Q, _, _, _, _ = make_pair(P, rng, n, **config.BASE)
    R, t, _, _, _ = icp(variant, S, Q)
    aligned = S @ R.T + t
    M = _view_matrix(**VIEW)
    projected = [_project(a, M) for a in (S, Q, aligned)]
    xlim, ylim = _limits([p[0] for p in projected], [p[1] for p in projected])
    _pair_figure(Q, S, xlim, ylim, M, out_dir / "pair_before.png")
    _pair_figure(Q, aligned, xlim, ylim, M, out_dir / "pair_after.png")


def make_snapshots(results_dir):
    out_dir = results_dir / "figures" / "clouds"
    out_dir.mkdir(parents=True, exist_ok=True)

    for name in config.CLOUDS:
        _cloud_snapshot(name, out_dir)
    _pair_snapshots(out_dir)
