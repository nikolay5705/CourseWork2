from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

DPI = 200
WIDTH = 7.1
HEIGHT = 9.1
TITLE_PT = 11
TEXT_PT = 9
LINE = 1.0
DASH = (0, (4, 3))
FONTS = ["Times New Roman", "DejaVu Serif"]

COL_L = (0.4, 2.7)
COL_R = (3.9, 2.7)

BLOCKS = {
    1: ((2.7, 8.05, 2.1, 0.95), "main.py", ["Точка входу, CLI:", "prepare | verify | run |", "analyze | all"]),
    2: ((5.2, 8.05, 1.7, 0.95), "config.py", ["Константи, шляхи,", "рівні факторів"]),
    11: ((0.3, 8.05, 2.2, 0.95), "data/", ["sfm_patchmatch.ply,", "sfm.ply, stereo.ply", "(~/Course_Work_Data/", "outputs)"]),
    3: ((COL_L[0], 6.3, COL_L[1], 1.05), "src/data/", ["prepare.py: завантаження,", "очищення, вокселізація,", "нормалізація; loader.py"]),
    6: ((COL_R[0], 6.3, COL_R[1], 1.05), "src/experiments/", ["pairs.py (пари, шум, викиди,", "перекриття), scenarios.py,", "runner.py (joblib)"]),
    4: ((COL_L[0], 4.75, COL_L[1], 1.05), "src/geometry/", ["transform.py (обертання,", "похибки), features.py", "(нормалі, коваріації)"]),
    5: ((COL_R[0], 4.75, COL_R[1], 1.05), "src/icp/", ["core.py (цикл ICP), solvers.py,", "losses.py, variants.py (p2p,", "p2plane, GICP, Huber, Tukey)"]),
    7: ((COL_L[0], 3.2, COL_L[1], 1.05), "src/evaluation/", ["metrics.py (E_R, E_t, E_pts),", "aggregate.py, plots.py,", "snapshots.py, draw_arch.py"]),
    8: ((COL_R[0], 3.2, COL_R[1], 1.05), "src/verification/", ["open3d_check.py: порівняння", "з Open3D (p2p, p2plane, GICP)"]),
    9: ((0.4, 1.7, 3.8, 0.85), "results/", ["raw.csv, cloud_stats.csv, verification.csv,", "summary_*.csv, figures/, REPORT_DATA.md"]),
    10: ((4.6, 1.7, 2.3, 0.85), "tests/", ["pytest: геометрія,", "розв'язувачі, пари,", "варіанти ICP"]),
}

LEGEND = [
    "1  main.py – точка входу",
    "2  config.py – константи",
    "3  src/data/ – дані",
    "4  src/geometry/ – геометрія",
    "5  src/icp/ – алгоритми ICP",
    "6  src/experiments/ – прогони",
    "7  src/evaluation/ – аналіз",
    "8  src/verification/ – Open3D",
    "9  results/ – результати",
    "10  tests/ – тести",
    "11  data/ – вхідні хмари",
]


def _draw_block(ax, key):
    (x, y, w, h), title, lines = BLOCKS[key]
    ax.add_patch(Rectangle((x, y), w, h, fc="white", ec="black", lw=LINE, zorder=3))
    badge = 0.24
    ax.add_patch(Rectangle((x, y + h - badge), badge, badge, fc="white", ec="black", lw=LINE, zorder=4))
    ax.text(x + badge / 2, y + h - badge / 2, str(key), ha="center", va="center",
            fontsize=TEXT_PT, fontweight="bold", zorder=5)
    ax.text(x + w / 2, y + h - 0.2, title, ha="center", va="center",
            fontsize=TITLE_PT, fontweight="bold", zorder=5)

    for i, line in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.42 - 0.16 * i, line, ha="center", va="center",
                fontsize=TEXT_PT, zorder=5)


def _path(ax, points, dashed=False, both=False):
    style = DASH if dashed else "-"
    xs = [p[0] for p in points[:-1]]
    ys = [p[1] for p in points[:-1]]

    if len(points) > 2:
        ax.plot(xs, ys, color="black", lw=LINE, linestyle=style, zorder=1, solid_capstyle="butt")
    ax.plot([points[-2][0], points[-1][0]], [points[-2][1], points[-1][1]],
            color="black", lw=LINE, linestyle=style, zorder=1)
    ax.annotate(
        "", xy=points[-1], xytext=points[-2],
        arrowprops=dict(arrowstyle="-|>", color="black", lw=LINE, mutation_scale=11,
                        shrinkA=0, shrinkB=0, linestyle="-"),
        zorder=2,
    )


def _legend(ax):
    x, y, w, h = 2.3, 0.1, 4.6, 1.4
    ax.add_patch(Rectangle((x, y), w, h, fc="white", ec="black", lw=LINE, zorder=3))
    ax.text(x + w / 2, y + h - 0.16, "Умовні позначення", ha="center", va="center",
            fontsize=TITLE_PT, fontweight="bold", zorder=5)

    for i, line in enumerate(LEGEND):
        col, row = divmod(i, 6)
        ax.text(x + 0.12 + col * 2.3, y + h - 0.4 - 0.155 * row, line, ha="left", va="center",
                fontsize=TEXT_PT, zorder=5)
    ax.text(x + 0.12 + 2.3, y + h - 0.4 - 0.155 * 5, "- - -  межа пакета src/",
            ha="left", va="center", fontsize=TEXT_PT, style="italic", zorder=5)


def draw_arch(out_dir):
    with plt.rc_context({"font.family": "serif", "font.serif": FONTS, "axes.unicode_minus": False}):
        fig = plt.figure(figsize=(WIDTH, HEIGHT))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, WIDTH)
        ax.set_ylim(0, HEIGHT)
        ax.axis("off")

        ax.add_patch(Rectangle((0.15, 3.0), 6.8, 4.65, fc="none", ec="black", lw=LINE,
                               linestyle=DASH, zorder=0))
        ax.text(0.25, 7.5, "src/", ha="left", va="center", fontsize=TITLE_PT, style="italic")

        for key in BLOCKS:
            _draw_block(ax, key)
        _legend(ax)

        _path(ax, [(4.8, 8.525), (5.2, 8.525)])
        _path(ax, [(1.4, 8.05), (1.4, 7.35)])
        _path(ax, [(2.9, 8.05), (2.9, 7.35)])
        _path(ax, [(4.2, 8.05), (4.2, 7.35)])
        _path(ax, [(3.5, 8.05), (3.5, 3.725), (3.1, 3.725)])
        _path(ax, [(3.5, 3.725), (3.9, 3.725)])
        _path(ax, [(1.75, 6.3), (1.75, 5.8)])
        _path(ax, [(5.25, 6.3), (5.25, 5.8)])
        _path(ax, [(3.9, 6.825), (3.1, 6.825)])
        _path(ax, [(3.9, 5.275), (3.1, 5.275)])
        _path(ax, [(5.25, 4.25), (5.25, 4.75)])
        _path(ax, [(1.75, 3.2), (1.75, 2.55)])
        _path(ax, [(6.6, 6.825), (6.78, 6.825), (6.78, 2.78), (3.8, 2.78), (3.8, 2.55)])
        _path(ax, [(5.75, 2.55), (5.75, 3.0)], dashed=True)

        fig.savefig(Path(out_dir) / "fig_arch.png", dpi=DPI, bbox_inches="tight", pad_inches=0.05,
                    facecolor="white")
        plt.close(fig)
