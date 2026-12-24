from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

DPI = 200
FIG_SCALE = 0.80
WIDTH = 7.1
TEXT_PT = 9.2
TITLE_PT = 11
LINE = 1.1
STEP = 0.19
DASH = (0, (4, 3))
FONTS = ["Times New Roman", "Liberation Serif", "DejaVu Serif"]

LEG_Y = -0.05
LEG_H = 1.6
RES_Y = 1.7
RES_H = 0.95
FRAME_BOTTOM = 3.0
BLK_H = 1.05
R3_Y = 3.2
R2_Y = R3_Y + BLK_H + 0.38
R1_Y = R2_Y + BLK_H + 0.38
FRAME_TOP = R1_Y + BLK_H + 0.3
TOP_Y = FRAME_TOP + 0.19
TOP_H = 1.15
HEIGHT = TOP_Y + TOP_H + 0.1

COL_L = (0.4, 2.7)
COL_R = (3.9, 2.7)
FRAME_X = 0.15
FRAME_W = 6.8
MARGIN_X = 6.78
BUS_X = 3.5

BLOCKS = {
    1: ((2.7, TOP_Y, 2.1, TOP_H), "main.py", ["Точка входу, CLI:", "prepare | verify | run |", "analyze | snapshots | all"]),
    2: ((5.2, TOP_Y, 1.7, TOP_H), "config.py", ["Константи, шляхи,", "рівні факторів"]),
    11: ((0.3, TOP_Y, 2.2, TOP_H), "data/", ["sfm_patchmatch.ply,", "sfm.ply, stereo.ply", "(~/Course_Work_Data/", "outputs)"]),
    3: ((COL_L[0], R1_Y, COL_L[1], BLK_H), "src/data/", ["prepare.py: завантаження,", "очищення, вокселізація,", "нормалізація; loader.py"]),
    6: ((COL_R[0], R1_Y, COL_R[1], BLK_H), "src/experiments/", ["pairs.py (пари, чинники),", "scenarios.py, runner.py,", "dmax_sweep.py (поріг d_max)"]),
    4: ((COL_L[0], R2_Y, COL_L[1], BLK_H), "src/geometry/", ["transform.py (обертання,", "похибки), features.py", "(нормалі, коваріації)"]),
    5: ((COL_R[0], R2_Y, COL_R[1], BLK_H), "src/icp/", ["core.py (цикл ICP), solvers.py,", "losses.py, variants.py (p2p,", "p2plane, GICP, Huber, Tukey)"]),
    7: ((COL_L[0], R3_Y, COL_L[1], BLK_H), "src/evaluation/", ["metrics.py, aggregate.py,", "stats.py, plots.py,", "report_figures.py, snapshots.py"]),
    8: ((COL_R[0], R3_Y, COL_R[1], BLK_H), "src/verification/", ["open3d_check.py: порівняння", "з Open3D (p2p, p2plane, GICP)"]),
    9: ((0.4, RES_Y, 3.8, RES_H), "results/", ["raw.csv, dmax.csv, verification.csv,", "summary_*.csv, stats_*.csv, figures/,", "REPORT_DATA.md"]),
    10: ((4.6, RES_Y, 2.3, RES_H), "tests/", ["pytest: геометрія, пари,", "розв'язувачі, варіанти,", "зупинка, статистика"]),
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
    badge = 0.26
    ax.add_patch(Rectangle((x, y + h - badge), badge, badge, fc="white", ec="black", lw=LINE, zorder=4))
    ax.text(x + badge / 2, y + h - badge / 2, str(key), ha="center", va="center",
            fontsize=TEXT_PT, fontweight="bold", zorder=5)
    ax.text(x + w / 2, y + h - 0.2, title, ha="center", va="center",
            fontsize=TITLE_PT, fontweight="bold", zorder=5)

    for i, line in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.47 - STEP * i, line, ha="center", va="center",
                fontsize=TEXT_PT, zorder=5)


def _path(ax, points, dashed=False):
    style = DASH if dashed else "-"
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    ax.plot(xs, ys, color="black", lw=LINE, linestyle=style, zorder=1, solid_capstyle="butt")
    ax.annotate(
        "", xy=points[-1], xytext=points[-2],
        arrowprops=dict(arrowstyle="-|>", color="black", lw=LINE, mutation_scale=11,
                        shrinkA=0, shrinkB=0, linestyle="-"),
        zorder=2,
    )


def _legend(ax):
    x, y, w, h = 2.3, LEG_Y, 4.6, LEG_H
    ax.add_patch(Rectangle((x, y), w, h, fc="white", ec="black", lw=LINE, zorder=3))
    ax.text(x + w / 2, y + h - 0.2, "Умовні позначення", ha="center", va="center",
            fontsize=TITLE_PT, fontweight="bold", zorder=5)

    for i, line in enumerate(LEGEND):
        col, row = divmod(i, 6)
        ax.text(x + 0.12 + col * 2.3, y + h - 0.5 - STEP * row, line, ha="left", va="center",
                fontsize=TEXT_PT, zorder=5)
    ax.text(x + 0.12 + 2.3, y + h - 0.5 - STEP * 5, "- - -  межа пакета src/",
            ha="left", va="center", fontsize=TEXT_PT, style="italic", zorder=5)


def _arrows(ax):
    top_mid = TOP_Y + TOP_H / 2
    r1_top = R1_Y + BLK_H
    r1_mid = R1_Y + BLK_H / 2
    r2_top = R2_Y + BLK_H
    r2_mid = R2_Y + BLK_H / 2
    r3_top = R3_Y + BLK_H
    r3_mid = R3_Y + BLK_H / 2
    res_top = RES_Y + RES_H
    gap_y = (res_top + FRAME_BOTTOM) / 2
    col_l_end = COL_L[0] + COL_L[1]
    col_r_end = COL_R[0] + COL_R[1]

    _path(ax, [(4.8, top_mid), (5.2, top_mid)])
    _path(ax, [(1.4, TOP_Y), (1.4, r1_top)])
    _path(ax, [(2.9, TOP_Y), (2.9, r1_top)])
    _path(ax, [(4.2, TOP_Y), (4.2, r1_top)])
    _path(ax, [(BUS_X, TOP_Y), (BUS_X, r3_mid), (col_l_end, r3_mid)])
    _path(ax, [(BUS_X, r3_mid), (COL_R[0], r3_mid)])
    _path(ax, [(1.75, R1_Y), (1.75, r2_top)])
    _path(ax, [(5.25, R1_Y), (5.25, r2_top)])
    _path(ax, [(COL_R[0], r1_mid), (col_l_end, r1_mid)])
    _path(ax, [(COL_R[0], r2_mid), (col_l_end, r2_mid)])
    _path(ax, [(5.25, r3_top), (5.25, R2_Y)])
    _path(ax, [(1.75, R3_Y), (1.75, res_top)])
    _path(ax, [(col_r_end, r1_mid), (MARGIN_X, r1_mid), (MARGIN_X, gap_y), (3.8, gap_y), (3.8, res_top)])
    _path(ax, [(5.75, res_top), (5.75, FRAME_BOTTOM)], dashed=True)


def draw_arch(out_dir):
    with plt.rc_context({"font.family": "serif", "font.serif": FONTS, "axes.unicode_minus": False}):
        fig = plt.figure(figsize=(WIDTH * FIG_SCALE, (HEIGHT - LEG_Y + 0.05) * FIG_SCALE))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, WIDTH)
        ax.set_ylim(LEG_Y - 0.05, HEIGHT)
        ax.axis("off")

        ax.add_patch(Rectangle((FRAME_X, FRAME_BOTTOM), FRAME_W, FRAME_TOP - FRAME_BOTTOM,
                               fc="none", ec="black", lw=LINE, linestyle=DASH, zorder=0))
        ax.text(0.25, FRAME_TOP - 0.17, "src/", ha="left", va="center", fontsize=TITLE_PT, style="italic")

        for key in BLOCKS:
            _draw_block(ax, key)
        _legend(ax)
        _arrows(ax)

        fig.savefig(Path(out_dir) / "fig_arch.png", dpi=DPI, bbox_inches="tight", pad_inches=0.05,
                    facecolor="white")
        plt.close(fig)
