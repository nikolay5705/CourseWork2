import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import config
from src.icp.variants import VARIANTS

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

DPI = 200
COLORS = {
    "p2p": "#1f77b4",
    "p2plane": "#ff7f0e",
    "gicp": "#2ca02c",
    "huber": "#9467bd",
    "tukey": "#d62728",
}
MARKERS = {"p2p": "o", "p2plane": "s", "gicp": "^", "huber": "D", "tukey": "v"}
LOG_FLOOR = 1e-4

FACTORS = {
    "noise": ("fig_noise.png", "Рівень шуму σ (частка діагоналі)", "Вплив шуму"),
    "outliers": ("fig_outliers.png", "Частка викидів ρ", "Вплив викидів"),
    "overlap": ("fig_overlap.png", "Частка перекриття", "Вплив часткового перекриття"),
    "init": ("fig_init.png", "Початковий кут θ, °", "Вплив початкового зсуву"),
}


def _factor_figure(summary, scenario, out_dir):
    fname, xlabel, title = FACTORS[scenario]
    sub = summary[summary["scenario"] == scenario]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    panels = [
        ("ER_med", "Медіана похибки обертання E_R, °", True),
        ("Et_med", "Медіана похибки зсуву E_t, % діагоналі", True),
        ("success", "Частка успішних запусків", False),
    ]

    for ax, (col, ylabel, log) in zip(axes, panels):
        for v in config.VARIANTS:
            d = sub[sub["variant"] == v]
            y = d[col].to_numpy(dtype=float)

            if log:
                y = np.maximum(y, LOG_FLOOR)
            ax.plot(
                d["level_value"], y, marker=MARKERS[v], color=COLORS[v],
                label=VARIANTS[v].label, linewidth=1.8, markersize=6,
            )

        if log:
            ax.set_yscale("log")
        else:
            ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(True, which="both", alpha=0.3)

        if scenario == "overlap":
            ax.invert_xaxis()
    axes[0].legend(loc="best", fontsize=9)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_dir / fname, dpi=DPI)
    plt.close(fig)


def _cost_figure(overall, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    labels = [VARIANTS[v].label for v in config.VARIANTS]
    colors = [COLORS[v] for v in config.VARIANTS]
    data = overall.set_index("variant").loc[config.VARIANTS]
    axes[0].bar(labels, data["time_ms"], color=colors)
    axes[0].set_ylabel("Середній час одного запуску, мс")
    axes[1].bar(labels, data["iters"], color=colors)
    axes[1].set_ylabel("Середня кількість ітерацій")

    for ax in axes:
        ax.tick_params(axis="x", rotation=25)
        ax.grid(True, axis="y", alpha=0.3)
    fig.suptitle("Обчислювальна вартість варіантів ICP")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_cost.png", dpi=DPI)
    plt.close(fig)


def _box(ax, x, y, w, h, text, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.1",
                                fc=fc, ec="#333333", linewidth=1.3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10)


def _arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=16,
                                 color="#333333", linewidth=1.3))


def _arch_figure(out_dir):
    fig, ax = plt.subplots(figsize=(13.6, 5.2))
    ax.set_xlim(0, 13.6)
    ax.set_ylim(0, 5.2)
    ax.axis("off")
    w, h, y = 2.2, 1.6, 2.6
    xs = [0.2, 2.9, 5.6, 8.3, 11.0]
    blocks = [
        ("data\nloader, prepare", "#dbe9f6"),
        ("experiments\npairs, scenarios,\nrunner", "#fde7c8"),
        ("icp\ncore, solvers,\nlosses, variants", "#d7efd7"),
        ("evaluation\nmetrics, aggregate,\nplots", "#eadcf3"),
        ("results\nCSV, figures", "#f6d5d5"),
    ]

    for x, (text, fc) in zip(xs, blocks):
        _box(ax, x, y, w, h, text, fc)

    for a, b in zip(xs[:-1], xs[1:]):
        _arrow(ax, a + w + 0.05, y + h / 2, b - 0.05, y + h / 2)
    _box(ax, 3.2, 0.5, 2.8, 1.1, "geometry\ntransform, features", "#eeeeee")
    _arrow(ax, 4.6, 1.65, 6.4, 2.55)
    _arrow(ax, 4.6, 1.65, 3.9, 2.55)
    _box(ax, 7.0, 0.5, 2.4, 1.1, "verification\nOpen3D", "#eeeeee")
    _arrow(ax, 8.2, 1.65, 6.9, 2.55)
    _box(ax, 0.2, 4.35, 13.0, 0.7, "main.py (prepare, verify, run, analyze, all)  ·  config.py", "#f5f5f5")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_arch.png", dpi=DPI)
    plt.close(fig)


def make_all(tables, out_dir):
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    for scenario in FACTORS:
        _factor_figure(tables["summary_by_scenario"], scenario, fig_dir)
    _cost_figure(tables["summary_overall"], fig_dir)
    _arch_figure(fig_dir)
