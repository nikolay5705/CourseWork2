import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
from src.evaluation.draw_arch import draw_arch
from src.icp.variants import VARIANTS

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

DPI = 200
FIGSIZE = (7.5, 4.8)
FONT = 12
COLORS = {
    "p2p": "#1f77b4",
    "p2plane": "#ff7f0e",
    "gicp": "#2ca02c",
    "huber": "#9467bd",
    "tukey": "#d62728",
}
MARKERS = {"p2p": "o", "p2plane": "s", "gicp": "^", "huber": "D", "tukey": "v"}
LOG_FLOOR = 1e-4
OLD_FILES = ["fig_noise.png", "fig_outliers.png", "fig_overlap.png", "fig_init.png", "fig_cost.png"]

FACTORS = {
    "noise": "Рівень шуму σ, частка діагоналі",
    "outliers": "Частка викидів ρ, частка точок",
    "overlap": "Частка перекриття, частка точок",
    "init": "Початковий кут θ, °",
}
PANELS = [
    ("er", "ER_med", "Медіана похибки обертання E_R, °", True),
    ("et", "Et_med", "Медіана похибки зсуву E_t, % діагоналі", True),
    ("success", "success", "Частка успішних запусків", False),
]


def _save(fig, path):
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def _factor_panel(sub, scenario, suffix, col, ylabel, log, out_dir):
    fig, ax = plt.subplots(figsize=FIGSIZE)

    for v in config.VARIANTS:
        d = sub[sub["variant"] == v]
        y = d[col].to_numpy(dtype=float)

        if log:
            y = np.maximum(y, LOG_FLOOR)
        ax.plot(
            d["level_value"], y, marker=MARKERS[v], color=COLORS[v],
            label=VARIANTS[v].label, linewidth=2.2, markersize=8,
        )

    if log:
        ax.set_yscale("log")
    else:
        ax.set_ylim(0, 1.05)
    ax.set_xlabel(FACTORS[scenario], fontsize=FONT)
    ax.set_ylabel(ylabel, fontsize=FONT)
    ax.tick_params(labelsize=FONT - 1)
    ax.grid(True, which="both", alpha=0.25)

    if scenario == "overlap":
        ax.invert_xaxis()
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3,
        fontsize=FONT, frameon=False,
    )
    _save(fig, out_dir / f"{scenario}_{suffix}.png")


def _factor_figures(summary, scenario, out_dir):
    sub = summary[summary["scenario"] == scenario]

    for suffix, col, ylabel, log in PANELS:
        _factor_panel(sub, scenario, suffix, col, ylabel, log, out_dir)


def _bar_figure(data, col, ylabel, fname, out_dir, fmt):
    fig, ax = plt.subplots(figsize=FIGSIZE)
    labels = [VARIANTS[v].label for v in config.VARIANTS]
    values = data[col].to_numpy(dtype=float)
    bars = ax.bar(labels, values, color=[COLORS[v] for v in config.VARIANTS], width=0.65)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2, value, format(value, fmt),
            ha="center", va="bottom", fontsize=FONT,
        )
    ax.set_ylim(0, values.max() * 1.15)
    ax.set_ylabel(ylabel, fontsize=FONT)
    ax.tick_params(axis="x", labelsize=FONT - 1, rotation=0)
    ax.tick_params(axis="y", labelsize=FONT - 1)
    ax.grid(True, axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    _save(fig, out_dir / fname)


def _cost_figures(overall, out_dir):
    data = overall.set_index("variant").loc[config.VARIANTS]
    _bar_figure(data, "time_ms", "Середній час одного запуску, мс", "cost_time.png", out_dir, ".0f")
    _bar_figure(data, "iters", "Середня кількість ітерацій", "cost_iters.png", out_dir, ".1f")


def make_all(tables, out_dir):
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    for name in OLD_FILES:
        (fig_dir / name).unlink(missing_ok=True)

    for scenario in FACTORS:
        _factor_figures(tables["summary_by_scenario"], scenario, fig_dir)
    _cost_figures(tables["summary_overall"], fig_dir)
    draw_arch(fig_dir)
