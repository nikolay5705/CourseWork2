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
STOPS = [
    ("conv", "Зійшовся", "#2ca02c"),
    ("cycle", "Зациклився", "#ff7f0e"),
    ("limit", "Вичерпав ліміт", "#7f7f7f"),
]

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

ITERS_PANEL = ("iters", "iters_conv", "Медіана ітерацій до збіжності", False)


def _save(fig, path):
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def _draw_factor(ax, sub, scenario, col, ylabel, log):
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
    elif col == "success":
        ax.set_ylim(0, 1.05)
    else:
        ax.set_ylim(bottom=0)
    ax.set_xlabel(FACTORS[scenario], fontsize=FONT)
    ax.set_ylabel(ylabel, fontsize=FONT)
    ax.tick_params(labelsize=FONT - 1)
    ax.grid(True, which="both", alpha=0.25)

    if scenario == "overlap":
        ax.invert_xaxis()


def _factor_figures(summary, scenario, out_dir):
    sub = summary[summary["scenario"] == scenario]

    for suffix, col, ylabel, log in PANELS + [ITERS_PANEL]:
        fig, ax = plt.subplots(figsize=FIGSIZE)
        _draw_factor(ax, sub, scenario, col, ylabel, log)
        ax.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3,
            fontsize=FONT, frameon=False,
        )
        _save(fig, out_dir / f"{scenario}_{suffix}.png")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.0))

    for ax, (suffix, col, ylabel, log) in zip(axes, PANELS):
        _draw_factor(ax, sub, scenario, col, ylabel, log)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=FONT, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    _save(fig, out_dir / f"fig_{scenario}.png")


def _draw_bars(ax, data, col, ylabel, fmt):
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


def _cost_figures(overall, out_dir):
    data = overall.set_index("variant").loc[config.VARIANTS]
    bars = [
        ("time_ms", "Середній час одного запуску, мс", "cost_time.png", ".0f"),
        ("iters_conv", "Медіана ітерацій до збіжності", "cost_iters.png", ".0f"),
    ]

    for col, ylabel, fname, fmt in bars:
        fig, ax = plt.subplots(figsize=FIGSIZE)
        _draw_bars(ax, data, col, ylabel, fmt)
        _save(fig, out_dir / fname)

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))

    for ax, (col, ylabel, fname, fmt) in zip(axes, bars):
        _draw_bars(ax, data, col, ylabel, fmt)
    fig.tight_layout()
    _save(fig, out_dir / "fig_cost.png")


def _stop_figure(overall, out_dir):
    data = overall.set_index("variant").loc[config.VARIANTS]
    labels = [VARIANTS[v].label for v in config.VARIANTS]
    bottom = np.zeros(len(labels))
    fig, ax = plt.subplots(figsize=FIGSIZE)

    for col, label, color in STOPS:
        values = data[col].to_numpy(dtype=float) * 100.0
        ax.bar(labels, values, bottom=bottom, label=label, color=color, width=0.65)

        for i, value in enumerate(values):
            if value >= 4.0:
                ax.text(i, bottom[i] + value / 2, f"{value:.0f}%", ha="center", va="center", fontsize=FONT, color="white")
        bottom += values
    ax.set_ylim(0, 100)
    ax.set_ylabel("Частка запусків, %", fontsize=FONT)
    ax.tick_params(labelsize=FONT - 1)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=FONT, frameon=False)
    _save(fig, out_dir / "stop_reasons.png")


def make_all(tables, out_dir):
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    for scenario in FACTORS:
        _factor_figures(tables["summary_by_scenario"], scenario, fig_dir)
    _cost_figures(tables["summary_overall"], fig_dir)
    _stop_figure(tables["summary_overall"], fig_dir)
    draw_arch(fig_dir)
