import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

import config
from src.evaluation.plots import COLORS, LOG_FLOOR, MARKERS, STOPS
from src.experiments.dmax_sweep import CASES
from src.icp.variants import VARIANTS

DPI = 200
FONT = 11
STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "font.size": FONT,
}
XLABELS = {
    "noise": "Рівень шуму $\\sigma$, частка діагоналі",
    "outliers": "Частка викидів $\\rho$, %",
    "overlap": "Ступінь перекриття $f$, %",
    "init": "Початковий кут $\\theta$, °",
}
XSCALE = {"noise": 1, "outliers": 100, "overlap": 100, "init": 1}
PANELS = [
    ("success", "Частка успішних запусків, %", "а)"),
    ("ER_med", "Медіана $E_R$, °", "б)"),
    ("Et_med", "Медіана $E_t$, % діагоналі", "в)"),
    ("iters_conv", "Медіана ітерацій до збіжності", "г)"),
]


def _comma(value, _):
    return f"{value:g}".replace(".", ",")


def _lines(ax, sub, xcol, ycol, scale=1.0, log=False):
    for v in config.VARIANTS:
        d = sub[sub["variant"] == v].sort_values(xcol)
        y = d[ycol].to_numpy(dtype=float) * scale

        if log:
            y = np.maximum(y, LOG_FLOOR)
        ax.plot(d[xcol], y, marker=MARKERS[v], color=COLORS[v], label=VARIANTS[v].label,
                linewidth=1.8, markersize=6)
    ax.grid(True, which="both", alpha=0.25)


def _save(fig, name):
    path = config.RESULTS / "figures" / "report"
    path.mkdir(parents=True, exist_ok=True)
    fig.savefig(path / name, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def series_figure(summary, scenario):
    sub = summary[summary["scenario"] == scenario].copy()
    sub["x"] = sub["level_value"] * XSCALE[scenario]
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.6))

    for ax, (col, ylabel, letter) in zip(axes.flat, PANELS):
        log = col.startswith("E") and scenario != "init"
        _lines(ax, sub, "x", col, 100.0 if col == "success" else 1.0, log)
        ax.xaxis.set_major_formatter(FuncFormatter(_comma))
        ax.yaxis.set_major_formatter(FuncFormatter(_comma))

        if log:
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(FuncFormatter(_comma))
            ax.yaxis.set_minor_formatter(plt.NullFormatter())
        elif col == "success":
            ax.set_ylim(-3, 105)
        else:
            ax.set_ylim(bottom=0)

        if scenario == "overlap":
            ax.invert_xaxis()
        ax.set_xlabel(XLABELS[scenario])
        ax.set_ylabel(ylabel)
        ax.set_title(letter, loc="left", fontsize=FONT)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False)
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    _save(fig, f"{scenario}.png")


def convergence_figure(overall):
    data = overall.set_index("variant").loc[config.VARIANTS]
    labels = [VARIANTS[v].label for v in config.VARIANTS]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9))
    ax = axes[0]
    values = data["iters_conv"].to_numpy(dtype=float)
    ax.bar(labels, values, color=[COLORS[v] for v in config.VARIANTS], width=0.65)

    for i, value in enumerate(values):
        ax.text(i, value, f"{value:.0f}", ha="center", va="bottom")
    ax.set_ylim(0, values.max() * 1.15)
    ax.set_ylabel("Медіана ітерацій до збіжності")
    ax.set_title("а)", loc="left", fontsize=FONT)
    ax = axes[1]
    bottom = np.zeros(len(labels))

    for col, label, color in STOPS:
        values = data[col].to_numpy(dtype=float) * 100.0
        ax.bar(labels, values, bottom=bottom, color=color, label=label, width=0.65)

        for i, value in enumerate(values):
            if value >= 4.0:
                text = f"{value:.1f}".replace(".", ",")
                ax.text(i, bottom[i] + value / 2, text, ha="center", va="center", color="white")
        bottom += values
    ax.set_ylim(0, 100)
    ax.set_ylabel("Частка запусків, %")
    ax.set_title("б)", loc="left", fontsize=FONT)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False)

    for ax in axes:
        ax.tick_params(axis="x", labelsize=FONT - 1.5)
        ax.grid(True, axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    fig.tight_layout()
    _save(fig, "convergence.png")


def dmax_figure(summary):
    fig, axes = plt.subplots(1, 4, figsize=(10.8, 3.4), sharey=True)
    cases = [c for c in CASES if c[0] != "base"]

    for ax, (case, _, _, title), letter in zip(axes, cases, "абвг"):
        sub = summary[summary["case"] == case]
        _lines(ax, sub, "dmax", "success", 100.0)
        ax.set_xticks([0.05, 0.1, 0.2])
        ax.xaxis.set_major_formatter(FuncFormatter(_comma))
        ax.set_ylim(-3, 105)
        ax.set_xlabel("Поріг $d_{max}$, частка діагоналі", fontsize=FONT - 1)
        ax.set_title(f"{letter}) {title[0].lower()}{title[1:]}", fontsize=FONT)
    axes[0].set_ylabel("Частка успішних запусків, %")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    _save(fig, "dmax.png")


def main():
    by_scenario = pd.read_csv(config.RESULTS / "summary_by_scenario.csv")
    overall = pd.read_csv(config.RESULTS / "summary_overall.csv")
    dmax = pd.read_csv(config.RESULTS / "summary_dmax.csv")

    with plt.rc_context(STYLE):
        for scenario in config.SWEEPS:
            series_figure(by_scenario, scenario)
        convergence_figure(overall)
        dmax_figure(dmax)


if __name__ == "__main__":
    main()
