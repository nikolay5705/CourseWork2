import argparse
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpecFromSubplotSpec

import config
from src.data.prepare import load_prepared
from src.evaluation.metrics import errors, is_success
from src.evaluation.snapshots import _project as project
from src.evaluation.snapshots import _view_matrix as view_matrix
from src.experiments.pairs import make_pair
from src.experiments.runner import pair_rng
from src.experiments.scenarios import scenario_params
from src.geometry.transform import rodrigues
from src.icp.core import icp
from src.icp.variants import VARIANTS

DPI = 250
FONTS = ["Times New Roman", "DejaVu Serif"]
COLOR_Q = "#9AA3B0"
COLOR_S = "#2E6DA4"
COLOR_OUT = "#D62728"
POINT_SIZE = 1.5
OUTLIER_SIZE = 1.5
OUTLIER_MIN_SHIFT = 0.05
VIEW = {"azim": 35.0, "elev": 25.0}
MARGIN = 0.04
VIEW_NAMES = ("спереду", "збоку")

SCENARIOS = {
    "control": ("noise", 0, "Контроль: σ = 0, ρ = 0, θ = 10°"),
    "outliers": ("outliers", 5, "Викиди: ρ = 0,40"),
    "noise": ("noise", 5, "Шум: σ = 0,03"),
    "init": ("init", 5, "Великий початковий кут: θ = 60°"),
}


def build_case(P, cloud, scenario, seed):
    sweep, level, _ = SCENARIOS[scenario]
    params, _ = scenario_params(sweep, level)
    rng = pair_rng(seed, cloud, sweep, level)
    n_work = config.n_work_for(len(P))
    S, Q, S_clean, R_gt, t_gt, c = make_pair(P, rng, n_work, **params)
    outliers = np.linalg.norm(S - S_clean, axis=1) > OUTLIER_MIN_SHIFT if params["rho"] > 0 else None
    results = {}

    for variant in config.VARIANTS:
        R, t, iters, converged, ms = icp(variant, S, Q)
        e_r, e_t, _ = errors(R, t, R_gt, t_gt, S_clean, c)
        results[variant] = dict(
            aligned=S @ R.T + t, e_r=e_r, e_t=e_t, ok=is_success(e_r, e_t), iters=iters,
        )

    return S, Q, outliers, results


def reference_views(P, cloud):
    sweep, level, _ = SCENARIOS["init"]
    params, _ = scenario_params(sweep, level)
    rng = pair_rng(0, cloud, sweep, level)
    _, _, _, R_gt, _, _ = make_pair(P, rng, config.n_work_for(len(P)), **params)
    front = view_matrix(**VIEW) @ R_gt.T
    quarter = rodrigues(np.array([0.0, 0.0, np.pi / 2]))

    return front, quarter @ front


def view_limits(arrays, M):
    xs = []
    ys = []

    for a in arrays:
        x, y = project(a, M)
        xs.append(x)
        ys.append(y)
    x0, x1 = min(v.min() for v in xs), max(v.max() for v in xs)
    y0, y1 = min(v.min() for v in ys), max(v.max() for v in ys)
    dx = (x1 - x0) * MARGIN
    dy = (y1 - y0) * MARGIN

    return (x0 - dx, x1 + dx), (y0 - dy, y1 + dy)


def draw_view(ax, Q, S_pts, outliers, limits, M, caption):
    xlim, ylim = limits
    keep = np.ones(len(S_pts), dtype=bool) if outliers is None else ~outliers

    if outliers is not None and outliers.any():
        ox, oy = project(S_pts[outliers], M)
        ax.scatter(ox, oy, c=COLOR_OUT, s=OUTLIER_SIZE, linewidths=0, zorder=1, rasterized=True)
    qx, qy = project(Q, M)
    ax.scatter(qx, qy, c=COLOR_Q, s=POINT_SIZE, linewidths=0, zorder=2, rasterized=True)
    sx, sy = project(S_pts[keep], M)
    ax.scatter(sx, sy, c=COLOR_S, s=POINT_SIZE, linewidths=0, zorder=3, rasterized=True)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    ax.annotate(caption, (0.5, 0.0), xycoords="axes fraction", xytext=(0, -13),
                textcoords="offset points", ha="center", va="top", fontsize=10, style="italic")


def draw_title(ax, title, line, ok):
    ax.axis("off")
    ax.annotate(title, (0.5, 1.0), xycoords="axes fraction", xytext=(0, 38),
                textcoords="offset points", ha="center", va="bottom", fontsize=13, fontweight="bold")
    ax.annotate(line, (0.5, 1.0), xycoords="axes fraction", xytext=(0, 21),
                textcoords="offset points", ha="center", va="bottom", fontsize=11)

    if ok is not None:
        ax.annotate("успіх" if ok else "невдача", (0.5, 1.0), xycoords="axes fraction",
                    xytext=(0, 5), textcoords="offset points", ha="center", va="bottom",
                    fontsize=11, fontweight="bold", color="#1B7A3D" if ok else "#B01E1E")


def panels(S, results):
    items = [("До реєстрації", S, "S і Q, початкове положення", None)]

    for variant in config.VARIANTS:
        r = results[variant]
        items.append((
            VARIANTS[variant].label, r["aligned"],
            f"E_R = {r['e_r']:.2f}°, E_t = {r['e_t']:.1f} %", r["ok"],
        ))

    return items


def draw_cell(fig, spec, item, Q, outliers, ctx, vertical):
    title, pts, line, ok = item
    (limits_f, limits_s), (M_f, M_s) = ctx
    holder = fig.add_subplot(spec)
    draw_title(holder, title, line, ok)

    if vertical:
        sub = GridSpecFromSubplotSpec(2, 1, subplot_spec=spec, hspace=0.3)
    else:
        widths = [limits_f[0][1] - limits_f[0][0], limits_s[0][1] - limits_s[0][0]]
        sub = GridSpecFromSubplotSpec(1, 2, subplot_spec=spec, wspace=0.08, width_ratios=widths)
    ax_f = fig.add_subplot(sub[0])
    ax_s = fig.add_subplot(sub[1])
    draw_view(ax_f, Q, pts, outliers, limits_f, M_f, VIEW_NAMES[0])
    draw_view(ax_s, Q, pts, outliers, limits_s, M_s, VIEW_NAMES[1])


def save_grid(items, Q, outliers, ctx, rows, cols, vertical, figsize, path, hspace, top):
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(rows, cols, left=0.01, right=0.99, bottom=0.03, top=top,
                          wspace=0.12, hspace=hspace)

    for i, item in enumerate(items):
        draw_cell(fig, gs[i // cols, i % cols], item, Q, outliers, ctx, vertical)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.1, facecolor="white")
    plt.close(fig)


def save_view(item, Q, outliers, ctx, which, path):
    title, pts, line, ok = item
    (limits_f, limits_s), (M_f, M_s) = ctx
    limits, M = (limits_f, M_f) if which == 0 else (limits_s, M_s)
    width = 4.6
    plot_h = width * (limits[1][1] - limits[1][0]) / (limits[0][1] - limits[0][0])
    head = 0.9
    fig = plt.figure(figsize=(width, plot_h + head))
    ax = fig.add_axes([0, 0, 1, plot_h / (plot_h + head)])
    holder = fig.add_axes([0, 0, 1, plot_h / (plot_h + head)])
    draw_title(holder, title, line, ok)
    draw_view(ax, Q, pts, outliers, limits, M, VIEW_NAMES[which])
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.1, facecolor="white")
    plt.close(fig)


def save_single(item, Q, outliers, ctx, path):
    fig = plt.figure(figsize=(7.2, 4.6))
    gs = fig.add_gridspec(1, 1, left=0.01, right=0.99, bottom=0.03, top=0.84)
    draw_cell(fig, gs[0, 0], item, Q, outliers, ctx, False)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.1, facecolor="white")
    plt.close(fig)


def render_scenario(P, cloud, scenario, seed, out_dir, views):
    S, Q, outliers, results = build_case(P, cloud, scenario, seed)
    items = panels(S, results)
    arrays = [Q if outliers is None else Q, S if outliers is None else S[~outliers]]

    for r in results.values():
        arrays.append(r["aligned"] if outliers is None else r["aligned"][~outliers])
    ctx = ([view_limits(arrays, M) for M in views], views)
    created = []

    with plt.rc_context({"font.family": "serif", "font.serif": FONTS}):
        row_path = out_dir / f"{scenario}.png"
        grid_path = out_dir / f"{scenario}_2x3.png"
        save_grid(items, Q, outliers, ctx, 1, 6, True, (18, 6.2), row_path, 0.0, 0.8)
        save_grid(items, Q, outliers, ctx, 2, 3, False, (12, 7.4), grid_path, 0.62, 0.9)
        created += [row_path, grid_path]
        single_dir = out_dir / scenario
        single_dir.mkdir(parents=True, exist_ok=True)

        for name, item in zip(["before"] + config.VARIANTS, items):
            p = single_dir / f"{name}.png"
            save_single(item, Q, outliers, ctx, p)
            created.append(p)

            for which, suffix in enumerate(["front", "side"]):
                pv = single_dir / f"{name}_{suffix}.png"
                save_view(item, Q, outliers, ctx, which, pv)
                created.append(pv)

    return created, results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cloud", default="sfm_patchmatch", choices=config.CLOUDS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(config.RESULTS / "figures" / "registration"))
    args = parser.parse_args()

    out_dir = Path(args.out)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    P = load_prepared(args.cloud)["points"]
    views = reference_views(P, args.cloud)
    all_created = []
    summary = []

    for scenario in SCENARIOS:
        created, results = render_scenario(P, args.cloud, scenario, args.seed, out_dir, views)
        all_created += created
        ok = [VARIANTS[v].label for v in config.VARIANTS if results[v]["ok"]]
        bad = [VARIANTS[v].label for v in config.VARIANTS if not results[v]["ok"]]
        summary.append((SCENARIOS[scenario][2], ok, bad, results))
        print(f"[show_results] {scenario}: готово", flush=True)

    print("\nСтворені файли:")

    for p in all_created:
        print(f"  {p}")

    print("\nПідсумок:")

    for title, ok, bad, results in summary:
        print(f"  {title}")
        print(f"    успіх:   {', '.join(ok) or '-'}")
        print(f"    невдача: {', '.join(bad) or '-'}")

        for v in config.VARIANTS:
            r = results[v]
            print(f"      {v:8s} E_R={r['e_r']:.3f}°  E_t={r['e_t']:.3f} %  iters={r['iters']}")


if __name__ == "__main__":
    main()
