import argparse
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from joblib import Parallel, delayed

import config
from src.data.prepare import load_prepared
from src.evaluation.metrics import errors, is_success
from src.evaluation.plots import COLORS, FONT, MARKERS, _save
from src.experiments.pairs import make_pair
from src.experiments.runner import pair_rng
from src.experiments.scenarios import scenario_params
from src.icp.core import icp
from src.icp.variants import VARIANTS

DMAX_VALUES = [0.05, 0.1]
CASES = [
    ("base", "noise", 1, "Базові умови"),
    ("noise", "noise", 4, "Шум σ = 0,02"),
    ("outliers", "outliers", 3, "Викиди 20%"),
    ("overlap", "overlap", 3, "Перекриття 70%"),
    ("init", "init", 4, "Початковий кут 45°"),
]
COLUMNS = ["case", "dmax", "cloud", "seed", "variant", "E_R_deg", "E_t_pct", "iters", "stop", "success"]


def run_case(cloud, P, case, scenario, level, seed, n_work):
    from threadpoolctl import threadpool_limits

    params, _ = scenario_params(scenario, level)
    rng = pair_rng(seed, cloud, scenario, level)
    S, Q, S_clean, R_gt, t_gt, c = make_pair(P, rng, n_work, **params)
    rows = []

    with threadpool_limits(limits=1):
        for dmax in DMAX_VALUES:
            for variant in config.VARIANTS:
                R, t, iters, stop, _ = icp(variant, S, Q, dmax=dmax)
                e_r, e_t, _ = errors(R, t, R_gt, t_gt, S_clean, c)
                rows.append((case, dmax, cloud, seed, variant, e_r, e_t, iters, stop, is_success(e_r, e_t)))

    return rows


def main_run_rows(out_dir, seeds):
    raw = pd.read_csv(out_dir / "raw.csv")
    frames = []

    for case, scenario, level, _ in CASES:
        sub = raw[(raw["scenario"] == scenario) & (raw["level"] == level) & (raw["seed"] < seeds)]
        frames.append(sub.assign(case=case, dmax=config.DMAX)[COLUMNS])

    return pd.concat(frames, ignore_index=True)


def summarize(df):
    g = df.assign(success=df["success"].astype(float)).groupby(["case", "dmax", "variant"])
    out = g.agg(
        n=("success", "size"),
        success=("success", "mean"),
        ER_med=("E_R_deg", "median"),
        iters_med=("iters", "median"),
        conv=("stop", lambda s: (s == "converged").mean()),
        cycle=("stop", lambda s: (s == "cycle").mean()),
    ).reset_index()
    order = {c[0]: i for i, c in enumerate(CASES)}
    vorder = {v: i for i, v in enumerate(config.VARIANTS)}

    return out.sort_values(
        ["case", "dmax", "variant"],
        key=lambda s: s.map(order) if s.name == "case" else s.map(vorder) if s.name == "variant" else s,
    ).reset_index(drop=True)


def plot(summary, path):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.6))
    flat = axes.ravel()
    ticks = DMAX_VALUES + [config.DMAX]

    for ax, (case, _, _, title) in zip(flat, CASES):
        for v in config.VARIANTS:
            d = summary[(summary["case"] == case) & (summary["variant"] == v)]
            ax.plot(
                d["dmax"], d["success"], marker=MARKERS[v], color=COLORS[v],
                label=VARIANTS[v].label, linewidth=2.2, markersize=8,
            )
        ax.set_title(title, fontsize=FONT + 1)
        ax.set_ylim(-0.03, 1.05)
        ax.set_xticks(ticks, [str(x).replace(".", ",") for x in ticks])
        ax.set_xlabel("Поріг d_max, частка діагоналі", fontsize=FONT)
        ax.set_ylabel("Частка успішних запусків", fontsize=FONT)
        ax.grid(True, alpha=0.25)
    handles, labels = flat[0].get_legend_handles_labels()
    flat[-1].axis("off")
    flat[-1].legend(handles, labels, loc="center", fontsize=FONT + 1, frameon=False)
    fig.tight_layout()
    _save(fig, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=config.SEEDS)
    args = parser.parse_args()
    out_dir = config.RESULTS
    reference = main_run_rows(out_dir, args.seeds)
    rows = []

    for cloud in config.CLOUDS:
        P = load_prepared(cloud)["points"]
        n_work = config.n_work_for(len(P))
        tasks = [(case, sc, lv, s) for case, sc, lv, _ in CASES for s in range(args.seeds)]
        parts = Parallel(n_jobs=-2)(
            delayed(run_case)(cloud, P, case, sc, lv, s, n_work) for case, sc, lv, s in tasks
        )
        rows.extend(r for part in parts for r in part)
        print(f"[dmax] {cloud}: готово", flush=True)
    df = pd.concat([pd.DataFrame(rows, columns=COLUMNS), reference], ignore_index=True)
    df.to_csv(out_dir / "dmax.csv", index=False)
    summary = summarize(df)
    summary.to_csv(out_dir / "summary_dmax.csv", index=False)
    plot(summary, out_dir / "figures" / "dmax_success.png")
    print(summary.to_string(index=False), flush=True)
    print(f"[dmax] рядків: {len(df)}", flush=True)


if __name__ == "__main__":
    main()
