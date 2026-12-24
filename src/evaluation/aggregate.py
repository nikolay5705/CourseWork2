import numpy as np
import pandas as pd

import config


def _q1(x):
    return x.quantile(0.25)


def _q3(x):
    return x.quantile(0.75)


def _stops(g):
    return pd.DataFrame(
        {
            "iters_conv": g.apply(
                lambda d: d.loc[d["stop"] == "converged", "iters"].median(), include_groups=False
            ),
            "conv": g["stop"].agg(lambda s: (s == "converged").mean()),
            "cycle": g["stop"].agg(lambda s: (s == "cycle").mean()),
            "limit": g["stop"].agg(lambda s: (s == "limit").mean()),
        }
    )


def summary_by_scenario(raw):
    g = raw.groupby(["scenario", "level", "level_value", "variant"], sort=False)
    out = g.agg(
        ER_med=("E_R_deg", "median"),
        ER_q1=("E_R_deg", _q1),
        ER_q3=("E_R_deg", _q3),
        Et_med=("E_t_pct", "median"),
        Ep_med=("E_pts_pct", "median"),
        success=("success", "mean"),
        iters=("iters", "mean"),
        time_ms=("time_ms", "mean"),
    ).join(_stops(g)).reset_index()
    order = {s: i for i, s in enumerate(config.SWEEPS)}
    vorder = {v: i for i, v in enumerate(config.VARIANTS)}
    out["_s"] = out["scenario"].map(order)
    out["_v"] = out["variant"].map(vorder)
    out = out.sort_values(["_s", "level", "_v"]).drop(columns=["_s", "_v"])

    return out[
        ["scenario", "level", "level_value", "variant", "ER_med", "ER_q1", "ER_q3",
         "Et_med", "Ep_med", "success", "iters", "time_ms", "iters_conv", "conv", "cycle", "limit"]
    ].drop(columns=["level"]).reset_index(drop=True)


def summary_baseline(raw):
    sub = raw[
        (raw["scenario"] == "noise")
        & np.isclose(raw["level_value"], config.BASELINE_SIGMA)
    ]
    grouped = sub.groupby("variant")
    g = grouped.agg(
        ER_med=("E_R_deg", "median"),
        Et_med=("E_t_pct", "median"),
        Ep_med=("E_pts_pct", "median"),
        success=("success", "mean"),
        iters=("iters", "mean"),
        time_ms=("time_ms", "mean"),
    ).join(_stops(grouped))

    return g.reindex(config.VARIANTS).reset_index()


def summary_by_cloud(raw):
    g = raw.groupby(["cloud", "variant"]).agg(
        ER_med=("E_R_deg", "median"),
        Et_med=("E_t_pct", "median"),
        success=("success", "mean"),
        time_ms=("time_ms", "mean"),
    ).reset_index()
    g["_c"] = g["cloud"].map({c: i for i, c in enumerate(config.CLOUDS)})
    g["_v"] = g["variant"].map({v: i for i, v in enumerate(config.VARIANTS)})

    return g.sort_values(["_c", "_v"]).drop(columns=["_c", "_v"]).reset_index(drop=True)


def summary_overall(raw):
    grouped = raw.groupby("variant")
    g = grouped.agg(
        ER_med=("E_R_deg", "median"),
        success=("success", "mean"),
        iters=("iters", "mean"),
        time_ms=("time_ms", "mean"),
    ).join(_stops(grouped))

    return g.reindex(config.VARIANTS).reset_index()


def aggregate(raw, out_dir):
    raw = raw.copy()
    raw["success"] = raw["success"].astype(float)
    raw["converged"] = raw["converged"].astype(float)
    tables = {
        "summary_by_scenario": summary_by_scenario(raw),
        "summary_baseline": summary_baseline(raw),
        "summary_by_cloud": summary_by_cloud(raw),
        "summary_overall": summary_overall(raw),
    }

    for name, df in tables.items():
        df.to_csv(out_dir / f"{name}.csv", index=False)

    return tables
