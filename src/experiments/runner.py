import os
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import config
from src.data.prepare import load_prepared, write_cloud_stats
from src.evaluation.metrics import errors, is_success
from src.experiments.pairs import make_pair
from src.experiments.scenarios import n_levels, scenario_names, scenario_params
from src.icp.core import CONVERGED, icp


def pair_rng(seed, cloud, scenario, level):
    ci = config.CLOUDS.index(cloud)
    si = scenario_names().index(scenario)

    return np.random.default_rng(np.random.SeedSequence([seed, ci, si, level]))


def run_pair(cloud, P, scenario, level, seed, n_work):
    from threadpoolctl import threadpool_limits

    params, value = scenario_params(scenario, level)
    rng = pair_rng(seed, cloud, scenario, level)
    S, Q, S_clean, R_gt, t_gt, c = make_pair(P, rng, n_work, **params)
    rows = []

    with threadpool_limits(limits=1):
        for variant in config.VARIANTS:
            R, t, iters, stop, ms = icp(variant, S, Q)
            e_r, e_t, e_pts = errors(R, t, R_gt, t_gt, S_clean, c)
            rows.append(
                dict(
                    cloud=cloud,
                    scenario=scenario,
                    level=level,
                    level_value=value,
                    seed=seed,
                    variant=variant,
                    E_R_deg=e_r,
                    E_t_pct=e_t,
                    E_pts_pct=e_pts,
                    iters=iters,
                    time_ms=ms,
                    stop=stop,
                    converged=stop == CONVERGED,
                    success=is_success(e_r, e_t),
                )
            )

    return rows


def _fmt_eta(seconds):
    seconds = int(max(seconds, 0))

    return f"{seconds // 3600:d}:{(seconds % 3600) // 60:02d}:{seconds % 60:02d}"


def run_cloud(cloud, n_seeds, n_work, n_jobs):
    P = load_prepared(cloud)["points"]
    tasks = [
        (scenario, level, seed)
        for scenario in scenario_names()
        for level in range(n_levels(scenario))
        for seed in range(n_seeds)
    ]
    total = len(tasks)
    group_total = {}

    for scenario, level, _ in tasks:
        group_total[(scenario, level)] = group_total.get((scenario, level), 0) + 1
    group_done = {k: 0 for k in group_total}
    rows = []
    done = 0
    t0 = time.perf_counter()
    gen = Parallel(n_jobs=n_jobs, return_as="generator_unordered")(
        delayed(run_pair)(cloud, P, scenario, level, seed, n_work)
        for scenario, level, seed in tasks
    )

    for out in gen:
        rows.extend(out)
        done += 1
        key = (out[0]["scenario"], out[0]["level"])
        group_done[key] += 1

        if group_done[key] == group_total[key]:
            elapsed = time.perf_counter() - t0
            eta = elapsed / done * (total - done)
            print(
                f"{cloud} {key[0]} {key[1] + 1}/{n_levels(key[0])} "
                f"done {done}/{total} залишилось ~{_fmt_eta(eta)}",
                flush=True,
            )

    return pd.DataFrame(rows, columns=config.RAW_COLUMNS)


def run_all(quick=False, fresh=False, n_jobs=-2):
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = "1"
    out_dir = config.results_dir(quick)
    partial_dir = out_dir / "raw_partial"
    partial_dir.mkdir(parents=True, exist_ok=True)
    n_seeds = config.QUICK_SEEDS if quick else config.SEEDS
    write_cloud_stats(out_dir, quick)
    frames = []

    for cloud in config.CLOUDS:
        path = partial_dir / f"{cloud}.csv"

        if fresh and path.exists():
            path.unlink()

        if path.exists():
            print(f"[run] {cloud}: пропуск, є {path.name}", flush=True)
            frames.append(pd.read_csv(path))
            continue
        P = load_prepared(cloud)["points"]
        n_work = config.n_work_for(len(P), quick)
        print(f"[run] {cloud}: n_work={n_work} seeds={n_seeds}", flush=True)
        df = run_cloud(cloud, n_seeds, n_work, n_jobs)
        df.to_csv(path, index=False)
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True)
    raw.to_csv(out_dir / "raw.csv", index=False)
    print(f"[run] raw.csv: {len(raw)} рядків", flush=True)

    return raw
