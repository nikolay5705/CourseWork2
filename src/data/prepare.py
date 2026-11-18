import shutil
import time
from pathlib import Path

import numpy as np
import open3d as o3d
import pandas as pd

import config
from src.data.loader import read_ply


def _to_pcd(points):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    return pcd


def clean_points(points, name):
    points = points[np.all(np.isfinite(points), axis=1)]

    if name == "stereo":
        lo = np.percentile(points, config.STEREO_PERCENTILES[0], axis=0)
        hi = np.percentile(points, config.STEREO_PERCENTILES[1], axis=0)
        points = points[np.all((points >= lo) & (points <= hi), axis=1)]
    pcd = _to_pcd(points)
    _, ind = pcd.remove_statistical_outlier(
        nb_neighbors=config.SOR_NEIGHBORS, std_ratio=config.SOR_STD_RATIO
    )

    return points[np.asarray(ind)]


def voxel_downsample(points, min_points):
    if len(points) <= min_points:
        return points, None
    pcd = _to_pcd(points)
    diag = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
    lo, hi = 0.0, diag
    best = None

    for _ in range(18):
        mid = 0.5 * (lo + hi)

        if mid <= 0:
            break
        n = len(pcd.voxel_down_sample(mid).points)

        if n >= min_points:
            best = mid
            lo = mid
        else:
            hi = mid

    if best is None:
        return points, None
    out = np.asarray(pcd.voxel_down_sample(best).points)

    return out, best


def normalize(points):
    centered = points - points.mean(axis=0)
    diag = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))

    return centered / diag, diag


def prepare_cloud(name, raw_path, out_path):
    t0 = time.perf_counter()
    points = read_ply(raw_path)
    n_raw = len(points)
    cleaned = clean_points(points, name)
    n_clean = len(cleaned)
    dense, voxel = voxel_downsample(cleaned, config.MIN_DENSE_POINTS)
    normalized, scale = normalize(dense)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        points=normalized,
        n_raw=n_raw,
        n_clean=n_clean,
        scale=scale,
        voxel=-1.0 if voxel is None else voxel,
    )
    print(
        f"[prepare] {name}: raw={n_raw} clean={n_clean} final={len(normalized)} "
        f"voxel={voxel} scale={scale:.4g} ({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )


def load_prepared(name):
    z = np.load(config.DATA_PREPARED / f"{name}.npz")

    return {
        "points": z["points"],
        "n_raw": int(z["n_raw"]),
        "n_clean": int(z["n_clean"]),
        "scale": float(z["scale"]),
    }


def write_cloud_stats(results_dir, quick=False):
    rows = []

    for name in config.CLOUDS:
        d = load_prepared(name)
        rows.append(
            dict(
                cloud=name,
                n_raw=d["n_raw"],
                n_clean=d["n_clean"],
                n_work=config.n_work_for(len(d["points"]), quick),
                diag_raw=d["scale"],
            )
        )
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(Path(results_dir) / "cloud_stats.csv", index=False)


def prepare_all(src, force=False):
    config.DATA_RAW.mkdir(parents=True, exist_ok=True)
    config.DATA_PREPARED.mkdir(parents=True, exist_ok=True)
    src = Path(src).expanduser() if src else None

    for name in config.CLOUDS:
        raw = config.DATA_RAW / f"{name}.ply"

        if src is not None and (src / config.SRC_FILES[name]).exists():
            source = src / config.SRC_FILES[name]

            if not raw.exists() or raw.stat().st_size != source.stat().st_size:
                print(f"[prepare] copy {source} -> {raw}", flush=True)
                shutil.copyfile(source, raw)

        if not raw.exists():
            raise FileNotFoundError(f"{raw} відсутній і не знайдений у --src")
        out = config.DATA_PREPARED / f"{name}.npz"

        if force or not out.exists():
            prepare_cloud(name, raw, out)
        else:
            print(f"[prepare] {name}: вже підготовлено", flush=True)
    write_cloud_stats(config.RESULTS)
