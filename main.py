import argparse
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import pandas as pd

import config


def cmd_prepare(args):
    from src.data.prepare import prepare_all

    prepare_all(args.src, force=args.force)


def cmd_verify(args):
    from src.verification.open3d_check import run_verification

    run_verification(config.results_dir(args.quick), quick=args.quick)


def cmd_run(args):
    from src.experiments.runner import run_all

    run_all(quick=args.quick, fresh=args.fresh)


def cmd_analyze(args):
    from src.evaluation.aggregate import aggregate
    from src.evaluation.plots import make_all

    out_dir = config.results_dir(args.quick)
    raw = pd.read_csv(out_dir / "raw.csv")
    tables = aggregate(raw, out_dir)
    make_all(tables, out_dir)
    print(f"[analyze] збережено в {out_dir}", flush=True)


def cmd_snapshots(args):
    from src.evaluation.snapshots import make_snapshots

    make_snapshots(config.results_dir(args.quick))


def cmd_all(args):
    cmd_prepare(args)
    cmd_verify(args)
    cmd_run(args)
    cmd_analyze(args)
    cmd_snapshots(args)


def build_parser():
    parser = argparse.ArgumentParser(prog="main.py")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare")
    p.add_argument("--src", default=config.DEFAULT_SRC)
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_prepare, quick=False)

    p = sub.add_parser("verify")
    p.add_argument("--quick", action="store_true")
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("run")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--fresh", action="store_true")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("analyze")
    p.add_argument("--quick", action="store_true")
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("snapshots")
    p.add_argument("--quick", action="store_true")
    p.set_defaults(func=cmd_snapshots)

    p = sub.add_parser("all")
    p.add_argument("--src", default=config.DEFAULT_SRC)
    p.add_argument("--force", action="store_true")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--fresh", action="store_true")
    p.set_defaults(func=cmd_all)

    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    args.func(args)
