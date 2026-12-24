import numpy as np
import pandas as pd
from scipy.stats import binomtest

import config

KEYS = ["cloud", "scenario", "level", "seed"]
Z95 = 1.959964
ALPHA = 0.05


def wilson(k, n, z=Z95):
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1.0 - p) / n + z * z / (4 * n * n)) / denom

    return max(0.0, center - half), min(1.0, center + half)


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty(len(p))
    out[order] = np.minimum(1.0, adjusted)

    return out


def mcnemar(a, b):
    only_a = int((a & ~b).sum())
    only_b = int((b & ~a).sum())
    n = only_a + only_b
    p = binomtest(only_a, n).pvalue if n else 1.0

    return only_a, only_b, p


def compare_with_best(raw):
    wide = raw.pivot(index=KEYS, columns="variant", values="success").astype(bool)
    wins = wide[config.VARIANTS].sum()
    best = wins.idxmax()
    rest = [v for v in config.VARIANTS if v != best]
    tests = [mcnemar(wide[best], wide[v]) for v in rest]
    adjusted = dict(zip(rest, holm([t[2] for t in tests])))
    tests = dict(zip(rest, tests))
    rows = []

    for v in config.VARIANTS:
        lo, hi = wilson(wins[v], len(wide))
        only_best, only_v, p = tests.get(v, (0, 0, np.nan))
        rows.append(
            {
                "variant": v, "n": len(wide), "success": wins[v] / len(wide),
                "ci_low": lo, "ci_high": hi, "best": best,
                "only_best": only_best, "only_variant": only_v,
                "p": p, "p_holm": adjusted.get(v, np.nan),
            }
        )

    return pd.DataFrame(rows)


def stats_overall(raw):
    return compare_with_best(raw)


def stats_by_level(raw):
    parts = []

    for (scenario, level, value), sub in raw.groupby(["scenario", "level", "level_value"], sort=False):
        part = compare_with_best(sub)
        part.insert(0, "level_value", value)
        part.insert(0, "scenario", scenario)
        part["_o"] = list(config.SWEEPS).index(scenario) * 100 + level
        parts.append(part)
    out = pd.concat(parts).sort_values("_o", kind="stable")

    return out.drop(columns="_o").reset_index(drop=True)


def main():
    raw = pd.read_csv(config.RESULTS / "raw.csv")
    overall = stats_overall(raw)
    by_level = stats_by_level(raw)
    overall.to_csv(config.RESULTS / "stats_overall.csv", index=False)
    by_level.to_csv(config.RESULTS / "stats_by_level.csv", index=False)
    print(overall.to_string(index=False))


if __name__ == "__main__":
    main()
