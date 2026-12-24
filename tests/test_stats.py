import numpy as np
import pandas as pd

import config
from src.evaluation.stats import compare_with_best, holm, mcnemar, wilson


def test_wilson_known_values():
    lo, hi = wilson(45, 60)
    assert abs(lo - 0.6277) < 1e-3
    assert abs(hi - 0.8422) < 1e-3
    assert wilson(60, 60)[1] == 1.0
    assert wilson(0, 60)[0] == 0.0


def test_mcnemar_exact():
    a = np.array([True] * 6 + [False])
    b = np.array([False] * 6 + [False])
    assert mcnemar(a, b) == (6, 0, 0.03125)
    assert mcnemar(a, a) == (0, 0, 1.0)


def test_holm_is_monotone():
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_compare_with_best_picks_leader():
    rows = [
        {"cloud": "c", "scenario": "noise", "level": 0, "seed": s, "variant": v,
         "success": v == "tukey" or s < 5}
        for s in range(20) for v in config.VARIANTS
    ]
    out = compare_with_best(pd.DataFrame(rows)).set_index("variant")
    assert set(out["best"]) == {"tukey"}
    assert out.loc["p2p", "only_best"] == 15
    assert out.loc["p2p", "p_holm"] < 0.001
