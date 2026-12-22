"""Compare accelerated binary fits with A19's public scikit-learn estimators.

Run from the repository root. Every feature row belongs to a recorded call.
"""

import os
import sys
from pathlib import Path
from unittest.mock import patch

for variable in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[variable] = "1"

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "audit/src"), str(ROOT / "refits/src")]

# Configure the BLAS environment and project import paths before loading the engines.
import engines
import numpy as np
import pandas as pd
import selection as s

CUTS = (0.5, 0.35, 0.65)


def multiplicities(task, draw, n):
    if draw < 0:
        return np.ones(n, dtype=int)
    seed = (
        270001 + draw
        if task in ("Goat", s.UK)
        else [310031, s.SPECIES.index(task), draw]
    )
    indices = np.random.default_rng(seed).integers(0, n, n)
    return np.bincount(indices, minlength=n)


def held_fits():
    """Exercise all 16 A19 model seeds and two training compositions per task."""
    distinct_seeds = set()
    rows = ties = 0
    for i, task in enumerate([*s.SPECIES, s.UK]):
        x, y, g, _, _, ids, _ = s.data(task)
        for j, draw in enumerate((-1, 0)):
            f = multiplicities(task, draw, len(ids))
            assert draw < 0 or (f.min() == 0 and f.max() > 1)
            outer, _ = s.partition(task, s.SPLIT + (i + j) % 3)
            # Use the first supported holdout. Do not use outcomes of a fit for selection.
            for k in range(4):
                tr = (outer != k) & (f[g] > 0)
                te = (outer == k) & (f[g] > 0)
                if te.any() and np.unique(y[tr]).size == 2:
                    break
            else:
                raise AssertionError((task, draw, "no outer test"))
            assert not np.intersect1d(g[tr], g[te]).size
            seed = s.SEED + 10 * (i % 4) + (2 * (i // 4) + j)
            distinct_seeds.add(seed)
            args = (x[tr], y[tr], f[g[tr]], x[te], 2, seed)
            # Capture the actual public estimator seeds, including the initial
            # random integer each scikit-learn tree uses for node splitting.
            fitted = []

            def capture(cls, seen):
                def instantiate(**kwargs):
                    model = cls(**kwargs)
                    seen.append(model)
                    return model

                return instantiate

            with (
                patch.object(
                    s,
                    "RandomForestClassifier",
                    capture(s.RandomForestClassifier, fitted),
                ),
                patch.object(
                    s, "ExtraTreesClassifier", capture(s.ExtraTreesClassifier, fitted)
                ),
            ):
                reference, cols = s.probabilities(*args)
            assert len(fitted) == 2
            for model in fitted:
                seeds = tuple(
                    int(np.random.RandomState(t.random_state).randint(0, 2**31 - 1))
                    for t in model.estimators_
                )
                assert len(seeds) == 16 and seeds == engines.seeds(seed)
            fast, chosen = engines.fast(*args)
            assert cols == chosen
            np.testing.assert_array_equal(
                fast, reference, err_msg=f"{task}, draw {draw}, seed {seed}"
            )
            for cutoff in CUTS:
                np.testing.assert_array_equal(
                    fast[:, :, 1] > cutoff, reference[:, :, 1] > cutoff
                )
                ties += int((reference[:, :, 1] == cutoff).sum())
            rows += te.sum()
    assert distinct_seeds == {s.SEED + 10 * f + k for f in range(4) for k in range(4)}
    print(
        f"Matched 16 paired fits on eight tasks, all four candidates, {rows} held rows, "
        f"all 16 seeds and three cutoffs ({ties} exact ties)."
    )


def nested():
    """Refit one whole resampled nested comparison, including all candidate probabilities."""
    task = "Goat"
    _, _, g, *_ = s.data(task)
    f = multiplicities(task, 0, int(g.max()) + 1)
    args = (task, s.SPLIT, s.SEED, f)
    public = s.probabilities
    trace = []

    def record(*a):
        result = public(*a)
        trace.append((a[-1], *result))
        return result

    with patch.object(s, "probabilities", record):
        expected = s.evaluate(*args, detail=True)
    n = len(trace)

    def compare(*a):
        seed, pr, cols = trace.pop(0)
        actual, indices = engines.fast(*a)
        assert seed == a[-1] and cols == indices
        np.testing.assert_array_equal(actual, pr)
        return actual, indices

    with patch.object(s, "probabilities", compare):
        observed = s.evaluate(*args, detail=True)
    assert not trace and n > 0
    for i in range(3):
        pd.testing.assert_frame_equal(
            pd.DataFrame(expected[i]), pd.DataFrame(observed[i]), check_exact=True
        )
    for i in (3, 4):
        for policy in ("file", "strict"):
            np.testing.assert_array_equal(expected[i][policy], observed[i][policy])
    prior = (
        pd.read_csv(ROOT / "audit/tables/27_draws.csv")
        .query("task=='Goat' and source=='cluster' and draw==0")
        .iloc[0]
    )
    assert prior.status == "ok" and prior.units == np.count_nonzero(f)
    for row in observed[0]:
        if row["weight"] == "unit":
            for metric in ("f1", "brier"):
                np.testing.assert_allclose(
                    row[metric], prior[row["policy"] + "_" + metric], rtol=0, atol=1e-10
                )
    print(
        f"Matched all {n} nested training splits for resampled goat valence draw 0, "
        "model choices, thresholds, probabilities and A27 scores."
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions are required.")
    assert s.probabilities is engines.reference and s.probabilities is not engines.fast
    held_fits()
    nested()
