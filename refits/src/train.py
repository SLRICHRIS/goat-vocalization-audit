"""Phase 31 paired whole-animal refits using the published A19 procedure."""

import os

for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "audit/src"))
import engines
import selection as s

T = Path("refits/tables")
N = 256
TASKS = s.SPECIES
NAMES = ("file", "strict")


def counts(task, j):
    n = len(s.data(task)[5])
    if j < 0:
        return np.ones(n, dtype=int)
    rng = np.random.default_rng(
        270001 + j if task == "Goat" else [310031, TASKS.index(task), j]
    )
    return np.bincount(rng.integers(0, n, n), minlength=n)


def compact(y, g, pr, cut, h):
    """One set of unweighted confusion counts and summed two-class Brier per ID."""
    n = g.max() + 1
    parts = []
    for arm in NAMES:
        p = pr[arm]
        k = 2 * y + (p[:, 1] > cut[arm]).astype(int)
        cm = np.bincount(4 * g[h] + k[h], minlength=n * 4).reshape(n, 4)
        loss = np.bincount(
            g[h], weights=((p[h] - np.eye(2)[y[h]]) ** 2).sum(axis=1), minlength=n
        )
        parts.extend([cm, loss[:, None]])
    return np.column_stack(parts)


def train_one(task, rep, freq):
    decisions = []
    orig = s.choose

    def record(*args, **kw):
        result = orig(*args, **kw)
        picks, share = result
        best = s.best(picks)
        decisions.append((best, picks[best][2]))
        return result

    s.choose = record
    try:
        rows, _, _, pr, cuts = s.evaluate(task, s.SPLIT + rep, s.SEED, freq)
    finally:
        s.choose = orig
    outer = s.partition(task, s.SPLIT + rep)[0]
    _, y, g, *_ = s.data(task)
    active = freq[g] > 0
    folds = np.unique(outer[active])
    assert len(decisions) == 2 * len(folds)
    key = " ".join(
        f"{f}:" + ",".join(f"{m}@{t}" for m, t in decisions[2 * i : 2 * i + 2])
        for i, f in enumerate(folds)
    )
    metrics = {
        f"{z['weight']}_{z['policy']}_{name}": z[name]
        for z in rows
        for name in ("f1", "brier")
    }
    metrics["choices"] = key
    metrics["test_folds"] = len(folds)
    return metrics, compact(y, g, pr, cuts, active)


def job(pair):
    task, j = pair
    freq = counts(task, j)
    rows = []
    ids = []
    for rep in range(3):
        row = dict(task=task, draw=j, rep=rep, units=int((freq > 0).sum()), status="ok")
        try:
            metrics, cm = train_one(task, rep, freq)
            row.update(metrics)
            for i in np.flatnonzero(freq):
                ids.append((task, j, rep, i, *cm[i]))
        except (s.Unsupported, ConvergenceWarning) as e:
            row["status"] = str(e).splitlines()[0]
        rows.append(row)
    return rows, ids


def write(d, name):
    d.to_csv(
        T / name,
        index=False,
        float_format="%.16g",
        compression={"method": "gzip", "mtime": 0} if name.endswith(".gz") else None,
    )


def init():
    engines.install()
    for t in TASKS:
        for rep in range(3):
            s.partition(t, s.SPLIT + rep)


def run(workers, reference=False):
    start = time.time()
    tasks = [(task, j) for j in range(-1, N) for task in TASKS]
    init()
    if reference:
        s.probabilities = engines.reference
    count_rows = [
        (task, j, i, code, m)
        for task, j in tasks
        for i, (code, m) in enumerate(zip(s.data(task)[5], counts(task, j)))
    ]
    write(
        pd.DataFrame(
            count_rows, columns=["task", "draw", "unit", "animal_id", "multiplicity"]
        ),
        "31_weights.csv.gz",
    )
    rr = []
    ss = []
    with ProcessPoolExecutor(
        max_workers=workers, initializer=None if reference else init
    ) as pool:
        for i, (rows, ids) in enumerate(pool.map(job, tasks, chunksize=1)):
            rr.extend(rows)
            ss.extend(ids)
            if (i + 1) % 112 == 0 or i == 6 or (i + 1) == len(tasks):
                print(
                    f"{i + 1}/{len(tasks)} tasks in {time.time() - start:.1f} seconds",
                    flush=True,
                )
    r = pd.DataFrame(rr)
    write(r, "31_fits.csv.gz")
    cols = ["task", "draw", "rep", "unit"] + [
        p + "_" + f for p in NAMES for f in ("tn", "fp", "fn", "tp", "loss")
    ]
    c = pd.DataFrame(ss, columns=cols)
    for k in cols[4:]:
        if not k.endswith("loss"):
            c[k] = c[k].astype(int)
    write(c, "31_held.csv.gz")
    print(r.groupby(["task", "status"]).size(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--reference",
        action="store_true",
        help="Use the slower public sklearn estimator wrappers throughout.",
    )
    args = parser.parse_args()
    run(args.workers, args.reference)
