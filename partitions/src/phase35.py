"""Score whole-animal validation rules in the same held-out panels."""

import os

for key in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "audit/src"), str(ROOT / "refits/src")]
import assignment as a
import engines
import selection as s
import support

T = Path("partitions/tables")
NINE = "UK nine"
TASKS = s.SPECIES + [s.UK, NINE]
RULES = [
    "GroupKFold",
    "StratifiedGroupKFold",
    "Shuffled",
    "Repeated",
    "LeaveOneOut",
    "Balance",
    "Types",
    "Optimized",
]
FIXED = "Fixed logistic"
R = 5
W = 8
REPS = 3
CUTS = [0.5, 0.35, 0.65]


def csv(name, d):
    z = pd.DataFrame(d)
    z.to_csv(
        T / ("35_" + name),
        index=False,
        float_format="%.16g",
        compression=dict(method="gzip", mtime=0) if name.endswith(".gz") else None,
    )


@lru_cache(maxsize=12)
def sample(task):
    x, y, g, _, classes, ids, files = s.data(s.UK if task == NINE else task)
    if task == NINE:
        keep = ids[g] != 99030
        ids, g = np.unique(ids[g[keep]], return_inverse=True)
        x, y, files = x[keep], y[keep], files[keep]
    assert len(classes) == 2 and np.isfinite(x).all()
    return x, y, g, ids, files


def outer_design(task, rep):
    x, y, g, ids, files = sample(task)
    o = s.split_groups(g, y, 4, np.random.default_rng(s.SPLIT + rep))
    if task != NINE:
        assert np.array_equal(o, s.partition(task, s.SPLIT + rep)[0])
    return o


def group_ids(z, g):
    f = np.full(int(max(g)) + 1, -1, int)
    f[g] = z
    assert (f >= 0).all() and (f[g] == z).all()
    return f


def generate(cnt, y, g, seed):
    methods = {}
    for name, cv in zip(
        RULES[:2] + [RULES[4]],
        [GroupKFold(3), StratifiedGroupKFold(3), LeaveOneGroupOut()],
    ):
        z = np.full(len(y), -1, int)
        for k, (tr, te) in enumerate(cv.split(np.zeros(len(y)), y, groups=g)):
            assert not set(g[tr]) & set(g[te])
            z[te] = k
        methods[name] = [group_ids(z, g)]
    rng = np.random.default_rng(seed)
    shuffled = [group_ids(s.split_groups(g, y, 3, rng), g) for i in range(W)]
    methods["Shuffled"] = shuffled[:1]
    methods["Repeated"] = shuffled[:R]
    methods["Balance"] = [
        min(
            [a.improve(cnt, f, False)[0] for f in shuffled],
            key=lambda z: a.imbalance(cnt, z),
        )
    ]
    opt, unbal, record = a.design(cnt, seed + 200000, W)
    methods["Types"] = [unbal]
    methods["Optimized"] = [opt]
    return methods, record


def structure(cnt, folds):
    n = len(cnt)
    u = (1 << n) - 1
    out = set()
    low = n
    for f in folds:
        for label in range(2):
            for k in np.unique(f):
                carrier = (f != k) & (cnt[:, label] > 0)
                low = min(low, int(carrier.sum()))
                out.add(u ^ support.mask(np.flatnonzero(carrier)))
    return sorted(out), low


def signed(n, rules):
    """Count valid tuples with an optional forbidden ID using signed intersections."""
    terms = {(1 << n) - 1: 1}
    for A in rules:
        add = {}
        for z, c in terms.items():
            q = z & A
            if q:
                add[q] = add.get(q, 0) - c
        for z, c in add.items():
            terms[z] = terms.get(z, 0) + c
            if terms[z] == 0:
                del terms[z]
    return terms


def diagnostics(cnt, folds):
    n = len(cnt)
    carrier, low = structure(cnt, folds)
    terms = signed(n, carrier)
    exact = sum(z.bit_count() ** n * w for z, w in terms.items())
    conditional = [
        sum((z & ~(1 << i)).bit_count() ** n * w for z, w in terms.items())
        for i in range(n)
    ]
    single = [a.numerator(a.margins(cnt, f), n) for f in folds]
    if len(folds) == 1:
        assert single[0] == exact
        check = dict(a.absent(a.margins(cnt, folds[0]), n))
        assert [check[(k, t)] for k, t in zip(folds[0], a.types(cnt))] == conditional
    assert 0 <= exact <= min(single) <= n**n
    assert all(0 <= v <= (n - 1) ** n for v in conditional)
    d = dict(
        probability=exact / n**n,
        per_partition=sum(single) / (len(folds) * n**n),
        numerator=exact,
        denominator=n**n,
        worst_absent=min(conditional) / (n - 1) ** n,
        worst_count=min(conditional),
        absent_total=(n - 1) ** n,
        minimum_carriers=low,
        critical_ids=sum(x == 0 for x in conditional),
        imbalance=np.mean([a.imbalance(cnt, f) for f in folds]),
        required_fits=sum(1 + max(f) for f in folds),
        supported=low > 0,
        mixed_validation=int(
            all(all(np.min(cnt[f == k].sum(0)) > 0 for k in set(f)) for f in folds)
        ),
    )
    return d, carrier


def tuning(pred, y, g):
    """Every repeat predicts every training row once. Score by repeat, then average."""
    results = []
    for j in range(4):
        options = []
        for cut in CUTS:
            scores = np.array(
                [s.scores(y, p[j], 1 / np.bincount(g)[g], cut) for p in pred]
            )
            options.append((*scores.mean(0), cut))
        results.append(options[s.best(options)])
    return results, s.best(results)


def trial(arg):
    task, rep, fast = arg
    start = time.monotonic()
    x, y, g, ids, files = sample(task)
    n = len(ids)
    outer = outer_design(task, rep)
    pred = {k: np.full((len(y), 2), np.nan) for k in RULES + [FIXED]}
    cuts = {k: np.full(len(y), np.nan) for k in RULES + [FIXED]}
    masks = {k: set() for k in RULES}
    splits, panels, trial_rows, opts, scores, allpred, joint = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    fit = engines.fast if fast else engines.reference
    for h in range(4):
        tr = np.flatnonzero(outer != h)
        te = np.flatnonzero(outer == h)
        dev, gg = np.unique(g[tr], return_inverse=True)
        test = support.mask(g[te])
        assert not set(dev) & set(g[te])
        yy = y[tr]
        ndev = len(dev)
        cnt = np.bincount(2 * gg + yy, minlength=2 * ndev).reshape(-1, 2)
        seed = 350000 + 1000 * TASKS.index(task) + rep * 10 + h
        methods, certificate = generate(cnt, yy, gg, seed)
        meta = dict(
            task=task, rep=rep, outer=h, seed=seed, n_train=ndev, n_test=n - ndev
        )
        opts.append(dict(**meta, **certificate))
        final, top = fit(
            x[tr], yy, np.ones(len(tr), int), x[te], 2, s.SEED + 10 * h + 3
        )
        pred[FIXED][te] = final[0]
        cuts[FIXED][te] = 0.5
        cache = {}
        for rule in RULES:
            folds = methods[rule]
            diag, avoid = diagnostics(cnt, folds)
            for mask in avoid:
                aa = test | support.mask(
                    dev[[bool(mask & (1 << j)) for j in range(ndev)]]
                )
                masks[rule].add((aa, aa & ~test))
            if rule in ("Types", "Optimized"):
                assert diag["numerator"] == certificate["best_count"]
                assert diag["worst_count"] == certificate["worst_absent_count"]
            for k, f in enumerate(folds):
                for i, v in enumerate(dev):
                    splits.append((task, rep, h, rule, k, v, ids[v], f[i], *cnt[i]))
            record = dict(**meta, rule=rule, **diag)
            if not diag["supported"]:
                panels.append(dict(**record, status="class_missing"))
                continue
            pooled = []
            for fold in folds:
                pr = np.full((4, len(tr), 2), np.nan)
                for k in np.unique(fold):
                    hold = fold[gg] == k
                    ix = tr[~hold]
                    val = tr[hold]
                    assert not set(g[ix]) & set(g[val]) and not set(g[ix]) & set(g[te])
                    key = tuple(np.flatnonzero(fold == k))
                    # Use identical tree seeds for all inner fits of this outer task
                    # so arbitrary fold numbering cannot affect comparisons.
                    if key not in cache:
                        cache[key] = fit(
                            x[ix],
                            y[ix],
                            np.ones(len(ix), int),
                            x[val],
                            2,
                            s.SEED + 10 * h,
                        )[0]
                    pr[:, hold] = cache[key]
                assert np.isfinite(pr).all()
                pooled.append(pr)
            res, pick = tuning(pooled, yy, gg)
            for j, (f1, bl, cut) in enumerate(res):
                trial_rows.append(
                    dict(
                        task=task,
                        rep=rep,
                        outer=h,
                        rule=rule,
                        model=s.MODELS[j],
                        f1=f1,
                        brier=bl,
                        cut=cut,
                        selected=int(j == pick),
                    )
                )
            pred[rule][te] = final[pick]
            cuts[rule][te] = res[pick][2]
            panels.append(
                dict(**record, status="ok", model=s.MODELS[pick], cutoff=res[pick][2])
            )
    for rule in RULES + [FIXED]:
        if rule != FIXED:
            ci = support.exact(n, masks[rule])
            joint.append(
                dict(
                    task=task,
                    rep=rep,
                    rule=rule,
                    numerator=ci,
                    denominator=n**n,
                    probability=ci / n**n,
                )
            )
        pr = pred[rule]
        t = cuts[rule]
        if np.isnan(pr).any():
            continue
        assert np.allclose(pr.sum(axis=1), 1.0)
        for how, w in [("unit", 1 / np.bincount(g)[g]), ("call", np.ones(len(y)))]:
            f1, bl = s.scores(y, pr, w, t)
            scores.append(
                dict(task=task, rep=rep, rule=rule, weight=how, f1=f1, brier=bl)
            )
        allpred.extend(
            zip(
                [task] * len(g),
                [rep] * len(g),
                [rule] * len(g),
                np.arange(len(g)),
                g,
                outer,
                y,
                pr[:, 1],
                t,
                (pr[:, 1] > t).astype(int),
            )
        )
    return (
        splits,
        panels,
        trial_rows,
        opts,
        scores,
        allpred,
        joint,
        time.monotonic() - start,
    )


def main(workers, reference):
    data = [[] for _ in range(7)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for record in pool.map(
            trial, [(t, r, not reference) for t in TASKS for r in range(REPS)]
        ):
            for k, rows in enumerate(record[:-1]):
                data[k].extend(rows)
            print(
                record[1][0]["task"],
                record[1][0]["rep"],
                round(record[-1], 2),
                "s",
                flush=True,
            )
    data[0] = pd.DataFrame(
        data[0],
        columns=[
            "task",
            "rep",
            "outer",
            "rule",
            "repeat",
            "unit",
            "animal_id",
            "fold",
            "class0",
            "class1",
        ],
    )
    data[5] = pd.DataFrame(
        data[5],
        columns=[
            "task",
            "rep",
            "rule",
            "row",
            "unit",
            "outer",
            "label",
            "prob",
            "cutoff",
            "hard",
        ],
    )
    for name, d in zip(
        [
            "assignments.csv.gz",
            "panels.csv",
            "candidates.csv.gz",
            "optima.csv",
            "scores.csv",
            "predictions.csv.gz",
            "nested.csv",
        ],
        data,
    ):
        csv(name, d)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--reference", action="store_true")
    a0 = ap.parse_args()
    main(a0.jobs, a0.reference)
