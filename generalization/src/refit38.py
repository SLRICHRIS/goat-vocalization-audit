"""Full-pipeline refits for the two Phase 38 deployment designs. Run from repo root."""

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
import sklearn
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "partitions/src"))
import assignment as a
import phase35 as p

s = p.s
T = ROOT / "generalization/tables"
TASKS = p.TASKS
METHODS = p.RULES + [p.FIXED]
MODES = ["rebuild", "preserve"]
B = 256
FITS = [
    "task",
    "draw",
    "rep",
    "mode",
    "rule",
    "status",
    "failure_outer",
    "active",
    "has99030",
    "choices",
    "unit_f1",
    "unit_brier",
    "call_f1",
    "call_brier",
]
HELD = [
    "task",
    "draw",
    "rep",
    "mode",
    "rule",
    "unit",
    "tn",
    "fp",
    "fn",
    "tp",
    "sum_loss",
]
WEIGHT = ["task", "draw", "rep", "unit", "animal_id", "multiplicity"]
WORK = ["task", "draw", "rep", "panels", "unique_fits"]
TABLES = {"fits": FITS, "held": HELD, "weights": WEIGHT, "work": WORK}


def freq(t, j):
    n = len(p.sample(t)[3])
    if j < 0:
        return np.ones(n, int)
    seed = (
        270001 + j
        if t in ("Goat", s.UK)
        else [380031 if t == p.NINE else 310031, TASKS.index(t), j]
    )
    return np.bincount(np.random.default_rng(seed).integers(n, size=n), minlength=n)


@lru_cache(maxsize=27)
def data(t, r):
    x, y, g, ids, _ = p.sample(t)
    outer = p.outer_design(t, r)
    old = []
    for h in range(4):
        tr = outer != h
        dev, gg = np.unique(g[tr], return_inverse=True)
        yy = y[tr]
        counts = np.bincount(gg * 2 + yy, minlength=2 * len(dev)).reshape(-1, 2)
        seed = 350000 + 1000 * TASKS.index(t) + 10 * r + h
        methods, _ = p.generate(counts, yy, gg, seed)
        old.append((dev, methods, seed))
    return x, y, g, ids, outer, old


def design(c, y, gg, m, seed):
    """Fresh assignment. Multiplicity changes class load, never fold identity."""
    n = len(c)
    tab = c * m[:, None]
    expanded = np.repeat(np.arange(len(y)), m[gg])
    gy = np.bincount(2 * gg[expanded] + y[expanded], minlength=n * 2).reshape(-1, 2)
    assert np.array_equal(gy, tab)
    if (c > 0).sum(0).min() >= 3:
        try:
            return p.generate(tab, y[expanded], gg[expanded], seed)[0], None
        except s.Unsupported:
            reason = "shuffle_limit"
    else:
        reason = "insufficient_carriers"
    out = {"LeaveOneOut": [np.arange(n)]}
    if n >= 3:
        for k, cv in zip(p.RULES[:2], [GroupKFold(3), StratifiedGroupKFold(3)]):
            f = np.full(len(expanded), -1, int)
            try:
                for j, (_, test) in enumerate(
                    cv.split(np.zeros(len(expanded)), y[expanded], groups=gg[expanded])
                ):
                    f[test] = j
            except ValueError as exc:
                if "number of members" not in str(exc):
                    raise
                continue
            out[k] = [p.group_ids(f, gg[expanded])]
    if reason == "shuffle_limit":
        opt, typ, _ = a.design(tab, seed + 200000, p.W)
        out.update(Optimized=[opt], Types=[typ])
    return out, reason


def tune(prs, y, w):
    scores = []
    for j in range(4):
        opts = []
        for cut in p.CUTS:
            q = [s.scores(y, pr[j], w, cut) for pr in prs]
            opts.append((*np.mean(q, axis=0), cut))
        scores.append(opts[s.best(opts)])
    pick = s.best(scores)
    return pick, scores[pick][2]


def run(job, reference=False):
    t, j, r = job
    x, y, g, ids, outer, old = data(t, r)
    b = freq(t, j)
    active = b[g] > 0
    profile = [t, j, r]
    kk = [(key, z) for key in MODES for z in METHODS]
    pred = {q: np.full((len(y), 2), np.nan) for q in kk}
    cuts = {q: np.full(len(y), np.nan) for q in kk}
    fail = {}
    choices = {q: [] for q in kk}
    fit = p.engines.reference if reference else p.engines.fast
    calls = 0
    panels = 0
    if len(np.unique(y[active])) < 2:
        fail = {q: ("scoring_class", -1) for q in kk}
    for h in range(4):
        tr = np.flatnonzero(active & (outer != h))
        te = np.flatnonzero(active & (outer == h))
        if not len(te) or len(fail) == len(kk):
            continue
        yy = y[tr]
        dev, gg = np.unique(g[tr], return_inverse=True)
        assert not set(dev) & set(g[te])
        c = np.bincount(gg * 2 + yy, minlength=2 * len(dev)).reshape(-1, 2)
        carriers = (c > 0).sum(0).min() if len(dev) else 0
        if carriers < 1:
            for q in kk:
                fail.setdefault(q, ("outer_class", h))
            continue
        d0, fb, seed = old[h]
        take = np.flatnonzero(b[d0])
        assert np.array_equal(dev, d0[take])
        preserve = {k: [f[take] for f in folds] for k, folds in fb.items()}
        if carriers >= 2:
            renewed, issue = design(c, yy, gg, b[dev], seed)
        else:
            renewed, issue = {}, "inner_class"
        if j < 0:
            assert set(renewed) == set(preserve)
            for k in renewed:
                np.testing.assert_array_equal(renewed[k], preserve[k])
        panels += 1
        final, _ = fit(x[tr], yy, b[g[tr]], x[te], 2, s.SEED + 10 * h + 3)
        calls += 1
        cache = {}
        winners = {}
        weights = s.weights(g[tr], b)
        for q in kk:
            if q in fail:
                continue
            mode, k = q
            if k == p.FIXED:
                pick, cut = 0, 0.5
            else:
                layout = renewed if mode == "rebuild" else preserve
                if k not in layout:
                    reason = (
                        "insufficient_groups"
                        if k in p.RULES[:2] and len(dev) < 3
                        else issue
                    )
                    if k in p.RULES[:2] and carriers >= 2 and len(dev) >= 3:
                        reason = "stratification_unavailable"
                    fail[q] = (reason, h)
                    continue
                folds = layout[k]
                key = tuple(tuple(f) for f in folds)
                if key not in winners:
                    split = [
                        [np.flatnonzero(f == v) for v in np.unique(f)] for f in folds
                    ]
                    if min(map(len, split)) < 2:
                        fail[q] = ("inner_folds", h)
                        continue
                    if any(
                        np.any(c[idx].sum(0) == c.sum(0)) for f in split for idx in f
                    ):
                        fail[q] = ("inner_class", h)
                        continue
                    prs = []
                    for block in split:
                        z = np.empty((4, len(tr), 2))
                        for idx in block:
                            hold = np.isin(gg, idx)
                            ki = tuple(idx)
                            if ki not in cache:
                                row = tr[~hold]
                                assert not set(g[row]) & set(g[tr[hold]])
                                cache[ki] = fit(
                                    x[row],
                                    y[row],
                                    b[g[row]],
                                    x[tr[hold]],
                                    2,
                                    s.SEED + 10 * h,
                                )[0]
                                calls += 1
                            z[:, hold] = cache[ki]
                        prs.append(z)
                    winners[key] = tune(prs, yy, weights)
                pick, cut = winners[key]
            pred[q][te] = final[pick]
            cuts[q][te] = cut
            choices[q].append(f"{h}:{pick}@{cut}")
    out = []
    held = []
    has = int(99030 in ids[b > 0]) if t in (s.UK, p.NINE, "Goat") else -1
    for q in kk:
        status, where = fail.get(q, ("ok", -1))
        row = (
            profile
            + list(q)
            + [status, where, np.count_nonzero(b), has, " ".join(choices[q])]
        )
        if status != "ok":
            out.append(row + [np.nan] * 4)
            continue
        prob = pred[q][active]
        threshold = cuts[q][active]
        assert np.isfinite(threshold).all() and np.allclose(prob.sum(1), 1.0)
        for w in (s.weights(g, b)[active], b[g[active]]):
            row.extend(s.scores(y[active], prob, w, threshold))
        out.append(row)
        code = 2 * y[active] + (prob[:, 1] > threshold).astype(int)
        cm = np.bincount(g[active] * 4 + code, minlength=4 * len(b)).reshape(-1, 4)
        loss = np.bincount(
            g[active],
            weights=((prob - np.eye(2)[y[active]]) ** 2).sum(1),
            minlength=len(b),
        )
        for i in np.flatnonzero(b):
            held.append(profile + list(q) + [i, *cm[i], loss[i]])
    return (
        out,
        held,
        [profile + [i, ids[i], v] for i, v in enumerate(b)],
        [profile + [panels, calls]],
    )


def worker(job):
    with sklearn.config_context(assume_finite=True, skip_parameter_validation=True):
        return run(job)


def write(d, path):
    pd.DataFrame(d).to_csv(
        path,
        index=False,
        float_format="%.16g",
        compression={"method": "gzip", "mtime": 0}
        if str(path).endswith(".gz")
        else None,
    )


def jobs():
    return [(t, -1, k) for k in range(3) for t in TASKS] + [
        (t, j, j % 3) for j in range(B) for t in TASKS
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--work", type=Path)
    args = ap.parse_args()
    import tempfile

    tmp = tempfile.TemporaryDirectory()
    folder = args.work or Path(tmp.name)
    folder.mkdir(exist_ok=True, parents=True)
    todo = jobs()
    started = time.monotonic()

    # Deterministic 9-task checkpoints. Use a new work directory when a source changes.
    def path(k, name):
        return folder / f"{k:03d}_{name}.csv.gz"

    missing = [k for k in range(B + 3) if not (folder / f"{k:03d}.done").exists()]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        result = pool.map(
            worker, [job for k in missing for job in todo[k * 9 : k * 9 + 9]]
        )
        for i, k in enumerate(missing):
            rows = [next(result) for t in TASKS]
            for (name, cols), v in zip(TABLES.items(), zip(*rows)):
                write(
                    pd.DataFrame([r for w in v for r in w], columns=cols), path(k, name)
                )
            (folder / f"{k:03d}.done").touch()
            if i % 4 == 0 or i < 5:
                print(
                    f"{i + 1}/{len(missing)} blocks, {time.monotonic() - started:.1f}s",
                    flush=True,
                )
    for k, name in enumerate(TABLES):
        import gzip

        # Merge exactly as serialized, without rounding intermediate floating-point scores.
        with (T / f"38_{name}.csv.gz").open("wb") as out:
            with gzip.GzipFile(
                filename="", mode="wb", fileobj=out, mtime=0, compresslevel=6
            ) as z:
                for j in range(B + 3):
                    with gzip.open(path(j, name), "rb") as inp:
                        if j:
                            next(inp)
                        z.write(inp.read())
    print("Completed", len(todo), "task designs")


if __name__ == "__main__":
    main()
