"""Phase 39b, exhaustive observed-animal deletions with complete training runs.

Run from repository root. This module leaves the Phase 38 code unchanged.
"""

from __future__ import annotations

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
from functools import lru_cache
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from scipy.stats import t as student

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "generalization/src"))
import refit38 as R

T = ROOT / "validation/tables"
S = ROOT / "partitions/tables"
TASKS = ("UK paired", "Przewalski's horse")
SIZES = {TASKS[0]: 10, TASKS[1]: 15}
RULES = R.METHODS
MODES = R.MODES
PAIR = "Optimized minus GroupKFold"
METRICS = ("brier", "f1")
CUT = 1e-12


@lru_cache(None)
def omissions(task):
    n = SIZES[task]
    return [z for d in range(3) for z in combinations(range(n), d)]


def sample_counts(task, draw):
    """Phase 38 expects an integer vector of multiplicities in local ID order."""
    b = np.ones(SIZES[task], int)
    b[list(omissions(task)[draw + 1])] = 0
    return b


def mask_for(task, j):
    return sum(1 << i for i in omissions(task)[j + 1])


def fit_once(job, reference=False):
    """Use the unchanged Phase 38 estimator. Only the sampling function differs."""
    task, j = job
    previous = R.freq
    try:
        R.freq = sample_counts
        with sklearn.config_context(
            assume_finite=not reference, skip_parameter_validation=not reference
        ):
            fits, held, weights, work = R.run((task, j, 0), reference=reference)
    finally:
        R.freq = previous
    n = SIZES[task]
    assert all(
        w[3] == i and w[5] == int(i not in omissions(task)[j + 1])
        for i, w in enumerate(weights)
    )
    assert len(weights) == n and len(fits) == 18 and len(work) == 1
    return fits, held, work


def jobs():
    return [(task, i-1) for task in TASKS for i in range(len(omissions(task)))]


def path(name):
    ext = '.csv.gz' if name in ('fits', 'held', 'estimates') else '.csv'
    return T / f'39b_{name}{ext}'


def store(name, df):
    out = path(name)
    df.to_csv(
        out, index=False, float_format='%.17g',
        compression={'method':'gzip', 'mtime':0, 'compresslevel':6}
        if out.suffix=='.gz' else None,
    )


def read(name):
    return pd.read_csv(
        path(name), float_precision='round_trip', keep_default_na=False, na_values=['']
    )


def full_run(workers):
    start = time.monotonic()
    schedule = jobs()
    assert len(schedule) == 177
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,res in enumerate(pool.map(fit_once, schedule)):
            rows.append(res)
            if (i+1)%20==0 or i+1==len(schedule):
                print(f'{i+1}/{len(schedule)} panels in {time.monotonic()-start:.1f}s',flush=True)
    for name,cols,payload in zip(['fits','held','work'],[R.FITS,R.HELD,R.WORK],zip(*rows)):
        d = pd.DataFrame([row for v in payload for row in v],columns=cols)
        if name=='work':
            ids = {task:R.p.sample(task)[3] for task in TASKS}
            d['deleted'] = [len(omissions(t)[j+1]) for t,j in zip(d.task,d.draw)]
            d['mask'] = [mask_for(t,j) for t,j in zip(d.task,d.draw)]
            d['omitted_ids'] = [
                ' '.join(str(ids[t][i]) for i in omissions(t)[j+1]) or 'none'
                for t,j in zip(d.task,d.draw)
            ]
        store(name,d)


def score(cm, loss, w):
    tn, fp, fn, tp = w @ cm
    assert tn + fp > 0 and fn + tp > 0
    return np.array(
        [
            w @ loss / (w @ cm.sum(axis=1)),
            tn / (2 * tn + fp + fn) + tp / (2 * tp + fp + fn),
        ]
    )


def verify_inputs(fits, held, work):
    """Rebuild frozen scores and verify each complete task from held-out counts."""
    assert list(zip(work.task, work.draw)) == jobs()
    assert (work.rep == 0).all() and work.unique_fits.gt(0).all()
    expected = [(t, j, md, rule) for t, j in jobs() for md in MODES for rule in RULES]
    key = ["task", "draw", "mode", "rule"]
    assert list(fits[key].itertuples(index=False, name=None)) == expected
    assert set(fits.rep) == set(held.rep) == {0}
    ph35 = pd.read_csv(S / "35_predictions.csv.gz", float_precision="round_trip").query(
        "rep==0"
    )
    archive = pd.read_csv(S / "35_scores.csv", float_precision="round_trip").query(
        "rep==0"
    )
    original = archive.set_index(["task", "rule", "weight"])[["brier", "f1"]]
    cmcols = ["tn", "fp", "fn", "tp"]
    interim = {}
    totals = {}
    for task, n in SIZES.items():
        x, y, g, ids, _ = R.p.sample(task)
        outer = R.p.outer_design(task, 0)
        assert len(ids) == n
        counts = np.bincount(g * 2 + y, minlength=n * 2).reshape(n, 2)
        totals[task] = counts
        for z in work[work.task == task].itertuples():
            assert z.mask == mask_for(task, z.draw)
            assert z.deleted == z.mask.bit_count()
            assert z.omitted_ids == (
                " ".join(str(ids[i]) for i in range(n) if z.mask >> i & 1) or "none"
            )
        for rule in RULES:
            q = ph35[(ph35.task == task) & (ph35.rule == rule)].sort_values("row")
            assert np.array_equal(q.row, np.arange(len(y))) and np.array_equal(
                q.unit, g
            )
            assert np.array_equal(q.outer, outer) and np.array_equal(q.label, y)
            cm = np.bincount(
                4 * g + 2 * y + q.hard.to_numpy(), minlength=n * 4
            ).reshape(n, 4)
            loss = np.bincount(g, weights=2 * (q.prob - y) ** 2, minlength=n)
            assert (cm.sum(axis=1) == counts.sum(axis=1)).all()
            for j, omit in enumerate(omissions(task), -1):
                active = sample_counts(task, j)
                q0 = score(cm, loss, active / counts.sum(axis=1))
                if j == -1:
                    np.testing.assert_allclose(
                        q0, original.loc[task, rule, "unit"].values, atol=CUT, rtol=0
                    )
                interim[task, j, rule] = q0
    assert not held.duplicated(key + ["unit"]).any()
    assert (held[cmcols] >= 0).all().all() and (held.sum_loss >= 0).all()
    results = fits.set_index(key)
    seen = set()
    for signature, v in held.groupby(key, sort=False):
        task, j, md, rule = signature
        seen.add(signature)
        counts = totals[task]
        keep = np.flatnonzero(sample_counts(task, j))
        assert np.array_equal(v.unit, keep)
        cm = v[cmcols].to_numpy()
        assert np.array_equal(cm[:, :2].sum(axis=1), counts[keep, 0])
        assert np.array_equal(cm[:, 2:].sum(axis=1), counts[keep, 1])
        loss = v.sum_loss.to_numpy()
        s = results.loc[signature]
        assert s.active == len(keep) and s.status == "ok"
        assert (loss <= cm.sum(axis=1) * 2 + CUT).all()
        for w, how in ((1 / cm.sum(axis=1), "unit"), (np.ones(len(keep)), "call")):
            pair = score(cm, loss, w)
            saved = np.array([s[how + "_brier"], s[how + "_f1"]])
            np.testing.assert_allclose(pair, saved, atol=CUT, rtol=0)
            if j == -1:
                np.testing.assert_allclose(
                    pair, original.loc[task, rule, how].values, atol=CUT, rtol=0
                )
    assert seen == set(results[results.status == "ok"].index)
    assert (
        results[results.status != "ok"][
            ["unit_f1", "unit_brier", "call_f1", "call_brier"]
        ]
        .isna()
        .all()
        .all()
    )
    # Recheck eligibility of the three distinct carrier constraints on all panels.
    for t, j in jobs():
        counts = totals[t]
        _, y, g, _, outer, old = R.data(t, 0)
        n = len(counts)
        cells = R.p.group_ids(outer, g)
        b = sample_counts(t, j).astype(bool)
        lows = []
        viable = {rule: True for rule in RULES[:-1]}
        for h in np.unique(cells[b]):
            dev = b & (cells != h)
            lows.append((counts[dev] > 0).sum(axis=0).min())
            full = old[h][0]
            assert np.array_equal(full, np.flatnonzero(cells != h))
            for rule, folds in old[h][1].items():
                for f in folds:
                    for sub in np.unique(f[b[full]]):
                        train = full[b[full] & (f != sub)]
                        viable[rule] &= bool(counts[train].sum(0).min() > 0)
        for md in MODES:
            for rule in RULES:
                ok = results.loc[t, j, md, rule].status == "ok"
                if rule == "Fixed logistic":
                    assert ok == (min(lows) >= 1)
                elif md == "preserve":
                    assert ok == viable[rule]
                elif rule == "LeaveOneOut":
                    assert ok == (min(lows) >= 2)
                elif rule not in RULES[:2]:
                    assert ok == (min(lows) >= 3)
    return interim


def contrast(v, rule):
    return v["Optimized"] - v["GroupKFold"] if rule == PAIR else v[rule]


def summarize(fits, work, frozen):
    raw = fits.set_index(["task", "draw", "mode", "rule"])[["unit_brier", "unit_f1"]]
    ref = {k: (v.unit_brier, v.unit_f1) for k, v in raw.iterrows()}
    estimates = []
    bias = []
    intervals = []
    coverage = []
    for task, n in SIZES.items():
        sets = omissions(task)
        N = len(sets)
        identity = work[work.task == task].set_index("draw").omitted_ids
        M = {v: i for i, v in enumerate(sets)}
        fr = {
            rule: np.array([frozen[task, j, rule] for j in range(-1, N - 1)])
            for rule in RULES
        }
        for mode in MODES:
            fit = {
                rule: np.array([ref[task, j, mode, rule] for j in range(-1, N - 1)])
                for rule in RULES
            }
            for rule in RULES + [PAIR]:
                for idx, metric in enumerate(METRICS):
                    f = contrast(fr, rule)[:, idx]
                    r = contrast(fit, rule)[:, idx]
                    target = f[0]
                    assert abs(target - r[0]) <= CUT
                    info = dict(
                        task=task,
                        mode=mode,
                        rule=rule,
                        metric=metric,
                        N=n,
                        target=target,
                    )
                    for i, z in enumerate(sets):
                        estimates.append(
                            dict(
                                **info,
                                draw=i - 1,
                                deleted=len(z),
                                omitted_ids=identity[i - 1],
                                ok=int(np.isfinite(r[i])),
                                frozen=f[i],
                                refit=r[i],
                                error=r[i] - target,
                                frozen_error=f[i] - target,
                                training_change=r[i] - f[i],
                            )
                        )
                    for d in (1, 2):
                        take = np.array([len(z) == d for z in sets])
                        ok = take & np.isfinite(r)
                        assert take.sum() == comb(n, d)
                        allshift = np.mean(f[take]) - target
                        if metric == "brier":
                            assert abs(allshift) < CUT

                        def avg(x):
                            return np.mean(x[ok]) if ok.any() else np.nan

                        frozen_shift = avg(f - target)
                        training_shift = avg(r - f)
                        refit_shift = avg(r - target)
                        if ok.any():
                            assert (
                                abs(refit_shift - frozen_shift - training_shift) < CUT
                            )
                        bias.append(
                            dict(
                                **info,
                                deleted=d,
                                attempts=int(take.sum()),
                                feasible=int(ok.sum()),
                                frozen_all_error=allshift,
                                frozen_feasible_error=frozen_shift,
                                selection_change=frozen_shift - allshift,
                                training_change=training_shift,
                                mean_error=refit_shift,
                                rmse=np.sqrt(avg((r - target) ** 2)),
                                max_abs_error=np.max(np.abs(r[ok] - target))
                                if ok.any()
                                else np.nan,
                            )
                        )
                    m = n - 1
                    q = float(student.ppf(0.975, m - 1))
                    table = []
                    for unit in range(n):
                        i = M[(unit,)]
                        child = [
                            M[tuple(sorted((unit, h)))] for h in range(n) if h != unit
                        ]
                        assert len(set(child)) == m
                        sub = r[child]
                        good = int(np.isfinite(sub).sum())
                        eligible = np.isfinite(r[i]) and good == m
                        for method, values, issue in [
                            ("refit", r, eligible),
                            ("matched_frozen", f, eligible),
                            ("all_frozen", f, True),
                        ]:
                            for variant, fpc in [
                                ("finite", 1 - m / n),
                                ("ordinary", 1.0),
                            ]:
                                center = values[i]
                                se = lower = upper = width = hit = np.nan
                                if issue:
                                    selected = values[child]
                                    var = (
                                        (m - 1)
                                        / m
                                        * np.sum((selected - np.mean(selected)) ** 2)
                                    )
                                    if method != "refit" and metric == "brier":
                                        origin = n * f[0] - m * f[1 : n + 1]
                                        check = (
                                            np.var(np.delete(origin, unit), ddof=1) / m
                                        )
                                        assert abs(var - check) < CUT
                                    se = np.sqrt(var * fpc)
                                    lower = center - se * q
                                    upper = center + se * q
                                    width = 2 * q * se
                                    hit = int(lower - CUT <= target <= upper + CUT)
                                table.append(
                                    dict(
                                        **info,
                                        draw=i - 1,
                                        omitted_id=int(identity[i - 1]),
                                        procedure=method,
                                        variance=variant,
                                        refit_parent_ok=int(np.isfinite(r[i])),
                                        refit_children_ok=good,
                                        children_required=m,
                                        issued=int(issue),
                                        estimate=center,
                                        se=se,
                                        lower=lower,
                                        upper=upper,
                                        width=width,
                                        hit=hit,
                                    )
                                )
                    intervals.extend(table)
                    for method in ["refit", "matched_frozen", "all_frozen"]:
                        for variant in ["finite", "ordinary"]:
                            z = [
                                v
                                for v in table
                                if v["procedure"] == method and v["variance"] == variant
                            ]
                            assert len(z) == n
                            y = [v for v in z if v["issued"]]
                            k = len(y)
                            h = sum(v["hit"] for v in y)
                            coverage.append(
                                dict(
                                    **info,
                                    procedure=method,
                                    variance=variant,
                                    parents=n,
                                    refit_parents_ok=sum(
                                        v["refit_parent_ok"] for v in z
                                    ),
                                    issued=k,
                                    covered=h,
                                    issue_rate=k / n,
                                    conditional_coverage=h / k if k else np.nan,
                                    issue_and_cover=h / n,
                                    mean_width=np.mean([v["width"] for v in y])
                                    if k
                                    else np.nan,
                                    zero_width=sum(v["width"] <= CUT for v in y),
                                )
                            )
    return {
        k: pd.DataFrame(v)
        for k, v in [
            ("estimates", estimates),
            ("bias", bias),
            ("intervals", intervals),
            ("coverage", coverage),
        ]
    }


def compare_public(fits, held):
    """Cross-check two prespecified sizes in both tasks through public estimators."""
    for t in TASKS:
        ids = R.p.sample(t)[3]
        unit = int(np.flatnonzero(ids == 99030)[0]) if t == TASKS[0] else 0
        for removed in ((unit,), (unit, unit + 1)):
            j = omissions(t).index(removed) - 1
            x, y, _ = fit_once((t, j), reference=True)
            for v, cols, rows in [(fits, R.FITS, x), (held, R.HELD, y)]:
                a = v[(v.task == t) & (v.draw == j)].reset_index(drop=True)
                b = pd.DataFrame(rows, columns=cols)
                if "choices" in a:
                    a["choices"] = a.choices.fillna("")
                pd.testing.assert_frame_equal(a, b, check_dtype=False, atol=CUT, rtol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--jobs", type=int, default=4, help="Parallel workers for a full rerun"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify exports and repeat four panels without writing",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Numerical checks require assertions. Run Python without -O.")
    if not args.check:
        T.mkdir(exist_ok=True, parents=True)
        full_run(args.jobs)
    fits, held, work = [read(k) for k in ("fits", "held", "work")]
    frozen = verify_inputs(fits, held, work)
    compare_public(fits, held)
    for name, d in summarize(fits, work, frozen).items():
        if not args.check:
            store(name, d)
        pd.testing.assert_frame_equal(
            read(name), d, check_dtype=False, atol=CUT, rtol=0
        )
    print(
        f"Phase 39b passed. {len(work)} panels, {len(fits)} rule attempts, {len(held)} animal rows, four public-estimator replays."
    )


if __name__ == "__main__":
    main()
