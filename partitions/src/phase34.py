"""Phase 34. Per-animal dependence of matched A19 partitions.

Run from the repository root. All calculations refer to existing animal IDs,
their recorded labels, and actual fold assignments. No model fitting.
"""

import argparse
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "audit/src"), str(ROOT / "refits/src")]
import selection as s
import support as previous

T = ROOT / "partitions/tables"
REPS = 512
ARMS = ["both", "strict", "file"]
EXACT = "refits/tables/support_exact.csv"


@lru_cache(None)
def frame(task):
    _, y, g, _, labels, names, _ = s.data(task)
    assert list(labels) == ["Negative", "Positive"]
    counts = np.bincount(2 * g + y, minlength=2 * len(names)).reshape(-1, 2)
    assert counts.sum(1).min() > 0
    return y, g, names, counts


def bounds(task):
    # The smallest possible strict training group count under the A19 sizes.
    _, _, ids, c = frame(task)
    n = len(ids)
    dev = n - (n + 3) // 4
    minimum = dev - (dev + 2) // 3
    records = []
    for label in (0, 1):
        a = c[:, label]
        k = max(2, minimum - int(np.sum(a == 0)))
        for i, name in enumerate(ids):
            values = np.sort(a[(a > 0) & (np.arange(n) != i)])
            low = int(values[:k].sum()) if k <= len(values) else None
            guaranteed = low is None or low > int(a[i])
            records.append(
                dict(
                    task=task,
                    animal_id=name,
                    label=label,
                    calls=int(a[i]),
                    min_train_ids=minimum,
                    min_providers=k,
                    min_other_calls=low,
                    protected=int(guaranteed),
                )
            )
    return records


def idmask(a):
    return sum(1 << int(i) for i in np.flatnonzero(a))


def rules_for(task, seed):
    y, g, ids, c = frame(task)
    n = len(ids)
    U = (1 << n) - 1
    outer, folds = s.partition(task, seed)
    rules = {"strict": set(), "file": set()}
    failure = {p: np.zeros(n, bool) for p in rules}
    any_risk = 0.0
    indiv_risk = np.zeros(n)
    min_providers = dict(strict=n, file=n)
    for f, pair in enumerate(folds):
        z = outer != f
        test = idmask(np.bincount(g[~z], minlength=n))
        assert test.bit_count() >= 2
        gy = 2 * g[z] + y[z]
        raw = np.bincount(gy, minlength=n * 2).reshape(n, 2)
        poss = raw.sum(axis=0)
        assert np.all(c[np.flatnonzero(raw.sum(1))] == raw[raw.sum(1) > 0])
        quotas = {}
        for p, v in pair.items():
            validation = np.bincount(gy + 2 * n * v, minlength=6 * n).reshape(3, n, 2)
            train = raw[None, :, :] - validation
            quotas[p] = train.sum(axis=1)
            assert (validation.sum(axis=1) > 0).all()
            if p == "strict":
                assert ((validation > 0).sum(axis=0) <= 1).all()
            # Holding out one inner fold still leaves >=2 strict IDs per label.
            # This need not be true in the file arm. If only one validation
            # fold remains occupied, the corresponding training set is empty.
            for counts in train:
                for by_id in counts.T:
                    D = idmask(by_id)
                    assert D and not D & test
                    A = U ^ D
                    rules[p].add((A, A & ~test))
                    k = D.bit_count()
                    min_providers[p] = min(k, min_providers[p])
                    if k == 1:
                        failure[p][D.bit_length() - 1] = True
        assert np.array_equal(quotas["file"], quotas["strict"])
        # In a fixed outer fold and label, each potential sole-provider event
        # requires two complete inner folds. Such events are disjoint.
        for label in [0, 1]:
            m = int(poss[label])
            risk = np.zeros(n)
            for size in quotas["strict"][:, label]:
                k = int(size)
                for i in np.flatnonzero(raw[:, label] >= k):
                    risk[i] += comb(int(raw[i, label]), k) / comb(m, k)
            assert risk.sum() <= 1.0 + 1e-14
            any_risk += (1.0 - any_risk) * risk.sum()
            indiv_risk += (1.0 - indiv_risk) * risk
    assert min_providers["strict"] >= 2 and not failure["strict"].any()
    assert np.all(indiv_risk[failure["file"]] > 0)
    return rules, failure["file"], indiv_risk, any_risk, min_providers


def coefficients(n, rules):
    # Signed expansion of the product of training-availability indicators.
    state = {(1 << n) - 1: 1}
    for a, b in sorted(set(rules)):
        change = Counter()
        for z, c in state.items():
            left, right = z & a, z & b
            if left != right:
                change[left] -= c
                if right:
                    change[right] += c
        for z, c in change.items():
            val = state.get(z, 0) + c
            if val:
                state[z] = val
            else:
                state.pop(z, None)
    return state


def tally(n, rules):
    P = [i**n for i in range(n + 1)]
    terms = coefficients(n, rules)
    total = 0
    inc = [0] * n
    for z, b in terms.items():
        k = z.bit_count()
        total += b * P[k]
        scale = b * (P[k] - P[k - 1])
        v = z
        while v:
            bit = v & -v
            inc[bit.bit_length() - 1] += scale
            v ^= bit
    den, absden = P[n], P[n - 1]
    m = [total - t for t in inc]
    assert 0 < total <= den
    assert min(m) >= 0 and max(m) <= absden
    assert min(inc) >= 0 and max(inc) <= den - absden
    # All folds retain test animals under any single deletion in these designs.
    # Check each full-panel deletion against the elementary rule indicators.
    U = (1 << n) - 1
    direct = np.array(
        [
            not all((x & a) != x or (x & b) == x for a, b in rules)
            for x in [U ^ (1 << i) for i in range(n)]
        ]
    )
    return total, m, direct


def confirm_exact(task, seed, record, rules):
    n = len(frame(task)[2])
    for p in ARMS:
        total, absent, _ = record[p]
        subset = rules[p] if p != "both" else rules["file"] | rules["strict"]
        assert previous.exact(n, subset) == total
        states = coefficients(n, subset)
        for i in range(n):
            mask = ~(1 << i)
            # Restrict each allowed set and the initial universe to IDs except i.
            assert absent[i] == sum(
                k * (z & mask).bit_count() ** n for z, k in states.items()
            )
    # Independent direct check of all nonempty subsets for the smallest task.
    if task == previous.RARE and seed in [
        s.SPLIT,
        3400000 + s.SPECIES.index(task) * 10000,
    ]:
        bits = np.arange(1, 1 << n)
        active = (bits[:, None] & (1 << np.arange(n))) != 0
        good = previous.direct(task, seed - s.SPLIT, active)
        choices = np.array(
            [previous.count_orderings(n, k) for k in range(n + 1)], dtype=np.int64
        )
        w = choices[active.sum(axis=1)] * good
        total, absent, _ = record["both"]
        assert int(w.sum()) == total
        assert list(w @ (~active).astype(np.int64)) == absent


def one_task(task, check=False):
    _, _, ids, c = frame(task)
    n = len(ids)
    den = n**n
    missing = (n - 1) ** n
    original = [s.SPLIT + i for i in range(3)]
    start = 3400000 + 10000 * s.SPECIES.index(task)
    seeds = original + [-1] + list(range(start, start + REPS))
    if check:
        seeds = original + [-1, start, start + 41, start + REPS - 1]
    audits = []
    originals = []
    selected = []
    metrics = []
    prevs = []
    protected = (
        pd.DataFrame(bounds(task))
        .groupby("animal_id")
        .protected.min()
        .reindex(ids)
        .to_numpy(bool)
    )
    for seed in seeds:
        panel = "original" if seed in original else "joint" if seed == -1 else "new"
        try:
            if seed == -1:
                rules = {
                    p: set.union(*(a[0][p] for a in prevs)) for p in ["file", "strict"]
                }
                fail = np.logical_or.reduce([a[1] for a in prevs])
                ind_risk = np.zeros(n)
                any_risk = 0.0
                for record in prevs:
                    ind_risk += (1.0 - ind_risk) * record[2]
                    any_risk += (1.0 - any_risk) * record[3]
                minimum = {p: min(a[4][p] for a in prevs) for p in ["strict", "file"]}
            else:
                info = rules_for(task, seed)
                if panel == "original":
                    prevs.append(info)
                rules, fail, ind_risk, any_risk, minimum = info
        except s.Unsupported as err:
            assert panel == "new"
            for p in ARMS:
                audits.append(
                    dict(task=task, panel=panel, seed=seed, arm=p, status=str(err))
                )
            continue
        assert not np.any(fail & protected)
        assert np.all(ind_risk[protected] == 0)
        rule_sets = {**rules, "both": rules["file"] | rules["strict"]}
        results = {}
        pb = {}
        for arm in ARMS:
            z = tally(n, rule_sets[arm])
            results[arm] = z
            total, m, deleted = z
            assert np.array_equal(
                deleted, fail if arm != "strict" else np.zeros_like(fail)
            )
            zero = np.array(m, dtype=object) == 0
            assert np.all(~zero | deleted)
            absent = np.asarray([a / missing for a in m])
            present = np.asarray([(total - a) / (den - missing) for a in m])
            gap = np.asarray(
                [(missing * total - a * den) / (missing * (den - missing)) for a in m]
            )
            pb[arm] = (total, np.array(m, dtype=object))
            risks = ind_risk if arm != "strict" else np.zeros_like(ind_risk)
            audits.append(
                dict(
                    task=task,
                    panel=panel,
                    seed=seed,
                    arm=arm,
                    status="ok",
                    animals=n,
                    numerator=str(total),
                    support=total / den,
                    min_providers=minimum.get(arm, min(minimum.values())),
                    zero=int(zero.sum()),
                    delete_fail=int(deleted.sum()),
                    shuffle_risk=any_risk if arm != "strict" else 0.0,
                    max_gap=gap.max(),
                    min_gap=gap.min(),
                    ge10=int((gap >= 0.1).sum()),
                    most_sensitive_id=ids[gap.argmax()],
                )
            )
            small = zip(ids, absent, present, gap, zero, deleted, risks, m)
            for name, a, b, g, h, j, r, z0 in small:
                v = (task, panel, seed, arm, name, a, b, g, int(h), int(j), r)
                if panel == "new":
                    metrics.append(v)
                    if arm == "both":
                        selected.append(v + (str(z0),))
                else:
                    originals.append(v + (str(z0),))
        for p in ["file", "strict"]:
            assert pb["both"][0] <= pb[p][0] and (pb["both"][1] <= pb[p][1]).all()
        if seed in (s.SPLIT, start):
            confirm_exact(task, seed, results, rules)
    print(task, len(audits), "design arms", flush=True)
    return audits, originals, selected, metrics


COLS = [
    "task",
    "panel",
    "seed",
    "arm",
    "animal_id",
    "absent",
    "present",
    "gap",
    "zero",
    "delete_fail",
    "shuffle_risk",
]
DETAIL = COLS + ["absent_num"]


def aggregate(records):
    audits = pd.DataFrame([r for result in records for r in result[0]])
    old = pd.DataFrame([r for result in records for r in result[1]], columns=DETAIL)
    one = pd.DataFrame([r for result in records for r in result[2]], columns=DETAIL)
    allids = pd.DataFrame([r for result in records for r in result[3]], columns=COLS)
    metrics = []
    for key, d in allids.groupby(["task", "arm", "animal_id"], sort=False):
        t, p, name = key
        _, _, names, c = frame(t)
        left, right = c[list(names).index(name)]
        gap = d.gap
        metrics.append(
            dict(
                task=t,
                arm=p,
                animal_id=name,
                negative=left,
                positive=right,
                partitions=len(d),
                mean_absent=d.absent.mean(),
                mean_present=d.present.mean(),
                mean_gap=gap.mean(),
                mcse_gap=gap.std(ddof=1) / np.sqrt(len(d)),
                min_gap=gap.min(),
                q025_gap=gap.quantile(0.025),
                median_gap=gap.median(),
                q975_gap=gap.quantile(0.975),
                max_gap=gap.max(),
                ge05=int((gap >= 0.05).sum()),
                ge10=int((gap >= 0.1).sum()),
                ge20=int((gap >= 0.2).sum()),
                negative_gap=int((gap < 0).sum()),
                zero=d.zero.sum(),
                delete_fail=d.delete_fail.sum(),
                mean_shuffle_risk=d.shuffle_risk.mean(),
            )
        )
    animals = pd.DataFrame(metrics)
    by_species = []
    for (t, p), d in audits.query("panel=='new' and status=='ok'").groupby(
        ["task", "arm"], sort=False
    ):
        ids = animals[(animals.task == t) & (animals.arm == p)]
        worst = ids.loc[ids.mean_gap.idxmax()]
        by_species.append(
            dict(
                task=t,
                arm=p,
                animals=len(ids),
                partitions=len(d),
                failed=REPS - len(d),
                mean_support=d.support.mean(),
                any_zero=(d.zero > 0).sum(),
                any_delete_fail=(d.delete_fail > 0).sum(),
                mean_shuffle_risk=d.shuffle_risk.mean(),
                mcse_shuffle_risk=d.shuffle_risk.std() / np.sqrt(len(d)),
                mean_max_gap=d.max_gap.mean(),
                median_max_gap=d.max_gap.median(),
                largest_mean_id=int(worst.animal_id),
                largest_mean_gap=worst.mean_gap,
                ge05_averaged=(ids.mean_gap >= 0.05).sum(),
                ge10_averaged=(ids.mean_gap >= 0.1).sum(),
                ge20_averaged=(ids.mean_gap >= 0.2).sum(),
                any_ge10=(d.ge10 > 0).sum(),
            )
        )
    limits = pd.DataFrame([r for t in s.SPECIES for r in bounds(t)])
    return dict(
        species=pd.DataFrame(by_species),
        animals=animals,
        original=old,
        designs=audits,
        conditional=one,
        limits=limits,
    )


def verify(tabs):
    a = tabs["designs"]
    prev = pd.read_csv(EXACT, dtype={"numerator": str})
    for row in a[(a.arm == "both") & (a.panel != "new")].itertuples():
        rep = "all" if row.seed == -1 else str(row.seed - s.SPLIT)
        ant = prev[(prev.task == row.task) & (prev.reps == rep)]
        assert len(ant) == 1 and int(ant.numerator.item()) == int(row.numerator)
    assert tabs["animals"].query("arm=='both'").shape[0] == 167
    assert a[a.panel == "new"].shape[0] == 7 * REPS * 3
    assert len(tabs["original"]) == 167 * 4 * 3
    assert not tabs["conditional"].duplicated(["task", "seed", "animal_id"]).any()


def path(name):
    return T / (
        "34_" + name + ".csv" + (".gz" if name in ("designs", "conditional") else "")
    )


def check_conditional(tabs):
    d = tabs["conditional"]
    designs = tabs["designs"].query("panel=='new' and arm=='both' and status=='ok'")
    for t, z in d.groupby("task"):
        n = len(frame(t)[2])
        den = n**n
        absent_den = (n - 1) ** n
        table = designs[designs.task == t].set_index("seed")
        assert len(z) == len(table) * n
        counts = {k: int(v) for k, v in table.numerator.items()}
        for row in z.itertuples():
            a = int(row.absent_num)
            b = counts[row.seed] - a
            assert 0 <= a <= absent_den and 0 <= b <= den - absent_den
            assert abs(a / absent_den - row.absent) < 1e-13
            assert abs(b / (den - absent_den) - row.present) < 1e-13
            assert abs(row.gap - row.present + row.absent) < 1e-13
            assert row.zero == (a == 0) and row.zero <= row.delete_fail
        m = z.groupby("animal_id")
        target = tabs["animals"]
        v = (
            target[(target.task == t) & (target.arm == "both")]
            .set_index("animal_id")
            .sort_index()
        )
        for k in ["absent", "present", "gap", "shuffle_risk"]:
            np.testing.assert_allclose(
                v["mean_" + k], m[k].mean(), rtol=1e-12, atol=1e-13
            )
        for k in ["delete_fail", "zero"]:
            np.testing.assert_array_equal(m[k].sum(), v[k])
            np.testing.assert_array_equal(
                z.groupby("seed")[k].sum(), table.sort_index()[k]
            )
        np.testing.assert_allclose(
            z.groupby("seed").gap.max(),
            table.sort_index().max_gap,
            rtol=1e-12,
            atol=1e-13,
        )


def check_deletion_failures(records):
    """Independent full enumeration for every detected deletion failure."""
    total = 0
    for row in records[records.delete_fail == 1].itertuples():
        ids = frame(row.task)[2]
        n = len(ids)
        assert n <= 19
        # Each row is a nonempty subset of observed animals other than
        # the removed ID. The last row keeps all the other IDs.
        present = np.arange(1, 1 << (n - 1), dtype=np.int64)[:, None]
        subset = (present & (1 << np.arange(n - 1)[None, :])) != 0
        active = np.zeros((len(present), n), bool)
        active[:, ids != row.animal_id] = subset
        good = previous.direct(row.task, row.seed - s.SPLIT, active)
        assert not good[-1] and (not good.any()) == row.zero
        hist = np.bincount(active[good].sum(axis=1), minlength=n)
        num = sum(int(hist[k]) * previous.count_orderings(n, k) for k in range(1, n))
        assert num == int(row.absent_num)
        total += len(present)
    print(
        f"Directly evaluated {total:,} nonempty subsets across all flagged single-ID deletions."
    )


def run(check, jobs):
    if not __debug__:
        raise RuntimeError("Checks require assertions.")
    if not check:
        if jobs == 1:
            rows = [one_task(t) for t in s.SPECIES]
        else:
            with ProcessPoolExecutor(jobs) as ex:
                rows = list(ex.map(one_task, s.SPECIES))
        tabs = aggregate(rows)
        verify(tabs)
        for key, df in tabs.items():
            gz = key in ("designs", "conditional")
            df.to_csv(
                path(key),
                index=False,
                float_format="%.16g",
                compression={"method": "gzip", "mtime": 0} if gz else None,
            )
        print(tabs["species"].query("arm=='both'").to_string(index=False))
        return
    tabs = {
        name: pd.read_csv(
            path(name),
            dtype={"numerator": str, "absent_num": str},
            float_precision="round_trip",
        )
        for name in [
            "species",
            "animals",
            "original",
            "designs",
            "conditional",
            "limits",
        ]
    }
    verify(tabs)
    for t in s.SPECIES:
        raw, old, one, _ = one_task(t, True)
        for key, df in [
            ("designs", pd.DataFrame(raw)),
            ("original", pd.DataFrame(old, columns=DETAIL)),
            ("conditional", pd.DataFrame(one, columns=DETAIL)),
        ]:
            z = tabs[key]
            a = z[(z.task == t) & z.seed.isin(df.seed)].reset_index(drop=True)
            pd.testing.assert_frame_equal(
                df, a, check_dtype=False, atol=1e-12, rtol=1e-12
            )
    check_conditional(tabs)
    check_deletion_failures(tabs["conditional"])
    print(
        "Matched previous exact support, all original partitions, three new partitions per species, every primary conditional probability and independent exhaustive checks."
    )


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--jobs", type=int, default=2, choices=(1, 2))
    args.add_argument("--check", action="store_true")
    cli = args.parse_args()
    run(cli.check, cli.jobs)
