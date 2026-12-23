"""Exact class-availability calculations for grouped multiclass validation."""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "generalization/tables"
LABELS = ["FoodAnticipation", "FoodFrustration", "ShortIsolation"]
PANELS = ["UK all", "UK without 99030", "UK complete"]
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


def _validate(counts):
    a = np.asarray(counts)
    if (
        a.ndim != 2
        or not a.size
        or a.dtype.kind not in "uib"
        or (a < 0).any()
        or not (a > 0).any(axis=1).all()
    ):
        raise ValueError(
            "Supply a nonempty integer count matrix with nonnegative counts and a label for every ID."
        )
    return a


def _mask(ids):
    return sum(1 << int(i) for i in ids)


def _combine(terms, carriers, by_fold):
    # Class is represented in >=2 occupied folds. For zero carriers, all
    # k confinement indicators are true, so add back (k-1).
    out = Counter()
    for excluded, coeff in terms.items():
        out[excluded] += coeff
        for own in by_fold:
            out[excluded | (carriers ^ own)] -= coeff
        out[excluded | carriers] += (len(by_fold) - 1) * coeff
    return {z: w for z, w in out.items() if w}


def _polynomial(counts, folds):
    """Coefficient of z^r multiplies (n-r)^d. IDs occur in one component each."""
    carriers = [_mask(np.flatnonzero(col)) for col in (counts > 0).T]
    parts = []
    for fold in folds:
        f = np.asarray(fold)
        if f.shape != (len(counts),) or f.dtype.kind not in "ui":
            raise ValueError("One integer fold per ID is required.")
        parts.append([_mask(np.flatnonzero(f == j)) for j in np.unique(f)])
    if not parts:
        raise ValueError("At least one fold assignment is required.")
    if 0 in carriers:
        return {}
    todo = set(range(len(carriers)))
    result = {0: 1}
    while todo:
        comp = {min(todo)}
        todo -= comp
        used = carriers[next(iter(comp))]
        while True:
            new = {j for j in todo if used & carriers[j]}
            if not new:
                break
            for j in new:
                used |= carriers[j]
            comp.update(new)
            todo -= new
        terms = {0: 1}
        for c in sorted(comp):
            h = carriers[c]
            for p in parts:
                own = [h & f for f in p if h & f]
                if len(own) < 2:
                    return {}
                terms = _combine(terms, h, own)
        poly = Counter()
        for ids, coeff in terms.items():
            poly[ids.bit_count()] += coeff
        out = Counter()
        for i, x in result.items():
            for j, y in poly.items():
                out[i + j] += x * y
        result = {z: w for z, w in out.items() if w}
    return result


def _joint(counts, folds, draws):
    result = sum(
        c * (len(counts) - i) ** draws for i, c in _polynomial(counts, folds).items()
    )
    assert 0 <= result <= len(counts) ** draws
    return result


def support_count(counts, fold, draws=None):
    """Integer success numerator for a fixed assignment of n units to k folds.

    counts is the n-by-C integer matrix of calls by group and label. fold
    assigns an integer holdout index to each group. Draws default to n.
    Divide by n**draws for the exact probability. All groups drawn are
    sampled uniformly with replacement. Every used training complement
    must contain every class. Empty holdouts are skipped. Groups, training
    labels and fold assignments are fixed for the probability calculation.
    """
    counts = _validate(counts)
    if draws is None:
        draws = len(counts)
    if not isinstance(draws, (int, np.integer)) or draws < 1:
        raise ValueError("draws must be a positive integer")
    return _joint(counts, [fold], int(draws))


def _signed_terms(counts, folds):
    """Return full ID sets for single-ID absence calculations on small panels."""
    terms = {0: 1}
    for col in (counts > 0).T:
        h = _mask(np.flatnonzero(col))
        for f in folds:
            own = [_mask(np.flatnonzero((f == j) & col)) for j in np.unique(f)]
            terms = _combine(terms, h, own)
    return terms


def _absences(counts, folds):
    n = len(counts)
    terms = _signed_terms(counts, folds)
    return [
        sum(w * (n - (z | (1 << i)).bit_count()) ** n for z, w in terms.items())
        for i in range(n)
    ]


def _types(a):
    return tuple(_mask(np.flatnonzero(row)) for row in a)


def _rows(limits, width, full):
    """Generate every count vector fitting one fold and covering all labels."""

    def recurse(j, remaining, seen, row):
        if j == len(limits):
            if not remaining and seen == full:
                yield tuple(row)
            return
        m, t = limits[j]
        low = max(0, remaining - sum(v for _, v in limits[j + 1 :]))
        for u in range(low, min(t, remaining) + 1):
            yield from recurse(j + 1, remaining - u, seen | m if u else seen, row + [u])

    yield from recurse(0, width, 0, [])


def _tables(masks, totals, widths, full):
    # Widths ascending. Quotient by permutations of equal-sized rows.
    for a in _rows(tuple(zip(masks, totals)), widths[0], full):
        t = tuple(i - j for i, j in zip(totals, a))
        for b in _rows(tuple(zip(masks, t)), widths[1], full):
            c = tuple(i - j for i, j in zip(t, b))
            if (widths[0] == widths[1] and a > b) or (widths[1] == widths[2] and b > c):
                continue
            remaining = 0
            for m, r in zip(masks, c):
                if r:
                    remaining |= m
            if remaining == full:
                yield a, b, c


def _multiplicity(table, totals, widths):
    # Each equal-sized fold permutation is a different labelled assignment
    # unless entire rows coincide. IDs in a column can exchange their seats.
    fact = math.factorial
    x = math.prod(fact(t) for t in Counter(widths).values())
    y = math.prod(fact(t) for t in Counter(table).values())
    x *= math.prod(fact(v) for v in totals)
    y *= math.prod(fact(v) for row in table for v in row)
    assert x % y == 0
    return x // y


def _type_score(table, masks, classes, draws):
    """Compress observed type multiplicities into ID blocks for exact counting."""
    size = 0
    parts = [[] for _ in range(classes)]
    for row in table:
        labels = [0] * classes
        for mask, number in zip(masks, row):
            block = ((1 << number) - 1) << size
            for j in range(classes):
                if mask & (1 << j):
                    labels[j] |= block
            size += number
        for j, v in enumerate(labels):
            parts[j].append(v)
    terms = {0: 1}
    for folds in parts:
        terms = _combine(terms, sum(folds), folds)
    return sum(c * (size - i.bit_count()) ** draws for i, c in terms.items())


def _worst(table, masks, c, n):
    def eligible():
        for k, row in enumerate(table):
            for i, u in enumerate(row):
                if u:
                    reduced = [list(v) for v in table]
                    reduced[k][i] -= 1
                    yield _type_score(reduced, masks, c, n)

    return min(eligible())


def _legal_assignments(a, widths):
    """Independent individual-level state recurrence for ordered assignments."""
    full = (1 << a.shape[1]) - 1
    states = {((0, 0, 0), (0, 0, 0)): 1}
    for m in _types(a):
        nxt = Counter()
        for (loads, seen), value in states.items():
            for j in range(3):
                if loads[j] < widths[j]:
                    t = list(loads)
                    t[j] += 1
                    h = list(seen)
                    h[j] |= m
                    nxt[tuple(t), tuple(h)] += value
        states = nxt
    return states.get((widths, (full,) * 3), 0)


def _search(a):
    n, c = a.shape
    widths = tuple((n + i) // 3 for i in range(3))
    masks, totals = zip(*sorted(Counter(_types(a)).items()))
    pts = []
    for table in _tables(masks, totals, widths, (1 << c) - 1):
        pts.append(
            (
                table,
                _type_score(table, masks, c, n),
                _multiplicity(table, totals, widths),
            )
        )
    if not pts:
        raise ValueError(
            "No balanced three-fold design covering every class in each fold."
        )
    ways = sum(p[2] for p in pts)
    assert ways == _legal_assignments(a, widths)
    best = max(p[1] for p in pts)
    tied = {t: _worst(t, masks, c, n) for t, b, _ in pts if b == best}
    worst = max(tied.values())
    winner = min(t for t, v in tied.items() if v == worst)
    return winner, masks, pts, tied


def _assign(a, table, masks, rng):
    types = np.array(_types(a), dtype=object)
    f = np.empty(len(types), dtype=int)
    for m, alloc in zip(masks, zip(*table)):
        f[rng.permutation(np.flatnonzero(types == m))] = np.repeat(np.arange(3), alloc)
    return f


def _loads(a, f):
    return np.array([a[f == j].sum(0) for j in np.unique(f)])


def _imbalance(a, f):
    loads = _loads(a, f)
    return float(np.abs(loads / a.sum(0) - 1 / len(loads)).sum() / (2 * a.shape[1]))


def _balance(a, f, restricted):
    """Integer-valued objective, strict descent under two-ID exchanges."""
    f = f.copy()
    loads = _loads(a, f)
    weights = a.sum(0).tolist()
    q = math.lcm(*weights)
    mult = [q // w for w in weights]
    types = _types(a)

    def loss(m):
        return sum(abs(3 * int(u) - t) * v for u, t, v in zip(m, weights, mult))

    pairs = [
        (i, j)
        for i, j in combinations(range(len(a)), 2)
        if not restricted or types[i] == types[j]
    ]
    while True:
        costs = list(map(loss, loads))
        delta = 0
        choice = None
        for i, j in pairs:
            r, s = f[i], f[j]
            if r == s:
                continue
            p = loads[r] - a[i] + a[j]
            t = loads[s] - a[j] + a[i]
            if p.min() == 0 or t.min() == 0:
                continue
            v = costs[r] + costs[s] - loss(p) - loss(t)
            if v > delta:
                delta = v
                choice = (i, j, r, s, p, t)
        if choice is None:
            return f
        i, j, r, s, p, t = choice
        loads[r], loads[s] = p, t
        f[i], f[j] = s, r


def _apply(a, table, masks, seed, starts):
    rng = np.random.default_rng(seed)
    first = [_assign(a, table, masks, rng) for _ in range(starts)]
    fit = min((_balance(a, f, True) for f in first), key=lambda f: _imbalance(a, f))
    return fit, first[0]


def optimize(counts, seed=500100, starts=8):
    """Exact feasibility optimum over count-balanced three-fold allocations.

    Each original validation fold must contain all labels. An integer
    allocation search is practical only for a modest number of distinct
    label types and units. Call balancing for tied types is heuristic.
    Returns fold indices and both optimal integer numerators.
    """
    a = _validate(counts).astype(np.int64)
    if starts < 1 or (a > 0).sum(0).min() < 3:
        raise ValueError("Need >=1 start and >=3 groups per label.")
    table, masks, pts, tied = _search(a)
    f, _ = _apply(a, table, masks, seed, starts)
    return f, max(q[1] for q in pts), tied[table]


def _read_uk():
    d = pd.read_csv(ROOT / "results/UK_calls.csv")
    q = pd.read_csv(ROOT / "results/UK_near_duplicates.csv").query("contained_flag==1")
    drop = set(q.file_a) | set(q.file_b)
    assert len(drop) == 4
    u = d.loc[~d.file.isin(drop), ["file", "animal_id", "context"]].copy()
    assert u.file.is_unique and not u.isna().any().any()
    assert (
        len(u) == 357 and u.animal_id.nunique() == 19 and set(u.context) == set(LABELS)
    )
    return pd.crosstab(u.animal_id, u.context)[LABELS]


def _baseline(a, seed):
    k = len(a)
    g = np.repeat(np.arange(k), a.sum(axis=1))
    y = np.concatenate([np.repeat(np.arange(a.shape[1]), row) for row in a])
    out = {}
    for name, method in zip(RULES[:2], [GroupKFold(3), StratifiedGroupKFold(3)]):
        f = np.full(k, -1)
        for j, (train, test) in enumerate(method.split(np.zeros(len(g)), y, g)):
            assert not set(g[train]) & set(g[test])
            f[g[test]] = j
        assert np.all(f >= 0)
        out[name] = [f]
    rng = np.random.default_rng(seed)
    choices = []
    for _ in range(10000):
        f = rng.permutation(k) % 3
        if _loads(a, f).min() > 0:
            choices.append(f)
            if len(choices) == 8:
                break
    if len(choices) != 8:
        raise ValueError("Cannot draw enough valid assignments.")
    out["Shuffled"] = choices[:1]
    out["Repeated"] = choices[:5]
    out["LeaveOneOut"] = [np.arange(k)]
    out["Balance"] = [
        min((_balance(a, f, False) for f in choices), key=lambda f: _imbalance(a, f))
    ]
    return out


def _invert_masks(a, patterns, masks):
    """Check every type allocation by inversion on the 3-by-C label-presence cube."""
    n, c = a.shape
    # For each occupancy pattern y compute the indicator H(y) of success.
    # All draws restricted to x allow every y contained in x. Invert this
    # relation on the Boolean cube for H, then weight the allowed draws.
    full = (1 << c) - 1
    allowed = {}
    for k in range(1 << (3 * c)):
        x, y, z = [(k >> (i * c)) & full for i in range(3)]
        allowed[k] = int(((x & y) | (y & z) | (x & z)) == full)
    for j in range(3 * c):
        bit = 1 << j
        for k in allowed:
            if not (bit & k):
                allowed[k] -= allowed[k | bit]
    coeff = [
        tuple((k >> (i * c)) & full for i in range(3)) + (v,)
        for k, v in allowed.items()
        if v
    ]
    powers = [r**n for r in range(n + 1)]

    @lru_cache(None)
    def permitted(row):
        return [
            sum(v for v, t in zip(row, masks) if t & j == t) for j in range(full + 1)
        ]

    for table, num, _ in patterns:
        p, q, r = map(permitted, table)
        total = sum(w * powers[p[x] + q[y] + r[z]] for x, y, z, w in coeff)
        assert total == num


def _onto(n):
    """Number of ordered n-draw sequences covering a specific s-ID subset."""
    v = [1] + [0] * n
    for _ in range(n):
        v = [0] + [s * (v[s] + v[s - 1]) for s in range(1, n + 1)]
    assert sum(math.comb(n, s) * x for s, x in enumerate(v)) == n**n
    return v


def _direct(a, folds):
    # Explicitly examine each active-ID subset once. Require each nonempty
    # test to have all labels in the complementary training IDs.
    n = len(a)
    active = np.arange(1, 1 << n, dtype=np.uint32)
    ok = np.ones(len(active), dtype=bool)
    for f in folds:
        for j in np.unique(f):
            test = (active & _mask(np.flatnonzero(f == j))) != 0
            for label in (a > 0).T:
                providers = _mask(np.flatnonzero((f != j) & label))
                ok &= (~test) | ((active & providers) != 0)
    ids = active[ok]
    size = np.bitwise_count(ids)
    weights = _onto(n)

    def total(s):
        return sum(w * int(g) for w, g in zip(weights, np.bincount(s, minlength=n + 1)))

    return total(size), [total(size[(ids & (1 << i)) == 0]) for i in range(n)]


def _binary_check(d):
    sys.path.insert(0, str(ROOT / "partitions/src"))
    import assignment

    nchecks = 0
    for i, cols in enumerate(combinations(LABELS, 2)):
        counts = d.loc[:, list(cols)]
        a = counts[counts.sum(1) > 0].to_numpy()
        methods = _baseline(a, 400100 + i)
        for folds in methods.values():
            for f in folds:
                assert support_count(a, f) == assignment.numerator(
                    assignment.margins(a, f), len(a)
                )
                nchecks += 1
        _, b, w = optimize(a)
        _, _, prior = assignment.design(a)
        assert b == prior["best_count"] and w == prior["worst_absent_count"]
    return nchecks


def _serialize(table):
    return "|".join(" ".join(map(str, row)) for row in table)


def _panel(d, idx, verify):
    panel = PANELS[idx]
    seed = 400100 + idx
    a = d.to_numpy()
    n, c = a.shape
    denominator = n**n
    noid = (n - 1) ** n
    opt, masks, pts, tied = _search(a)
    if verify:
        _invert_masks(a, pts, masks)
    widths = tuple((n + i) // 3 for i in range(3))
    eligible = sum(t for _, _, t in pts)
    all_assignments = math.factorial(n) // math.prod(math.factorial(w) for w in widths)
    mean_num = sum(v * t for _, v, t in pts)
    best = max(v for _, v, _ in pts)
    worst = min(v for _, v, _ in pts)
    best_absent = tied[opt]
    rate = best / denominator
    mean = mean_num / (eligible * denominator)
    cert = dict(
        panel=panel,
        animals=n,
        calls=int(a.sum()),
        seed=seed,
        patterns=len(pts),
        widths=" ".join(map(str, widths)),
        balanced=all_assignments,
        eligible=eligible,
        type_masks=" ".join(map(str, masks)),
        optimal_table=_serialize(opt),
        best_ways=sum(t for _, v, t in pts if v == best),
        best_patterns=len(tied),
        optima=sum(q == best_absent for q in tied.values()),
        best=rate,
        mean=mean,
        worst=worst / denominator,
        best_absent=best_absent / noid,
        best_count=best,
        mean_sum=mean_num,
        mean_denominator=eligible * denominator,
        worst_count=worst,
        denominator=denominator,
        absent_count=best_absent,
        absent_denominator=noid,
    )
    layouts = [
        dict(
            panel=panel,
            table=_serialize(t),
            assignments=q,
            numerator=v,
            support=v / denominator,
            optimal=int(t == opt),
        )
        for t, v, q in pts
    ]
    methods = _baseline(a, seed)
    final, first = _apply(a, opt, masks, seed + 100000, 8)
    methods["Types"] = [first]
    methods["Optimized"] = [final]
    designs = []
    choices = []
    carriers = []
    conditions = []
    for name in RULES:
        folds = methods[name]
        count = _joint(a, folds, n)
        absent = _absences(a, folds)
        assert all(0 <= x <= noid for x in absent)
        if verify:
            assert (count, absent) == _direct(a, folds)
        if name in {"Optimized", "Types"}:
            assert count == best and min(absent) == best_absent
        assignments = [support_count(a, f) for f in folds]
        assert 0 <= count <= min(assignments)
        imbalance = float(np.mean([_imbalance(a, f) for f in folds]))
        train_min = n
        test_min = n
        vulnerable = set()
        for k, f in enumerate(folds):
            for j, animal in enumerate(d.index):
                choices.append(
                    dict(
                        panel=panel,
                        rule=name,
                        repeat=k,
                        animal_id=animal,
                        fold=f[j],
                        **dict(zip(LABELS, a[j])),
                    )
                )
            for hold in np.unique(f):
                for l, label in enumerate(LABELS):
                    ids = a[:, l] > 0
                    train = (f != hold) & ids
                    test = (f == hold) & ids
                    train_min = min(train_min, int(train.sum()))
                    test_min = min(test_min, int(test.sum()))
                    if train.sum() == 1:
                        vulnerable.add(int(np.flatnonzero(train)[0]))
                    carriers.append(
                        dict(
                            panel=panel,
                            rule=name,
                            repeat=k,
                            fold=hold,
                            context=label,
                            validation_ids=int(test.sum()),
                            training_ids=int(train.sum()),
                            validation_calls=int(a[test, l].sum()),
                            training_calls=int(a[train, l].sum()),
                        )
                    )
        if train_min == 0:
            assert count == 0
        designs.append(
            dict(
                panel=panel,
                rule=name,
                animals=n,
                calls=int(a.sum()),
                support=count / denominator,
                numerator=count,
                denominator=denominator,
                mean_partition=sum(assignments) / (denominator * len(assignments)),
                worst_absent=min(absent) / noid,
                absent_count=min(absent),
                absent_denominator=noid,
                min_carriers=train_min,
                validation_coverage=int(test_min > 0),
                validation_min=test_min,
                imbalance=imbalance,
                balanced_sizes=int(all(np.ptp(np.bincount(f)) <= 1 for f in folds)),
                fits=sum(len(np.unique(f)) for f in folds),
                training_coverage=int(train_min > 0),
            )
        )
        for i, animal in enumerate(d.index):
            conditions.append(
                dict(
                    panel=panel,
                    rule=name,
                    animal_id=animal,
                    omitted_numerator=absent[i],
                    omitted_support=absent[i] / noid,
                    present_support=(count - absent[i]) / (denominator - noid),
                    valid_single_deletion=int(train_min > 0 and i not in vulnerable),
                )
            )
    return [cert], layouts, designs, choices, carriers, conditions


def run(check):
    d = _read_uk()
    panels = [d, d.drop(99030), d[d.gt(0).all(axis=1)]]
    assert [len(p) for p in panels] == [19, 18, 8]
    groups = [_panel(p, i, check) for i, p in enumerate(panels)]
    names = ["panels", "patterns", "designs", "assignments", "carriers", "conditional"]
    if check:
        binary = _binary_check(d)
        print(
            "Binary reduction matched",
            binary,
            "fixed partitions and both optimum numerators for all three context pairs.",
        )
    else:
        OUT.mkdir(parents=True, exist_ok=True)
    for key, batches in zip(names, zip(*groups)):
        z = pd.DataFrame([r for rows in batches for r in rows])
        name = OUT / ("40m_" + key + ".csv")
        payload = z.to_csv(index=False, float_format="%.16g", lineterminator="\n")
        if check:
            assert name.read_text(encoding="utf8") == payload, key
        else:
            name.write_text(payload, encoding="utf8")
        print(name.name, len(z))
    subsets = sum(len(RULES) * (2 ** len(p) - 1) for p in panels)
    if check:
        print(
            f"Checked {subsets:,} UK design-subset combinations and all three panels by exact inversion."
        )
    print(
        pd.DataFrame([r for g in groups for r in g[2]])[
            [
                "panel",
                "rule",
                "support",
                "mean_partition",
                "worst_absent",
                "imbalance",
                "min_carriers",
                "validation_coverage",
                "fits",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify all outputs and independently check numerators.",
    )
    run(parser.parse_args().check)
