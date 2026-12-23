"""Independent numerical checks of Phase 35. Run from the repository root.

Use the screened calls, exported folds and held-out scores. No fits are run.
All feasibility counts use exact integer arithmetic. No simulated panels are used.
"""

import sys
from collections import defaultdict
from functools import cache, lru_cache
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / path) for path in ("audit/src", "partitions/src")]
import assignment as a
import numpy as np
import pandas as pd
import selection as s
from sklearn.metrics import f1_score

T = ROOT / "partitions/tables"
TASKS = s.SPECIES + [s.UK, "UK nine"]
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


def rows(name):
    path = T / f"35_{name}.csv"
    if not path.exists():
        path = path.with_suffix(".csv.gz")
    return pd.read_csv(path, float_precision="round_trip")


def index(table, names):
    keyed = {
        tuple(getattr(r, c) for c in names.split()): r
        for r in table.itertuples(index=False)
    }
    assert len(keyed) == len(table)
    return keyed


def bits(ids):
    return sum(1 << int(i) for i in ids)


@lru_cache(maxsize=50000)
def union(bad, draws):
    """Ordered sequences lying entirely inside at least one forbidden ID set.

    Count one set at a time, recursively subtracting its overlap with the
    previously counted union. Subsets of a previous set add zero.
    """
    total = 0
    prior = []
    for current in sorted(bad, key=int.bit_count, reverse=True):
        intersections = frozenset(current & p for p in prior if current & p)
        if current in intersections:
            continue
        total += current.bit_count() ** draws - union(intersections, draws)
        prior.append(current)
    return total


def supported(pool, requirements, draws):
    """Each required set must be hit by at least one draw."""
    bad = frozenset(pool & ~ids for ids in requirements)
    if pool in bad:
        return 0
    return pool.bit_count() ** draws - union(bad - {0}, draws)


def nested(tests, rules, n):
    """Partition resamples into the 15 disjoint patterns of occupied tests."""
    numerator = 0
    for subset in range(1, 16):
        active = [h for h in range(4) if subset & (1 << h)]
        pool = sum(tests[h] for h in active)
        needs = {tests[h] for h in active}
        for h in active:
            needs.update(rules[h])
        numerator += supported(pool, needs, n)
    return numerator


@cache
def subsets(n):
    """Each subset of k specified animals has k! S(n,k) ordered draws."""
    ways = [1] + [0] * n
    for _ in range(n):
        ways = [0] + [k * (ways[k] + ways[k - 1]) for k in range(1, n + 1)]
    masks = np.arange(1, 1 << n)
    weights = np.array([ways[m.bit_count()] for m in range(1, 1 << n)], dtype=np.int64)
    assert int(weights.sum()) == n**n
    return masks, weights


def exhaustive(tests, partitions, n):
    """Independent direct occupancy check on every nonempty active subset."""
    masks, weights = subsets(n)
    ok = np.ones(len(masks), dtype=bool)
    for test, layouts in zip(tests, partitions):
        for layout in layouts:
            for label in ("class0", "class1"):
                # An occupied outer test needs this label in two or more
                # occupied development folds, including for every repeat.
                occupied = np.zeros(len(masks), dtype=int)
                for fold in {r.fold for r in layout}:
                    ids = bits(
                        r.unit for r in layout if r.fold == fold and getattr(r, label)
                    )
                    occupied += (masks & ids) != 0
                ok &= ((masks & test) == 0) | (occupied >= 2)
    return int(weights[ok].sum())


def splits(size):
    """All ways to distribute one observed type count among three folds."""
    return [(i, j, size - i - j) for i in range(size + 1) for j in range(size - i + 1)]


@cache
def optima(totals):
    """Enumerate columns of the table, unlike assignment's row construction."""
    n = sum(totals)
    tables = set()
    for columns in product(*(splits(t) for t in totals)):
        tab = tuple(sorted(zip(*columns)))
        sizes = [sum(row) for row in tab]
        if max(sizes) - min(sizes) <= 1 and all(min(i, j) + k for i, j, k in tab):
            tables.add(tab)
    assert tables == {tuple(sorted(t)) for t in a.tables(totals)}
    counts = []
    pool = (1 << n) - 1
    for tab in tables:
        # Bit positions index the observed animal types in this allocation.
        cursor = 0
        by_fold = []
        cells = []
        for h, row in enumerate(tab):
            types = []
            for j, number in enumerate(row):
                cells.extend([(h, j)] * number)
                types.append(((1 << number) - 1) << cursor)
                cursor += number
            by_fold.append((types[0] | types[2], types[1] | types[2]))
        assert cursor == n
        needs = {col[i - 1] | col[i - 2] for col in zip(*by_fold) for i in range(3)}
        num = supported(pool, needs, n)
        assert num == a.numerator(tab, n)
        no_one = [supported(pool ^ (1 << i), needs, n) for i in range(n)]
        expected = dict(a.absent(tab, n))
        assert no_one == [expected[cell] for cell in cells]
        counts.append((num, min(no_one)))
    best, worst = max(counts)
    return (
        len(counts),
        best,
        min(counts)[0],
        sum(x == best for x, _ in counts),
        counts.count((best, worst)),
        worst,
    )


def audit_panel(ids, dev, counts, layouts, record, cert):
    """Require each development ID exactly once per repeat, with real counts."""
    n = len(dev)
    pool = bits(dev)
    joint, individual, balance = set(), [], []
    fits = 0
    mixed = True
    for repeat, table in enumerate(layouts):
        assert [r.unit for r in table] == dev
        assert [r.animal_id for r in table] == list(ids[dev])
        assert [(r.class0, r.class1) for r in table] == list(map(tuple, counts))
        assert all(r.repeat == repeat for r in table)
        if record.rule in ("Optimized", "Types", "Balance"):
            assert np.ptp(np.bincount([r.fold for r in table])) <= 1
        k = n if record.rule == "LeaveOneOut" else 3
        assert {r.fold for r in table} == set(range(k))
        needs = set()
        for fold in range(k):
            valid = bits(r.unit for r in table if r.fold == fold)
            for label, key in enumerate(("class0", "class1")):
                train = bits(
                    r.unit for r in table if r.fold != fold and getattr(r, key)
                )
                assert train and not (train & valid)
                needs.add(train)
                size = sum(getattr(r, key) for r in table if r.fold == fold)
                mixed &= bool(size)
                balance.append(abs(size / counts[:, label].sum() - 1 / k))
        fits += k
        individual.append(supported(pool, needs, n))
        joint.update(needs)
    assert int(record.required_fits) == fits
    assert int(record.minimum_carriers) == min(m.bit_count() for m in joint)
    assert (
        record.supported and record.status == "ok" and mixed == record.mixed_validation
    )
    num = supported(pool, joint, n)
    omitted = [supported(pool ^ (1 << i), joint, n) for i in dev]
    assert record.critical_ids == omitted.count(0)
    assert (int(record.numerator), int(record.denominator)) == (num, n**n)
    assert (int(record.worst_count), int(record.absent_total)) == (
        min(omitted),
        (n - 1) ** n,
    )
    if record.rule in ("Types", "Optimized"):
        assert (num, min(omitted)) == (
            int(cert.best_count),
            int(cert.worst_absent_count),
        )
    np.testing.assert_allclose(
        [
            record.probability,
            record.worst_absent,
            record.per_partition,
            record.imbalance,
        ],
        [
            num / n**n,
            min(omitted) / (n - 1) ** n,
            sum(individual) / (len(layouts) * n**n),
            sum(balance) / (4 * len(layouts)),
        ],
        rtol=0,
        atol=1e-13,
    )
    return joint


def panel(task):
    _, y, g, _, _, ids, _ = s.data(s.UK if task == "UK nine" else task)
    if task == "UK nine":
        keep = ids[g] != 99030
        y = y[keep]
        ids, g = np.unique(ids[g[keep]], return_inverse=True)
    return y, g, ids


def check_scores(y, g, outer, p, thresholds, records):
    assert np.array_equal(p.row, np.arange(len(y)))
    assert np.array_equal(p.unit, g) and np.array_equal(p.label, y)
    assert np.array_equal(p.outer, outer)
    assert p.prob.between(0, 1).all()
    assert np.array_equal(p.cutoff, np.array(thresholds)[outer])
    assert np.array_equal(p.hard, p.prob > p.cutoff)
    for how, weights in (("unit", 1 / np.bincount(g)[g]), ("call", np.ones(len(y)))):
        f1 = f1_score(y, p.hard, average="macro", sample_weight=weights)
        brier = 2 * np.average((y - p.prob) ** 2, weights=weights)
        old = records[how]
        np.testing.assert_allclose([f1, brier], [old.f1, old.brier], atol=1e-12, rtol=0)


def main():
    if not __debug__:
        raise RuntimeError("Enable Python assertions.")
    certs = index(rows("optima"), "task rep outer")
    panels = index(rows("panels"), "task rep outer rule")
    nests = index(rows("nested"), "task rep rule")
    scores = index(rows("scores"), "task rep rule weight")
    predictions = dict(tuple(rows("predictions").groupby(["task", "rep", "rule"])))
    layouts, candidates = defaultdict(list), defaultdict(list)
    for r in rows("assignments").itertuples(index=False):
        layouts[r.task, r.rep, r.outer, r.rule, r.repeat].append(r)
    for r in rows("candidates").itertuples(index=False):
        candidates[r.task, r.rep, r.outer, r.rule].append(r)
    assert len(certs) == 108 and len(panels) == 864 and len(nests) == 216
    assert len(candidates) == 864 and len(layouts) == 1296
    assert len(scores) == 486 and len(predictions) == 243
    for task in TASKS:
        y, g, ids = panel(task)
        n = len(ids)
        for rep in range(3):
            outer = s.split_groups(g, y, 4, np.random.default_rng(s.SPLIT + rep))
            tests, needs, thresholds = [], defaultdict(list), defaultdict(list)
            partitions = defaultdict(list)
            for h in range(4):
                key = (task, rep, h)
                test = set(g[outer == h])
                dev = sorted(map(int, set(g[outer != h])))
                assert set(dev) | test == set(range(n))
                assert not set(g[outer != h]) & test
                tests.append(bits(test))
                counts = np.array([np.bincount(y[g == i], minlength=2) for i in dev])
                totals = tuple(
                    int(z)
                    for z in (
                        (counts[:, 1] == 0).sum(),
                        (counts[:, 0] == 0).sum(),
                        (counts.min(1) > 0).sum(),
                    )
                )
                c = certs[key]
                assert (c.n_train, c.n_test) == (len(dev), len(test))
                assert (int(c.denominator), int(c.absent_denominator)) == (
                    len(dev) ** len(dev),
                    (len(dev) - 1) ** len(dev),
                )
                assert optima(totals) == (
                    c.patterns,
                    int(c.best_count),
                    int(c.lowest_count),
                    c.joint_ties,
                    c.optimal_patterns,
                    int(c.worst_absent_count),
                )
                for rule in RULES:
                    at = (*key, rule)
                    record = panels[at]
                    repeat = 5 if rule == "Repeated" else 1
                    assignments = [layouts[at + (k,)] for k in range(repeat)]
                    partitions[rule].append(assignments)
                    needs[rule].append(
                        audit_panel(ids, dev, counts, assignments, record, c)
                    )
                    models = candidates[at]
                    assert [r.model for r in models] == s.MODELS
                    assert sum(r.selected for r in models) == 1
                    winner = max(models, key=lambda r: (r.f1, -r.brier))
                    assert winner.selected and winner.model == record.model
                    assert winner.cut == record.cutoff and winner.cut in (
                        0.35,
                        0.5,
                        0.65,
                    )
                    thresholds[rule].append(winner.cut)
            assert sum(tests) == (1 << n) - 1
            thresholds[FIXED] = [0.5] * 4
            for rule in RULES + [FIXED]:
                at = (task, rep, rule)
                if rule != FIXED:
                    row = nests[at]
                    success = nested(tests, needs[rule], n)
                    assert (
                        success == int(row.numerator) and int(row.denominator) == n**n
                    )
                    if n in (9, 10, 15):
                        assert success == exhaustive(tests, partitions[rule], n)
                    assert abs(row.probability - success / n**n) < 1e-13
                check_scores(
                    y,
                    g,
                    outer,
                    predictions[at],
                    thresholds[rule],
                    {w: scores[at + (w,)] for w in ("unit", "call")},
                )
    print(
        f"Verified {len(certs)} optima across {sum(c.patterns for c in certs.values()):,} "
        f"patterns including repeats, {len(panels)} validation designs, "
        f"{len(nests)} exact nested counts (72 also by exhaustive subsets), {sum(map(len, predictions.values())):,} "
        f"held-out predictions and {len(scores)} weighted score pairs."
    )


if __name__ == "__main__":
    main()
