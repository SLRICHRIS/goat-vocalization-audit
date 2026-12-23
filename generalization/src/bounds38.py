"""Post-plan exact feasibility of rebuilding, after seeing partial run failures.

A binary k-fold design with all original validation folds mixed requires
k distinct contributors of each class in each active outer training panel.
"""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import product
from math import comb, prod

import numpy as np
import pandas as pd
from refit38 import METHODS, ROOT, TASKS, B, T, p


def onto(n, q):
    return sum((-1) ** (q - j) * comb(q, j) * j**n for j in range(q + 1))


def clauses(t, r):
    _, y, g, ids, _ = p.sample(t)
    outer = p.group_ids(p.outer_design(t, r), g)
    counts = np.bincount(g * 2 + y, minlength=2 * len(ids)).reshape(-1, 2) > 0
    return outer, counts


def distribution(outer, c):
    n = len(c)
    # Count subsets by active subjects, total and minimum count of contributors
    # after dropping any one outer fold, capped at three for each label.
    states = Counter({(0, 0, 0, 3, 3): 1})
    for h in range(4):
        z = c[outer == h]
        kinds = np.bincount(z[:, 0].astype(int) + 2 * z[:, 1] - 1, minlength=3).tolist()
        local = Counter()
        for a, b, d in product(*(range(k + 1) for k in kinds)):
            local[a + b + d, min(3, a + d), min(3, b + d)] += prod(
                comb(x, y) for x, y in zip(kinds, (a, b, d))
            )
        assert sum(local.values()) == 2 ** len(z)
        update = Counter()
        for (m, a, b, l, u), v in states.items():
            for (i, x, y), w in local.items():
                update[
                    m + i, min(3, a + x), min(3, b + y), min(a, l + x), min(b, u + y)
                ] += v * w
        states = update
    cnt = Counter()
    for (m, a, b, l, u), v in states.items():
        cnt[m, min(l, u)] += v
    assert all(sum(cnt[i, j] for j in range(4)) == comb(n, i) for i in range(n + 1))
    q = [sum(cnt[i, j] * onto(n, i) for i in range(1, n + 1)) for j in range(4)]
    assert sum(q) == n**n
    if n <= 15:
        bits = np.arange(1, 1 << n)[:, None] >> np.arange(n) & 1
        low = np.min(
            [bits @ ((outer != h)[:, None] & c) for h in range(4)], axis=(0, 2)
        )
        assert Counter(zip(bits.sum(1), np.minimum(low, 3))) == Counter(
            {k: v for k, v in cnt.items() if k[0] > 0}
        )
    return [Fraction(sum(q[k:]), n**n) for k in range(1, 4)]


def build():
    arch = pd.read_csv(ROOT / "partitions/tables/35_nested.csv", dtype=str)
    old = {
        (z.task, int(z.rep), z.rule): Fraction(int(z.numerator), int(z.denominator))
        for z in arch.itertuples()
    }
    pr = {}
    for t in TASKS:
        for r in range(3):
            one, two, three = distribution(*clauses(t, r))
            assert one >= two >= three
            assert two == old[t, r, "LeaveOneOut"]
            for name in METHODS:
                pr[t, r, "preserve", name] = old[t, r, name] if name != p.FIXED else one
                if name not in p.RULES[:2]:
                    pr[t, r, "rebuild", name] = {p.FIXED: one, "LeaveOneOut": two}.get(
                        name, three
                    )
    rows = []
    for t in TASKS + ["Seven species"]:
        tasks = TASKS[:7] if t == "Seven species" else [t]
        for mode in ["rebuild", "preserve"]:
            for rule in METHODS:
                if (tasks[0], 0, mode, rule) not in pr:
                    continue
                reps = [prod(pr[t0, r, mode, rule] for t0 in tasks) for r in range(3)]
                mix = sum((B + 2 - r) // 3 * x for r, x in enumerate(reps)) / B
                rows.append(
                    dict(
                        task=t,
                        mode=mode,
                        rule=rule,
                        rep0=float(reps[0]),
                        rep1=float(reps[1]),
                        rep2=float(reps[2]),
                        rate=float(mix),
                        failure=float(1 - mix),
                        numerator=str(mix.numerator),
                        denominator=str(mix.denominator),
                    )
                )
    return pd.DataFrame(rows)


def verify(numeric):
    d = pd.read_csv(T / "38_weights.csv.gz")
    fits = pd.read_csv(T / "38_fits.csv.gz")
    for (t, r), chunk in d.groupby(["task", "rep"]):
        outer, c = clauses(t, r)
        inside = chunk.pivot(index="draw", columns="unit", values="multiplicity")
        low = np.min(
            [
                (inside.to_numpy() > 0).astype(int) @ ((outer != h)[:, None] & c)
                for h in range(4)
            ],
            axis=(0, 2),
        )
        q = (
            fits[(fits.task == t) & (fits.rep == r) & (fits["mode"] == "rebuild")]
            .pivot(index="draw", columns="rule", values="status")
            .loc[inside.index]
        )
        for rule in METHODS[2:]:
            assert np.array_equal(
                q[rule].to_numpy() == "ok",
                low >= {p.FIXED: 1, "LeaveOneOut": 2}.get(rule, 3),
            )
    print(
        "Matched exact carrier criteria for all seven eligible refit rules in every panel."
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    arg = ap.parse_args()
    d = build()
    f = T / "38_exact.csv"
    csv = d.to_csv(index=False, float_format="%.16g")
    if arg.check:
        assert f.read_text() == csv
        verify(d)
    else:
        f.write_text(csv)
    print(
        d.query("task=='Seven species'")[
            ["mode", "rule", "rep0", "rep1", "rep2", "rate"]
        ].to_string(index=False)
    )
