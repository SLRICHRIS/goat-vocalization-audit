"""Eight-context group support and a finite optimality certificate for the Italian archive."""

from __future__ import annotations

import argparse
from functools import lru_cache
from itertools import permutations, product
from pathlib import Path

import numpy as np
import pandas as pd
from multiclass import support_count
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
T = ROOT / "generalization/tables"
N = 849
D = N**N


@lru_cache(None)
def power(r):
    """Number of ordered draws avoiding r named groups."""
    return int(N - r) ** N


def lack(parts):
    m = sum(parts)
    return sum(power(m - k) for k in parts) - (len(parts) - 1) * power(m)


def balanced(m):
    return tuple((m + i) // 3 for i in range(3))


def numbers(a, f):
    k = int(max(f)) + 1
    return tuple(tuple(map(int, np.bincount(f[col > 0], minlength=k))) for col in a.T)


def add(poly, i, x):
    if x:
        poly[i] = poly.get(i, 0) + x


def mul(left, right):
    out = {}
    for i, x in left.items():
        for j, y in right.items():
            add(out, i + j, x * y)
    return out


def separate(parts):
    # Alternative count, conditional on inclusion of the only mixed group:
    # z^i represents avoidance of i exclusive carriers.
    poly = {0: 1}
    for part in parts:
        v = {0: 1}
        for k in part:
            add(v, sum(part) - k, -1)
        add(v, sum(part), len(part) - 1)
        poly = mul(poly, v)
    return poly


def independent(parts, mixed_col, shared_fold):
    rest = separate([p for j, p in enumerate(parts) if j not in mixed_col])
    absent = []
    present = rest
    for j in mixed_col:
        own = list(parts[j])
        own[shared_fold] -= 1
        assert min(own) >= 0
        absent.append(own)
        r = sum(own) - own[shared_fold]
        assert r > 0
        present = mul(present, {0: 1, r: -1})
    no = mul(rest, separate(absent))
    return sum(v * power(i + 1) for i, v in no.items()) + sum(
        v * (power(i) - power(i + 1)) for i, v in present.items()
    )


def materialize(counts, idx, table):
    # Mixed group assigned to fold zero. Distribute calls by descending
    # within-label size, always respecting the carrier quotas.
    f = np.full(len(counts), -1, int)
    f[idx] = 0
    for j, p in enumerate(table):
        quotas = np.array(p)
        if counts[idx, j] > 0:
            quotas[0] -= 1
        loads = np.array([counts[idx, j], 0, 0])
        groups = [g for g in np.flatnonzero(counts[:, j]) if g != idx]
        for g in sorted(groups, key=lambda u: (-counts[u, j], u)):
            k = min(np.flatnonzero(quotas), key=lambda h: (loads[h], h))
            f[g] = k
            quotas[k] -= 1
            loads[k] += counts[g, j]
        assert not quotas.any()
    assert (f >= 0).all() and numbers(counts, f) == table
    return f


def certificate(a, idx, names):
    m = list(map(int, (a > 0).sum(0)))
    pairs = tuple(np.flatnonzero(a[idx]))
    assert len(m) == 8 and len(pairs) == 2 and sum(m) == N + 1
    # Canonicalize mixed fold to index zero. Other permutations cannot affect
    # support if they preserve the carrier count in the mixed fold.
    representatives = {}
    free = set()
    candidates = 0
    for table in product(*(sorted(set(permutations(balanced(x)))) for x in m)):
        key = tuple(table[j][0] for j in pairs)
        free.add(key)
        if np.array_equal(np.sum(table, axis=0), [284, 283, 283]):
            representatives.setdefault(key, table)
            candidates += 1
    assert free == set(representatives)
    options = []
    for key, table in sorted(representatives.items()):
        f = materialize(a, idx, table)
        numerator = support_count(a, f)
        assert independent(table, pairs, 0) == numerator
        options.append((D - numerator, key, table))
    bound, _, best = min(options)
    # Any better layout must leave at least low contributors outside
    # every fold for every label, since one avoidance event is a failure.
    low = next(r for r in range(N + 1) if power(r) <= bound)
    assert low > 1
    # For an event missing r contributors of class j, each other confinement
    # event rules out >=low-1 additional groups. Upper bound is relative to
    # the largest single event, which is no larger than class j failure.
    overlap = 9 * (len(m) - 1) * power(low - 1)
    proof = []
    for name, k in zip(names, m):
        best_j = lack(balanced(k))
        alt = min(
            lack((i, h, k - i - h))
            for i in range(k // 3 + 1)
            for h in range(i, (k - i) // 2 + 1)
            if k - i - h - i > 1
        )
        assert (alt - best_j) * D > overlap * alt
        proof.append(
            dict(
                label=name,
                groups=k,
                minimum_required=low,
                balanced_failure=best_j / D,
                second_failure=alt / D,
                relative_penalty=(alt - best_j) / alt,
                relative_overlap_bound=overlap / D,
                certified=True,
            )
        )
    variants = [
        dict(
            first=int(k[0]),
            second=int(k[1]),
            failure=q / D,
            failed_orders=str(q),
            optimal=q == bound,
            balanced_tables=candidates,
        )
        for q, k, _ in options
    ]
    return materialize(a, idx, best), proof, variants


def build():
    d = pd.read_csv(ROOT / "results/IT_groups.csv")
    assert len(d) == 4147 and d.file.is_unique
    a0 = pd.crosstab(d.linked_group, d.context)
    assert len(a0) == N and d.groupby("linked_group").group_fold.nunique().max() == 1
    a = a0.to_numpy()
    names = a0.columns.tolist()
    (idx,) = np.flatnonzero((a > 0).sum(1) > 1)
    other = tuple(np.flatnonzero(a[idx]))
    f, proof, variants = certificate(a, idx, names)
    schemes = {
        "Certified three-fold": f,
        "Original five-fold": d.groupby("linked_group")
        .group_fold.first()
        .loc[a0.index]
        .to_numpy()
        - 1,
    }
    g = a0.index.get_indexer(d.linked_group)
    y = a0.columns.get_indexer(d.context)
    assert min(g) >= 0 and min(y) >= 0
    for cv in [GroupKFold(3), StratifiedGroupKFold(3)]:
        alloc = np.full(N, -1, int)
        for h, (tr, te) in enumerate(cv.split(np.zeros(len(y)), y, g)):
            assert not set(g[tr]) & set(g[te])
            alloc[g[te]] = h
        assert (alloc >= 0).all()
        schemes[type(cv).__name__] = alloc
    designs = []
    levels = []
    assignments = pd.DataFrame(dict(linked_group=a0.index))
    for rule, z in schemes.items():
        assignments[rule] = z
        k = len(set(z))
        u = support_count(a, z)
        pv = numbers(a, z)
        assert independent(pv, other, z[idx]) == u
        allbad = 0
        margin = N
        classbal = []
        for name, cv, c in zip(names, pv, a.T):
            load = np.bincount(z, weights=c, minlength=k)
            classbal.append(np.abs(load / load.sum() - 1 / k).sum() / 2)
            assert lack(cv) <= D - u
            allbad += lack(cv)
            margin = min(margin, sum(cv) - max(cv))
            levels.append(
                dict(
                    rule=rule,
                    label=name,
                    groups=sum(cv),
                    calls=int(c.sum()),
                    carriers=" ".join(map(str, cv)),
                    min_train=sum(cv) - max(cv),
                    failure=lack(cv) / D,
                    lower_union_fraction=lack(cv) / (D - u),
                )
            )
        assert D - u <= allbad
        designs.append(
            dict(
                rule=rule,
                folds=k,
                widths=" ".join(map(str, np.bincount(z))),
                min_train=margin,
                guaranteed_deletions=margin - 1,
                imbalance=np.mean(classbal),
                failure=(D - u) / D,
                union_bound=allbad / D,
                failed_orders=str(D - u),
                denominator=str(D),
            )
        )
    return {
        "designs": pd.DataFrame(designs),
        "labels": pd.DataFrame(levels),
        "assignment": assignments,
        "certificate": pd.DataFrame(proof),
        "variants": pd.DataFrame(variants),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    out = build()
    for name, z in out.items():
        path = T / f"40i_{name}.csv"
        content = z.to_csv(index=False, float_format="%.16g")
        if args.check:
            assert path.read_text() == content, path
        else:
            path.write_text(content)
    print(
        out["designs"]
        .drop(columns=["failed_orders", "denominator"])
        .to_string(index=False)
    )
    print(out["certificate"].to_string(index=False))
    print(out["variants"].drop(columns="failed_orders").to_string(index=False))


if __name__ == "__main__":
    main()
