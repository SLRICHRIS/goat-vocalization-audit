"""Construct a three-fold binary validation design from observed per-ID label counts."""

from __future__ import annotations

import argparse
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd


def types(counts):
    """0 only first label, 1 only second, 2 both."""
    return (counts[:, 0] > 0).astype(int) + 2 * (counts[:, 1] > 0).astype(int) - 1


def margins(counts, fold):
    k = int(fold.max()) + 1
    return tuple(
        map(
            tuple,
            np.bincount(3 * fold + types(counts), minlength=3 * k)
            .reshape(k, 3)
            .tolist(),
        )
    )


@lru_cache(maxsize=100000)
def numerator(table, draws):
    """Number of ordered resamples with >=2 occupied validation folds per class."""
    a, b, c = zip(*table)
    k = len(a)
    sa, sb = sum(a), sum(b)
    n = sa + sb + sum(c)
    # All animals bear at least one label. Sets of eligible draws for the two
    # bad events intersect on the same fold or on two single-label subsets.
    f0 = sum((sb + x + z) ** draws for x, z in zip(a, c)) - (k - 1) * sb**draws
    f1 = sum((sa + y + z) ** draws for y, z in zip(b, c)) - (k - 1) * sa**draws
    both = sum((x + y + z) ** draws for x, y, z in table)
    both += sum(
        (x + y) ** draws for i, x in enumerate(a) for j, y in enumerate(b) if i != j
    )
    both -= (k - 1) * sum(v**draws for v in a + b)
    count = n**draws - f0 - f1 + both
    assert 0 <= count <= n**draws
    return count


def absent(table, draws):
    for i, row in enumerate(table):
        for j, size in enumerate(row):
            if size:
                updated = list(table)
                row2 = list(row)
                row2[j] -= 1
                updated[i] = tuple(row2)
                yield (i, j), numerator(tuple(updated), draws)


def tables(totals):
    """Enumerate all ordered type tables consistent with the prescribed fold sizes."""
    n = sum(totals)
    widths = [(n + i) // 3 for i in range(3)]

    def pieces(w):
        return [
            (a, b, w - a - b)
            for a in range(min(w, totals[0]) + 1)
            for b in range(min(w - a, totals[1]) + 1)
            if w - a - b <= totals[2] and a < w and b < w
        ]

    for x, y in product(pieces(widths[0]), pieces(widths[1])):
        z = tuple(t - u - v for t, u, v in zip(totals, x, y))
        if min(z) >= 0 and max(z[:2]) < widths[2]:
            yield x, y, z


@lru_cache(maxsize=512)
def optimal(totals):
    # Fold permutations have identical probabilities and conditional minima.
    n = sum(totals)
    pool = sorted({tuple(sorted(t, key=lambda v: (sum(v), v))) for t in tables(totals)})
    if not pool:
        raise ValueError(
            "No balanced 3-fold allocation with both labels per validation fold."
        )
    scores = [numerator(t, n) for t in pool]
    best = max(scores)
    ties = [t for t, v in zip(pool, scores) if v == best]
    minimum = [min(r for _, r in absent(t, n)) for t in ties]
    win = ties[minimum.index(max(minimum))]
    return win, dict(
        patterns=len(pool),
        best_count=best,
        lowest_count=min(scores),
        joint_ties=len(ties),
        optimal_patterns=minimum.count(max(minimum)),
        worst_absent_count=max(minimum),
        denominator=n**n,
        absent_denominator=(n - 1) ** n,
    )


def imbalance(counts, fold):
    k = int(fold.max()) + 1
    loads = np.zeros((k, 2), int)
    np.add.at(loads, fold, counts)
    return (0.25 * np.abs(loads / counts.sum(axis=0) - 1 / k)).sum()


def improve(counts, initial, same_type):
    """Steepest improving two-ID exchange. Strict descent, integer objective."""
    f = initial.copy()
    k = 3
    totals = counts.sum(0)
    w = totals[::-1]
    a, b = np.triu_indices(len(counts), k=1)
    if same_type:
        kinds = types(counts)
        keep = kinds[a] == kinds[b]
        a, b = a[keep], b[keep]

    def score(rows):
        return (np.abs(k * rows - totals) * w).sum(axis=-1)

    loads = np.zeros((3, 2), int)
    np.add.at(loads, f, counts)
    swaps = 0
    while len(a):
        x, y = f[a], f[b]
        diff = counts[b] - counts[a]
        left = loads[x] + diff
        right = loads[y] - diff
        gain = score(loads[x]) + score(loads[y]) - score(left) - score(right)
        ok = (x != y) & (left.min(1) > 0) & (right.min(1) > 0)
        gain[~ok] = 0
        i = gain.argmax()
        if gain[i] <= 0:
            break
        loads[x[i]] = left[i]
        loads[y[i]] = right[i]
        f[a[i]], f[b[i]] = y[i], x[i]
        swaps += 1
    return f, swaps


def design(counts, seed=350000, starts=8):
    counts = np.asarray(counts)
    if (
        counts.ndim != 2
        or counts.shape[1] != 2
        or counts.dtype.kind not in "iu"
        or (counts < 0).any()
        or (counts.sum(1) == 0).any()
    ):
        raise ValueError(
            "Need a two-column matrix of nonnegative integer counts, at least one call per ID."
        )
    if starts < 1 or len(counts) < 3 or (counts > 0).sum(0).min() < 3:
        raise ValueError("Need >=3 animal carriers per label and >=1 start.")
    kinds = types(counts)
    t, meta = optimal(tuple(np.bincount(kinds, minlength=3).tolist()))
    rng = np.random.default_rng(seed)
    initial = []
    for _ in range(starts):
        f = np.empty(len(counts), int)
        for col, alloc in enumerate(zip(*t)):
            f[rng.permutation(np.flatnonzero(kinds == col))] = np.repeat(
                np.arange(3), alloc
            )
        initial.append(f)
    attempts = [improve(counts, f, True) for f in initial]
    opt, swaps = min(attempts, key=lambda z: imbalance(counts, z[0]))
    assert margins(counts, opt) == t
    return opt, initial[0], dict(**meta, swaps=swaps, starts=starts)


def apply_csv(source, destination, seed):
    # One row per real file. Only anonymized ID and class are consumed.
    df = pd.read_csv(source, dtype=str, keep_default_na=False)
    if (
        not {"file", "unit", "label"} <= set(df)
        or df.file.duplicated().any()
        or df.label.nunique() != 2
    ):
        raise ValueError("Expected unique files, units and exactly two labels.")
    for key in ("file", "unit", "label"):
        if df[key].str.strip().eq("").any():
            raise ValueError("Incomplete input.")
    tab = pd.crosstab(df.unit, df.label)
    z, _, m = design(tab.to_numpy(), seed=seed)
    with Path(destination).open("x", encoding="utf8", newline="") as fp:
        pd.DataFrame(dict(unit=tab.index, fold=z)).to_csv(fp, index=False)
    print(
        "Feasibility",
        m["best_count"] / m["denominator"],
        "worst single-ID absence",
        m["worst_absent_count"] / m["absent_denominator"],
        "imbalance",
        imbalance(tab.to_numpy(), z),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=350000)
    args = p.parse_args()
    apply_csv(args.manifest, args.out, args.seed)
