"""A19 UK partition sensitivity. Run from the repository root."""

import argparse
import sys
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from math import comb, lcm, sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "audit/src"))
import selection as base

T = Path("partitions/tables")
N = 10
ALL = (1 << N) - 1
SEED = 330000
M = 4096
_, Y, G, _, LABELS, IDS, _ = base.data(base.UK)
DONOR = int(np.flatnonzero(IDS == 99030).item())
ABS = ALL ^ (1 << DONOR)
TAG = ["paired", "strict"]
FIELDS = ["zero_absent", "all_nine", "absent", "remove", "any", "present"]
BITS = np.arange(ALL + 1)
HIT = (BITS[:, None] & BITS[None, :]) > 0
OCC = (BITS[:, None] & (1 << np.arange(N))) > 0
SIZE = OCC.sum(axis=1)
NUM = np.bincount(2 * G + Y, minlength=2 * N).reshape(N, 2)
assert (
    np.all(NUM > 0)
    and len(Y) == 232
    and NUM[DONOR, 1] == 146
    and NUM[:, 1].sum() == 166
)
assert LABELS.tolist() == ["FoodFrustration", "ShortIsolation"]


def onto(k):
    """Ordered ten-ID selections using all k specified identities."""
    return sum((-1) ** (k - i) * comb(k, i) * i**N for i in range(k + 1))


def weights():
    n = np.array([onto(k) for k in range(N + 1)], dtype=np.int64)
    absent = (BITS & (1 << DONOR)) == 0
    a = n[SIZE] * absent
    d = a + n[np.minimum(SIZE + 1, N)] * absent
    w = np.array([a, d, n[SIZE], n[SIZE] - a])
    assert list(w.sum(axis=1)) == [9**10, 10**10, 10**10, 10**10 - 9**10]
    assert d[0] == 1  # all draws of 99030 leave an empty sample after deletion
    return w


W = weights()
TOTAL = W.sum(axis=1)


def masks(available, k):
    return tuple(
        sum(1 << i for i in q)
        for q in combinations(np.flatnonzero(OCC[available]).tolist(), k)
    )


@lru_cache(maxsize=None)
def splits(available, sizes):
    """Enumerate unlabeled groups of the requested sizes once."""
    if len(sizes) == 1:
        assert available.bit_count() == sizes[0]
        return ((available,),)
    out = []
    for mask in masks(available, sizes[0]):
        for tail in splits(available ^ mask, sizes[1:]):
            if sizes[0] != sizes[1] or mask < tail[0]:
                out.append((mask, *tail))
    return tuple(out)


def rule_table(outer, dtype):
    """Conditional training probabilities, averaging over grouped and file rules.

    For a fixed set of active training goats, all calls from each label must
    occupy at least two validation folds. For file validation the number of
    positions it can occupy inside a single fold is a binomial coefficient.
    """
    dev = ALL ^ outer
    sizes = (3, 2, 2) if dev.bit_count() == 7 else (3, 3, 2)
    strict = np.array(splits(dev, sizes))
    assert len(strict) == (105 if dev.bit_count() == 7 else 280)
    subset = np.flatnonzero(~HIT[outer])
    # If all active goats fit into one inner group, strict selection fails.
    viable = ~(
        (subset[None, :, None] & strict[:, None, :]) == subset[None, :, None]
    ).any(axis=2)
    both = viable.astype(dtype)
    for ncall in NUM.T:
        totals = OCC @ ncall
        quotas = totals[strict]
        active = totals[subset]
        total = int(totals[dev])
        table = np.zeros((total + 1, total + 1), dtype=dtype)
        for k in np.unique(active):
            if k == 0:
                continue
            den = comb(total, int(k))
            for t in np.unique(quotas):
                # ratios in extended precision using exact integer count inputs
                table[t, k] = dtype(str(comb(int(t), int(k)))) / dtype(str(den))
        pr = 1 - table[quotas[:, :, None], active[None, None, :]].sum(axis=1)
        pr[:, active == 0] = 0
        assert np.min(pr) >= -1e-13 and np.max(pr) <= 1 + 1e-13
        both *= pr.clip(0, 1)
    ix = BITS & dev
    lookup = np.zeros(ALL + 1, dtype=int)
    lookup[subset] = np.arange(len(subset))
    probs = np.stack([both.mean(axis=0), viable.mean(axis=0, dtype=dtype)])
    # An empty outer test is immaterial to the current ID subset.
    probs = probs[:, lookup[ix]]
    probs[:, ~HIT[outer]] = 1
    return probs


def no_viable_set(groups, rules, dtype):
    """Conditional probability that no nonempty union works without the donor.

    Q(K) is the probability that no viable nonempty extension of K exists
    when the constraints on K's own members are waived.
    """
    n = len(groups)
    unions = np.zeros((16, n), dtype=int)
    for k in range(16):
        for j in range(4):
            if k & (1 << j):
                unions[k] |= groups[:, j] & ABS
    # Each of these four groups still has at least one goat.
    assert np.all(unions[-1] == ABS) and (unions[1:] != 0).all()
    out = np.ones((16, n), dtype=dtype)
    for k in reversed(range(15)):
        for sup in range(k + 1, 16):
            if (sup & k) != k:
                continue
            term = out[sup].copy()
            add = sup ^ k
            for f in range(4):
                if add & (1 << f):
                    term *= rules[groups[:, f], unions[sup]]
            out[k] -= term
    assert out.min() > -1e-12 and out.max() < 1 + 1e-12
    return np.clip(out[0], 0, 1)


def analytic(dtype=np.longdouble):
    """Finite integration under the ideal balanced uniform assignment law."""
    outer = np.array(splits(ALL, (3, 3, 2, 2)))
    assert outer.shape == (6300, 4)
    prob = np.empty((2, ALL + 1, ALL + 1), dtype=dtype)
    for held in np.unique(outer):
        prob[:, held, :] = rule_table(int(held), dtype)
    frames = []
    for i, p in enumerate(TAG):
        z = no_viable_set(outer, prob[i], dtype)
        rows = []
        for j in range(0, len(outer), 100):
            block = outer[j : j + 100]
            matrix = np.ones((len(block), ALL + 1), dtype=dtype)
            for f in range(4):
                matrix *= prob[i, block[:, f], :]
            matrix[:, 0] = 0
            assert np.all(matrix[:, ALL] == 1)
            coverage = matrix @ W.T.astype(dtype) / TOTAL
            rows.extend(
                np.column_stack((z[j : j + len(block)], matrix[:, ABS], coverage))
            )
        d = pd.DataFrame(np.array(rows, dtype=float), columns=FIELDS)
        d.insert(0, "outer", [" ".join(map(str, q)) for q in outer])
        d.insert(0, "policy", p)
        assert (d.zero_absent + d.all_nine <= 1 + 1e-12).all()
        assert (
            (
                d["any"]
                - d.absent * (TOTAL[0] / TOTAL[2])
                - d.present * (TOTAL[3] / TOTAL[2])
            ).abs()
            < 1e-12
        ).all()
        frames.append(d)
    assert np.allclose(frames[1].zero_absent, 0) and np.allclose(frames[1].all_nine, 1)
    return pd.concat(frames, ignore_index=True)


def integer_coverage():
    """Check all twelve design means using common denominators and Python integers."""
    held_masks = masks(ALL, 2) + masks(ALL, 3)

    def denom(total):
        return lcm(*(comb(total, j) for j in range(total + 1)))

    # One shared denominator for each local (one development panel) probability.
    local = {}
    scales = {}
    for h in held_masks:
        dev = ALL ^ h
        num = 105 if dev.bit_count() == 7 else 280
        a, b = [denom(int(m)) for m in NUM[OCC[dev]].sum(axis=0)]
        local[h] = (num, a, b)
    scales["paired"] = lcm(*(n * a * b for n, a, b in local.values()))
    scales["strict"] = lcm(105, 280)
    rules = {tag: np.empty((ALL + 1, ALL + 1), dtype=object) for tag in TAG}
    for h in held_masks:
        dev = ALL ^ h
        n, a, b = local[h]
        grouped = np.array(splits(dev, (3, 2, 2) if n == 105 else (3, 3, 2)))
        # Index the active training subsets of this development panel.
        choices = np.flatnonzero(~HIT[h])
        # A whole-goat rule passes if the active animal IDs touch >=2 inner blocks.
        active_groups = HIT[grouped[:, :, None], choices[None, None, :]].sum(axis=1)
        keep = (active_groups >= 2).astype(object)
        strict = keep.sum(axis=0) * (scales["strict"] // n)
        for count, d in zip(NUM.T, (a, b)):
            total = OCC @ count
            size = total[choices]
            quotas = total[grouped]
            entire = int(total[dev])
            # Count placements of the active files which occupy two or more folds.
            coeff = np.empty((entire + 1, entire + 1), dtype=object)
            denom_list = [comb(entire, k) for k in range(entire + 1)]
            for q in np.unique(quotas):
                for k in np.unique(size):
                    coeff[q, k] = comb(int(q), int(k))
            missing = coeff[quotas[:, :, None], size[None, None, :]].sum(axis=1)
            multiplier = np.array([d // denom_list[int(k)] for k in size], dtype=object)
            keep = keep * (d - missing * multiplier)
        paired = keep.sum(axis=0) * (scales["paired"] // (n * a * b))
        lookup = np.zeros(ALL + 1, dtype=int)
        lookup[choices] = np.arange(len(choices))
        for tag, values in [("paired", paired), ("strict", strict)]:
            rules[tag][h] = values[lookup[BITS & dev]]
            rules[tag][h, ~HIT[h]] = scales[tag]
            assert min(values) >= 0 and max(values) <= scales[tag]
    outer = np.array(splits(ALL, (3, 3, 2, 2)))
    active = np.zeros((16, len(outer)), dtype=int)
    for t in range(16):
        active[t] = (
            np.bitwise_or.reduce(
                outer[:, [j for j in range(4) if t & (1 << j)]], axis=1, initial=0
            )
            & ABS
        )
    rows = []
    for tag in TAG:
        scale = scales[tag]
        # Count completions of each forced-active set with no feasible extension.
        out = np.empty((16, len(outer)), dtype=object)
        for t in range(15, -1, -1):
            out[t, :] = scale ** (4 - t.bit_count())
            for v in range(t + 1, 16):
                if t & v != t:
                    continue
                p = out[v].copy()
                for i in range(4):
                    if ((v ^ t) >> i) & 1:
                        p *= rules[tag][outer[:, i], active[v]]
                out[t] -= p
            assert min(out[t]) >= 0 and max(out[t]) <= scale ** (4 - t.bit_count())
        den = scale**4 * len(outer)
        amounts = [int(out[0].sum()), 0, 0, 0, 0, 0]
        wt = W.T.astype(object)
        for j in range(0, len(outer), 40):
            block = outer[j : j + 40]
            prod = rules[tag][block[:, 0], :].copy()
            for k in range(1, 4):
                prod *= rules[tag][block[:, k], :]
            prod[:, 0] = 0
            amounts[1] += int(prod[:, ABS].sum())
            counts = prod.sum(axis=0) @ wt
            for k, z in enumerate(counts):
                amounts[2 + k] += int(z)
        for key, v, weight in zip(FIELDS, amounts, [1, 1, *TOTAL.tolist()]):
            ratio = Fraction(v, den * weight)
            rows.append(
                dict(
                    policy=tag,
                    metric=key,
                    numerator=str(ratio.numerator),
                    denominator=str(ratio.denominator),
                    probability=float(ratio),
                )
            )
    return pd.DataFrame(rows)


def success(ok, policy, seed, order):
    val = W @ ok.astype(np.int64)
    rates = dict(zip(FIELDS[2:], val / TOTAL))
    return dict(
        seed=seed,
        policy=policy,
        outer=order,
        zero_absent=int(val[0] == 0),
        all_nine=int(ok[ABS]),
        **rates,
        **{k + "_ordered": int(v) for k, v in zip(FIELDS[2:], val)},
    )


def one_assignment(seed):
    outer, folds = base.partition(base.UK, seed)
    ok = np.ones((2, ALL + 1), dtype=bool)
    ok[:, 0] = False
    order = []
    for f, d in enumerate(folds):
        dev = outer != f
        held = sum(1 << int(i) for i in np.unique(G[~dev]))
        order.append(held)
        ids = G[dev]
        y = Y[dev]
        assert np.array_equal(
            np.bincount(2 * d["strict"] + y), np.bincount(2 * d["file"] + y)
        )
        assert np.unique(d["strict"]).size == 3 and np.unique(d["file"]).size == 3
        for k in range(3):
            # strict fold labels apply to whole goats who each have both labels
            tr = int(np.bitwise_or.reduce(1 << ids[d["strict"] != k]))
            ok[1] &= ~HIT[held] | HIT[tr]
            for sign in range(2):
                tr = int(np.bitwise_or.reduce(1 << ids[(d["file"] != k) & (y == sign)]))
                ok[0] &= ~HIT[held] | HIT[tr]
    ok[0] &= ok[1]
    assert ok[:, ALL].all() and ok[1, ABS]
    return ok, [success(a, p, seed, " ".join(map(str, order))) for a, p in zip(ok, TAG)]


def direct(seed):
    """Independent literal replay of feasibility criteria for 1,023 subsets."""
    outer, folds = base.partition(base.UK, seed)
    keep = OCC[:, G]
    a = np.ones((2, len(keep)), bool)
    a[:, 0] = False
    for f, d in enumerate(folds):
        test = keep[:, outer == f].any(axis=1)
        used = keep[:, outer != f]
        y = Y[outer != f]
        for i, key in enumerate(["file", "strict"]):
            fold = d[key]
            occupied = np.stack([used[:, fold == k].any(axis=1) for k in range(3)])
            a[i, test & (occupied.sum(axis=0) < 2)] = False
            for k in range(3):
                for sign in (0, 1):
                    train = used[:, (fold != k) & (y == sign)].any(axis=1)
                    a[i, test & occupied[k] & ~train] = False
    a[0] &= a[1]
    return a


def empirical():
    rows = []
    for j in range(M):
        ok, r = one_assignment(SEED + j)
        if j < 4 or j == M - 1:
            assert np.array_equal(ok, direct(SEED + j))
        # Validate the core argument without enumerating the entire resampling
        # space a second time. Remove failed outer tests until stable.
        current = ABS
        outer, folds = base.partition(base.UK, SEED + j)
        while current:
            keep = OCC[current, G]
            drop = 0
            for f, design in enumerate(folds):
                test = (outer == f) & keep
                if not test.any():
                    continue
                needed = keep[outer != f]
                y = Y[outer != f]
                if any(
                    len(np.unique(ids[needed & (y == sign)])) < 2
                    for ids in design.values()
                    for sign in (0, 1)
                ):
                    drop |= int(np.bitwise_or.reduce(1 << G[test]))
            if not drop:
                break
            current &= ~drop
        assert (current == 0) == bool(r[0]["zero_absent"])
        if current:
            assert ok[0, current]
        rows.extend(r)
    original = []
    for j in range(3):
        ok, r = one_assignment(base.SPLIT + j)
        assert np.array_equal(direct(base.SPLIT + j), ok)
        original.extend(r)
    assert original[0]["zero_absent"] == 1 and original[0]["any_ordered"] == 6422185440
    return pd.DataFrame(rows), pd.DataFrame(original)


def summarize(groups, emp):
    rows = []
    for p in TAG:
        d = emp.query("policy==@p")
        assert len(d) == M and d.seed.is_unique
        for key in FIELDS:
            analytic = groups[groups.policy == p][key].mean()
            vector = d[key]
            estimate = vector.mean()
            sd = vector.std()
            se = sd / sqrt(M)
            z = NormalDist().inv_cdf(0.975)
            if key in ["zero_absent", "all_nine"]:
                mid = (estimate + z * z / (2 * M)) / (1 + z * z / M)
                half = (
                    z
                    * sqrt(estimate * (1 - estimate) / M + z * z / (4 * M * M))
                    / (1 + z * z / M)
                )
                lo, hi = max(0, mid - half), min(1, mid + half)
                method = "Wilson"
            else:
                lo, hi = max(0, estimate - z * se), min(1, estimate + z * se)
                method = "MC normal"
            rows.append(
                dict(
                    policy=p,
                    metric=key,
                    analytic=analytic,
                    empirical=estimate,
                    mcse=se,
                    lo=lo,
                    hi=hi,
                    interval=method,
                    n=M,
                    sd=sd,
                    minimum=vector.min(),
                    q025=vector.quantile(0.025),
                    median=vector.median(),
                    q975=vector.quantile(0.975),
                    maximum=vector.max(),
                    flagged=int(vector.sum())
                    if key in ["zero_absent", "all_nine"]
                    else None,
                )
            )
    return pd.DataFrame(rows)


def write_or_check(name, d, check):
    p = T / (
        "33_" + name + ".csv" + (".gz" if name in ["assignments", "groupings"] else "")
    )
    if not check:
        d.to_csv(
            p,
            index=False,
            float_format="%.16g",
            compression={"method": "gzip", "mtime": 0} if p.suffix == ".gz" else None,
        )
    pd.testing.assert_frame_equal(
        pd.read_csv(p),
        d.reset_index(drop=True),
        check_dtype=False,
        rtol=1e-12,
        atol=1e-12,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    g = analytic()
    print(g.groupby("policy")[FIELDS].mean().to_string(), flush=True)
    d, orig = empirical()
    q = summarize(g, d)
    exact = integer_coverage()
    assert q[["policy", "metric"]].equals(exact[["policy", "metric"]])
    np.testing.assert_allclose(q.analytic, exact.probability, atol=2e-13, rtol=0)
    print(
        q[["policy", "metric", "analytic", "empirical", "mcse"]].to_string(index=False),
        flush=True,
    )
    write_or_check("exact", exact, args.check)
    for name, df in [
        ("groupings", g),
        ("assignments", d),
        ("summary", q),
        ("original", orig),
    ]:
        write_or_check(name, df, args.check)
    print("Phase 33 verified.")
