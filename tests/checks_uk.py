"""Independent verification of UK statistics. Run after statistics_goats.py.
Uses recorded F0 ratios, no log differences or threshold lookups.
Reads CSVs only. Reports a supplementary whole-context swap check.
"""

import csv
from collections import defaultdict
from itertools import combinations, permutations, product
from math import comb, factorial, sqrt
from pathlib import Path
from statistics import fmean, median

import numpy as np

OUT = Path("results")
I, F, A = "ShortIsolation", "FoodFrustration", "FoodAnticipation"
PANEL = "f0_hz f0_iqr_hz active_s amp_iqr_db centroid_hz entropy rolloff85_hz praat_hnr_db".split()


def read(name):
    with (OUT / ("UK_" + name + ".csv")).open(newline="") as fp:
        return list(csv.DictReader(fp))


def check(row, **estimates):
    for field, expected in estimates.items():
        actual = float(row[field]) if row[field] else np.nan
        np.testing.assert_allclose(
            actual, expected, rtol=1e-10, atol=1e-10, err_msg=field, equal_nan=True
        )


def cells(records, field):
    table = defaultdict(list)
    for row in records:
        if row[field]:
            table[int(row["animal_id"]), row["context"]].append(float(row[field]))
    return table


def paired(table, left, right):
    values = sorted(
        median(x) - median(table[g, right])
        for (g, c), x in table.items()
        if c == left and (g, right) in table
    )
    n = len(values)
    neg = sum(x < 0 for x in values)
    pos = sum(x > 0 for x in values)
    k = pos + neg
    tail = sum(comb(k, j) for j in range(min(neg, pos) + 1)) / 2**k
    # Coverage of central order-statistic interval under a continuous median.
    lo = hi = np.nan
    coverage = 1.0
    for j in range(n // 2):
        new_coverage = sum(comb(n, i) for i in range(j + 1, n - j)) / 2**n
        if new_coverage >= 0.95:
            lo, hi, coverage = values[j], values[-1 - j], new_coverage
    return dict(
        n=n,
        negative=neg,
        positive=pos,
        tied=n - k,
        median_diff=median(values),
        mean_diff=fmean(values),
        sign_p=min(1.0, 2 * tail),
        low=lo,
        high=hi,
        coverage=coverage,
    )


def holm(p, family):
    # Maximum Bonferroni bound over subsets containing the tested hypothesis.
    return min(1.0, max(q * sum(x >= q for x in family) for q in family if q <= p))


def verify_paired(samples):
    rows = {(r["sample"], r["contrast"], r["feature"]): r for r in read("paired_tests")}
    assert len(rows) == len(samples) * 3 * (len(PANEL) + 1)
    for tag, records in samples.items():
        results = {}
        for l, r in combinations([I, F, A], 2):
            for field in PANEL + ["praat_hz"]:
                x = paired(cells(records, field), l, r)
                check(rows[tag, l + "-" + r, field], **x)
                if field in PANEL:
                    results[l + "-" + r, field] = x["sign_p"]
        for (contrast, field), p in results.items():
            small = [v for (c, f), v in results.items() if c == contrast]
            check(
                rows[tag, contrast, field],
                holm8=holm(p, small),
                holm24=holm(p, list(results.values())),
            )
    print(f"Verified {len(rows)} paired sign tests and both Holm adjustments for the panel.")


def win(x, y):
    # One weight per ordered caller pair. Compare every call of each member.
    return ((x < y) + 0.5 * (x == y)).mean(axis=(-1, -2))


def rank(records, field, omitted=0):
    t = cells(records, field)
    ids = sorted(g for g, c in t if c == I and (g, F) in t and (g, A) in t and g != omitted)
    n = len(ids)
    # Median in semitones expressed in Hz is the geometric mean of the central two.
    refs = []
    for g in ids:
        vals = sorted(t[g, A])
        h = len(vals) // 2
        refs.append(vals[h] if len(vals) % 2 else sqrt(vals[h - 1] * vals[h]))
    refs = np.asarray(refs)
    perm = np.asarray(list(permutations(range(n))))
    mismatch = np.all(perm != np.arange(n), axis=1)
    scores = np.zeros(factorial(n))
    within, pairs = [], {}
    for i, a in enumerate(ids):
        for j, b in enumerate(ids):
            x = np.asarray(t[a, I])[None, :, None]
            y = np.asarray(t[b, F])[None, None, :]
            raw = win(x, y).item()
            if i == j:
                within.append(raw)
                continue
            table = win((x / refs[:, None, None])[:, None], (y / refs[:, None, None])[None])
            scores += table[perm[:, i], perm[:, j]]
            # Independent uniform reference choice within each goat.
            xi = x / np.asarray(t[a, A])[:, None, None]
            yj = y / np.asarray(t[b, A])[:, None, None]
            single = win(xi[:, None], yj[None]).mean()
            pairs[a, b] = dict(
                n_iso=x.size,
                n_frust=y.size,
                raw=raw,
                own=table[i, j],
                own_one_reference_expected=single,
            )
    scores /= len(pairs)
    raw = fmean(p["raw"] for p in pairs.values())
    own = fmean(p["own"] for p in pairs.values())
    upper = np.count_nonzero(scores >= own - 1e-12)
    counts = [sum(len(t[g, c]) for g in ids) for c in (I, F, A)]
    q = np.percentile(scores[mismatch], [2.5, 50.0, 97.5])
    summary = dict(
        n=n,
        pairs=len(pairs),
        isolation_calls=counts[0],
        frustration_calls=counts[1],
        reference_calls=counts[2],
        raw=raw,
        population=raw,
        own=own,
        gain=own - raw,
        own_one_ref_expected=fmean(p["own_one_reference_expected"] for p in pairs.values()),
        same_animal_raw_and_own=fmean(within),
        all_wrong=mismatch.sum(),
        mismatch_q025=q[0],
        mismatch_median=q[1],
        mismatch_q975=q[2],
        all_assignments=scores.size,
        as_good=upper,
        p_upper=upper / scores.size,
    )
    return summary, ids, pairs, scores, mismatch


def context_swaps(data, field, ids, expected, joint=False):
    """Sharp null of exchangeable isolation and frustration blocks per goat.

    Whole blocks include call counts. This is exploratory because acquisition
    and selection differed by context. It is not a null of equal model skill.
    """
    t = cells(data, field)
    refs = {g: 2 ** median(np.log2(t[g, A])) for g in ids}
    flips = np.asarray(list(product((0, 1), repeat=len(ids))))
    scores = np.zeros((len(flips), 2))
    for i, j in permutations(range(len(ids)), 2):
        a, b = ids[i], ids[j]
        for left, right in product((0, 1), repeat=2):
            x = np.array(t[a, (I, F)[left]])[:, None]
            y = np.array(t[b, (F, I)[right]])[None, :]
            mask = (flips[:, i] == left) & (flips[:, j] == right)
            scores[mask] += [win(x, y), win(x / refs[a], y / refs[b])]
    scores /= len(ids) * (len(ids) - 1)
    check(expected, raw=scores[0, 0], own=scores[0, 1])
    import sys

    output = OUT / ("UK_context_swaps_" + field + ("_joint" if joint else "") + ".csv")
    columns = ["swap_" + str(g) for g in ids] + ["raw", "own", "gain"]
    if "--write-swaps" in sys.argv:
        with output.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(columns)
            for pattern, vals in zip(flips, scores):
                writer.writerow([*pattern, *vals, vals[1] - vals[0]])
    else:
        with output.open(newline="") as handle:
            saved = csv.reader(handle)
            assert next(saved) == columns
            actual = np.asarray(list(saved), dtype=float)
        np.testing.assert_allclose(
            actual,
            np.column_stack([flips, scores, scores[:, 1] - scores[:, 0]]),
            rtol=0,
            atol=1e-12,
        )
    stats = np.abs(np.column_stack([scores - 0.5, scores[:, 1] - scores[:, 0]]))
    extreme = np.sum(stats >= stats[0] - 1e-12, axis=0)
    print(
        field,
        "two-sided within-goat context swaps (raw, own, gain):",
        extreme,
        "/",
        len(flips),
        "=",
        extreme / len(flips),
    )


def main():
    d = read("calls")
    assert len(d) == len({r["file"] for r in d}) == 361
    strict = [r for r in d if int(r["pitch_agree_qc"])]
    complete = set.intersection(
        *({r["animal_id"] for r in d if r["context"] == c} for c in (I, F, A))
    )
    overlaps = {
        r[k]
        for r in read("near_duplicates")
        if int(r["contained_flag"])
        for k in ("file_a", "file_b")
    }
    clean = [r for r in d if r["file"] not in overlaps]
    verify_paired(
        {
            "all_paired": d,
            "pitch_strict": strict,
            "omit_overlaps": clean,
            "three_contexts": [r for r in d if r["animal_id"] in complete],
            "without_99030": [r for r in d if r["animal_id"] != "99030"],
        }
    )
    tests = read("reference_tests")
    for r in tests:
        data = strict if r["sample"] == "strict" else d
        field = "praat_hz" if r["sample"] == "praat" else "f0_hz"
        assert r["feature"] == field
        s, ids, pairs, scores, wrong = rank(data, field, int(r["excluded"]))
        check(r, **s)
        assert ids == list(map(int, r["goats"].split()))
        if r["sample"] in ("main", "praat") and r["excluded"] == "0":
            context_swaps(data, field, ids, r)
            suffix = "_praat" if r["sample"] == "praat" else ""
            saved = read("ranking_pairs" + suffix)
            assert len(saved) == len(pairs)
            for row in saved:
                check(row, **pairs[int(row["isolation_goat"]), int(row["frustration_goat"])])
            assignments = read("reference_permutations" + suffix)
            assert len(assignments) == len(scores)
            assert all(
                row["donors"] == " ".join(map(str, p))
                for row, p in zip(assignments, permutations(ids))
            )
            np.testing.assert_allclose(
                [float(a["ranking"]) for a in assignments], scores, atol=1e-12, rtol=0
            )
            np.testing.assert_array_equal([int(a["fully_swapped"]) for a in assignments], wrong)
    print(f"Verified {len(tests)} ranking analyses, all saved ordered pairs and assignments.")
    paired_calls = [r for r in d if r["f0_hz"] and r["praat_hz"]]
    datasets = {
        "both_report": paired_calls,
        "exclude_overlaps": clean,
        "within_one_semitone": [r for r in paired_calls if float(r["pitch_gap_st"]) <= 1],
        "exclude_large_gaps": [r for r in paired_calls if float(r["pitch_gap_st"]) < 10],
        "strict_agreement": strict,
    }
    for label, target, ref in [
        ("ac_targets_praat_refs", "f0_hz", "praat_hz"),
        ("praat_targets_ac_refs", "praat_hz", "f0_hz"),
    ]:
        datasets[label] = [
            dict(r, hybrid=r[ref if r["context"] == A else target]) for r in paired_calls
        ]
    for row in read("tracker_checks"):
        field = row["feature"]
        s, ids, *_ = rank(datasets[row["sample"]], field)
        check(row, **s)
        if row["sample"] == "both_report":
            context_swaps(paired_calls, field, ids, row, joint=True)
        print(
            row["sample"],
            field,
            {k: round(float(s[k]), 6) for k in ("n", "raw", "own", "gain", "as_good", "p_upper")},
        )


if __name__ == "__main__":
    main()
