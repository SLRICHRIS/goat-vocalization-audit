"""Exact feasibility ceiling for fully nested, whole-animal cross-validation.

From the repository root run python partitions/src/ceiling.py to write the
table or add --check to recompute and compare it. No predictions are fitted.
"""

import argparse
import csv
import sys
from collections import Counter
from decimal import Decimal, localcontext
from io import StringIO
from itertools import permutations
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "audit/src"))
import selection as s

OUT = Path("partitions/tables/35_ceiling.csv")
NINE = "UK nine"


def carriers(panel):
    """Keep observed labels and whole-ID membership after the A19 screen."""
    _, y, group, _, labels, ids, _ = s.data(s.UK if panel == NINE else panel)
    assert len(labels) == 2
    if panel == NINE:
        assert (ids == 99030).sum() == 1
    active_ids = [i for i, name in enumerate(ids) if panel != NINE or name != 99030]
    observed = [set(y[group == i]) for i in active_ids]
    assert all(observed) and set.union(*observed) == {0, 1}
    counts = tuple(observed.count(kind) for kind in ({0}, {1}, {0, 1}))
    n_calls = sum(int((group == i).sum()) for i in active_ids)
    return observed, counts, labels, n_calls


def occupancy(totals):
    """Count ordered n-draw sequences by numbers of distinct IDs of each type."""
    n = sum(totals)
    state = {(0, 0, 0): 1}
    for step in range(1, n + 1):
        new = Counter()
        for seen, ways in state.items():
            if sum(seen):
                new[seen] += ways * sum(seen)
            for j, size in enumerate(totals):
                if seen[j] < size:
                    more = list(seen)
                    more[j] += 1
                    new[tuple(more)] += ways * (size - seen[j])
        assert sum(new.values()) == n**step
        state = new
    return sum(ways for (a, b, c), ways in state.items() if a + c >= 3 and b + c >= 3)


def exhaustive(observed):
    """Independently check the actual training sets on every nonempty subset."""
    n = len(observed)
    # Inclusion-exclusion counts ordered draws using all k specified IDs.
    weights = [
        sum((-1) ** (k - i) * comb(k, i) * i**n for i in range(k + 1))
        for k in range(n + 1)
    ]
    masks = [
        sum(1 << i for i, labels in enumerate(observed) if j in labels) for j in (0, 1)
    ]
    passed = total = 0
    for subset in range(1, 1 << n):
        active = [1 << i for i in range(n) if subset & (1 << i)]
        # Every active test must leave a trainable outer model. Hold out each
        # remaining animal in turn and check the inner training labels too.
        ok = all((subset ^ test) & m for test in active for m in masks)
        if ok:
            for test, validation in permutations(active, 2):
                train = subset ^ test ^ validation
                if not (train & masks[0] and train & masks[1]):
                    ok = False
                    break
        assert ok == all((subset & m).bit_count() >= 3 for m in masks)
        total += weights[len(active)]
        if ok:
            passed += weights[len(active)]
    assert total == n**n
    return passed


def calculate(panel):
    observed, counts, labels, calls = carriers(panel)
    n = len(observed)
    assert sum(counts) == n
    numerator = occupancy(counts)
    denominator = n**n
    failed = denominator - numerator
    assert 0 <= numerator <= denominator
    if counts[2] == n:
        assert failed == n + comb(n, 2) * (2**n - 2)
    checked = 0
    verification = ""
    if n in (9, 10, 15):
        verification = exhaustive(observed)
        checked = (1 << n) - 1
        assert numerator == verification
    with localcontext() as ctx:
        ctx.prec = 32
        success = Decimal(numerator) / denominator
        failure = Decimal(failed) / denominator
    return {
        "panel": panel,
        "calls": calls,
        "animals": n,
        "label_0": labels[0],
        "label_1": labels[1],
        "only_0": counts[0],
        "only_1": counts[1],
        "paired": counts[2],
        "numerator": numerator,
        "denominator": denominator,
        "failed": failed,
        "probability": str(success),
        "failure_probability": str(failure),
        "subsets_checked": checked,
        "verified_numerator": verification,
    }


def main():
    if not __debug__:
        raise RuntimeError("Enable Python assertions.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rows = [calculate(panel) for panel in s.SPECIES + [s.UK, NINE]]
    assert sum(row["calls"] for row in rows[: len(s.SPECIES)]) == 2592
    assert {r["animals"] for r in rows if r["subsets_checked"]} == {9, 10, 15}
    buf = StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    data = buf.getvalue().encode("utf-8")
    if args.check:
        assert OUT.read_bytes() == data, OUT
    else:
        OUT.write_bytes(data)
    print(
        f"Verified {len(rows)} ceilings and {sum(r['subsets_checked'] for r in rows):,} subsets."
    )


if __name__ == "__main__":
    main()
