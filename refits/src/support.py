"""Exact support of the observed animal bootstrap under fixed and rebuilt folds.

Run from the repository root. No learned quantities are used in the count.
The --check mode also compares to the statuses of completed model runs.
"""

import argparse
import sys
from collections import Counter
from math import comb, prod
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "audit/src"))
import selection as s

T = Path("refits/tables")
N = 256
RARE = "Przewalski's horse"


def mask(ids):
    return sum(1 << int(i) for i in np.unique(ids))


def restrictions(task, rep):
    """Invalid if all sampled IDs are in A, except when they are all in B."""
    _, y, g, _, classes, names, _ = s.data(task)
    outer, folds = s.partition(task, s.SPLIT + rep)
    univ = (1 << len(names)) - 1
    tests = set()
    for f, pair in enumerate(folds):
        test_ids = mask(g[outer == f])
        yg, gg = y[outer != f], g[outer != f]
        for ids in pair.values():
            for k in np.unique(ids):
                for c in range(len(classes)):
                    needed = mask(gg[(ids != k) & (yg == c)])
                    a = univ ^ needed
                    b = a & ~test_ids
                    assert test_ids & needed == 0 and a != b
                    tests.add((a, b))
    return sorted(tests)


def exact(n, rules):
    """Signed intersections of subset indicators. All counts are Python integers."""
    state = {(1 << n) - 1: 1}
    for a, b in sorted(set(rules)):
        # I[X subset z] * I[X subset a] = I[X subset (z & a)].
        # Keep only terms that can contribute for a nonempty sample.
        add = Counter()
        for z, v in state.items():
            u, w = z & a, z & b
            if u != w:
                add[u] -= v
                if w:
                    add[w] += v
        for z, v in add.items():
            total = state.get(z, 0) + v
            if total:
                state[z] = total
            else:
                state.pop(z, None)
    total = sum(v * z.bit_count() ** n for z, v in state.items())
    assert 0 <= total <= n**n
    return total


def direct(task, rep, active):
    """Independent check of support, iterating the original training conditions."""
    _, y, g, _, classes, _, _ = s.data(task)
    outer, folds = s.partition(task, s.SPLIT + rep)

    def any_active(indices):
        return active[:, np.unique(indices)].any(axis=1)

    ok = np.logical_and.reduce([any_active(g[y == c]) for c in range(len(classes))])
    for f, pair in enumerate(folds):
        test = any_active(g[outer == f])
        yg, gg = y[outer != f], g[outer != f]
        for ids in pair.values():
            held = [any_active(gg[ids == k]) for k in range(3)]
            ok[test & (np.sum(held, axis=0) < 2)] = False
            for k, h in enumerate(held):
                for c in range(len(classes)):
                    has_class = any_active(gg[(ids != k) & (yg == c)])
                    ok[test & h & ~has_class] = False
    return ok


def count_orderings(n, k):
    """Number of ordered n-draw sequences using each of k specific IDs."""
    return sum((-1) ** (k - j) * comb(k, j) * j**n for j in range(k + 1))


def exhaust(task):
    """Enumerate nonempty subsets unchanged, then weight by ordered count."""
    _, y, g, _, _, names, _ = s.data(task)
    n = len(names)
    assert n in (10, 15)
    active = (np.arange(1, 1 << n)[:, None] & (1 << np.arange(n)[None, :])) != 0
    counts = active.sum(axis=1)
    if task == s.UK:
        assert all(np.unique(y[g == i]).size == 2 for i in range(n))
        donor = active[:, names == 99030].ravel().astype(int)
        variants = {
            "fixed": direct(task, 0, active),
            "rebuilt": counts >= 3,
            "remove99030": counts - donor >= 3,
        }
    else:
        donor = np.full(len(counts), -1)
        variants = {
            "fixed": np.logical_and.reduce([direct(task, j, active) for j in range(3)])
        }
    rows = []
    for design, ok in variants.items():
        total = 0
        for d in np.unique(donor):
            for k in range(1, n + 1):
                selector = (donor == d) & (counts == k)
                size = int(selector.sum())
                if not size:
                    continue
                passing = int(ok[selector].sum())
                weight = count_orderings(n, k)
                rows.append(
                    dict(
                        task=task,
                        design=design,
                        donor=int(d),
                        active=k,
                        subsets=size,
                        supported_subsets=passing,
                        orderings_per_subset=weight,
                        denominator=size * weight,
                        numerator=passing * weight,
                    )
                )
                total += size * weight
        assert total == n**n
    return rows


def generate_draws(task):
    names = s.data(task)[5]
    n = len(names)
    counts = []
    for j in range(N):
        if task in [s.UK, "Goat"]:
            seed = 270001 + j
        else:
            seed = [310031, s.SPECIES.index(task), j]
        ids = np.random.default_rng(seed).integers(0, n, n)
        counts.append(np.bincount(ids, minlength=n))
    return np.array(counts)


def calculate():
    rows = []
    observations = []
    sub = pd.DataFrame(exhaust(s.UK) + exhaust(RARE))
    for task in s.SPECIES + [s.UK]:
        names = s.data(task)[5]
        n = len(names)
        counts = generate_draws(task)
        active = counts > 0
        bits = active @ (1 << np.arange(n, dtype=np.int64))
        reps = [0] if task == s.UK else [0, 1, 2]
        by_rep = {}
        criteria = []
        for r in reps:
            rules = restrictions(task, r)
            criteria.extend(rules)
            ok = direct(task, r, active)
            also_ok = np.logical_and.reduce(
                [((bits & a) != bits) | ((bits & b) == bits) for a, b in rules]
            )
            assert np.array_equal(ok, also_ok)
            by_rep[r] = ok
        all_ok = np.logical_and.reduce(list(by_rep.values()))
        record = pd.DataFrame(
            dict(
                task=task,
                draw=np.arange(N),
                active=active.sum(axis=1),
                fixed_all=all_ok.astype(int),
            )
        )
        for r in reps:
            record[f"fixed_{r}"] = by_rep[r].astype(int)
        if task == s.UK:
            donor = active[:, names == 99030].ravel()
            record["donor"] = donor.astype(int)
            record["rebuilt"] = (record.active >= 3).astype(int)
            record["remove99030"] = (record.active - record.donor >= 3).astype(int)
            for design in ["fixed", "rebuilt", "remove99030"]:
                flags = record.fixed_all if design == "fixed" else record[design]
                sets = sub[(sub.task == task) & (sub.design == design)]
                for condition, incl in [
                    ("any", np.ones(N, bool)),
                    ("absent", ~donor),
                    ("present", donor),
                ]:
                    use = (
                        sets
                        if condition == "any"
                        else sets[sets.donor == int(condition == "present")]
                    )
                    num, den = int(use.numerator.sum()), int(use.denominator.sum())
                    if condition == "any":
                        assert den == n**n
                        if design == "fixed":
                            assert num == exact(n, criteria)
                        if design == "rebuilt":
                            assert den - num == n + comb(n, 2) * (2**n - 2)
                        if design == "remove99030":
                            # At most two distinct non-donor IDs, donor optional.
                            assert den - num == sum(
                                comb(n - 1, k)
                                * sum(
                                    (-1) ** (k - j) * comb(k, j) * (1 + j) ** n
                                    for j in range(k + 1)
                                )
                                for k in range(3)
                            )
                    rows.append(
                        dict(
                            task=task,
                            design=design,
                            reps="0" if design == "fixed" else "all",
                            condition=condition,
                            numerator=num,
                            denominator=den,
                            supported=int(flags[incl].sum()),
                            attempted=int(incl.sum()),
                        )
                    )
        else:
            for r in [*reps, "all"]:
                rules = criteria if r == "all" else restrictions(task, r)
                flags = all_ok if r == "all" else by_rep[r]
                num = exact(n, rules)
                if task == RARE and r == "all":
                    assert num == sum(sub[sub.task == task].numerator.map(int).tolist())
                rows.append(
                    dict(
                        task=task,
                        design="fixed",
                        reps=str(r),
                        condition="any",
                        numerator=num,
                        denominator=n**n,
                        supported=int(flags.sum()),
                        attempted=N,
                    )
                )
        observations.append(record)

    draws = pd.concat(observations, ignore_index=True).convert_dtypes()
    for r in ["0", "1", "2", "all"]:
        ix = [row for row in rows if row["task"] in s.SPECIES and row["reps"] == r]
        assert len(ix) == 7
        passed = draws[draws.task.isin(s.SPECIES)].groupby("draw")[f"fixed_{r}"].min()
        rows.append(
            dict(
                task="Seven species",
                design="fixed",
                reps=r,
                condition="any",
                numerator=prod(row["numerator"] for row in ix),
                denominator=prod(row["denominator"] for row in ix),
                supported=int(passed.sum()),
                attempted=N,
            )
        )
    for row in rows:
        row["probability"] = row["numerator"] / row["denominator"]
        for k in ["numerator", "denominator"]:
            row[k] = str(row[k])
    return {"exact": pd.DataFrame(rows), "draws": draws, "subsets": sub}


def verify_folds():
    """Verify the three fixed UK file-training cells cited in the proof."""
    _, y, g, _, classes, names, _ = s.data(s.UK)
    outer, folds = s.partition(s.UK, s.SPLIT)
    assert np.all(outer[names[g] == 99030] == 0)
    assert len(names) == 10
    witnesses = []
    for f, pair in enumerate(folds):
        rows = np.flatnonzero(outer != f)
        for k in range(3):
            train = rows[pair["file"] != k]
            sources = names[g[train[classes[y[train]] == "ShortIsolation"]]]
            if set(sources) == {99030}:
                witnesses.append((f, k, len(sources)))
    assert witnesses == [(1, 2, 9), (2, 1, 7), (3, 2, 11)]


def compare_runs(draws, check):
    old = pd.read_csv("audit/tables/27_draws.csv").query("source=='cluster'")
    for task in [s.UK, "Goat"]:
        z = old[old.task == task].sort_values("draw")
        a = draws[draws.task == task].sort_values("draw")
        assert len(z) == N and np.array_equal(z.draw, a.draw)
        assert np.array_equal(z.units, a.active)
        assert np.array_equal(z.status == "ok", a.fixed_0)
    if not check:
        return
    w = pd.read_csv(T / "31_weights.csv.gz", dtype={"animal_id": str})
    q = pd.read_csv(T / "31_fits.csv.gz")
    assert len(q) == (N + 1) * 7 * 3 and not q.duplicated(["task", "draw", "rep"]).any()
    assert (q[q.draw == -1].status == "ok").all()
    for task in s.SPECIES:
        ids = s.data(task)[5].astype(str)
        t = w[w.task == task].sort_values(["draw", "unit"])
        schedule = np.concatenate([np.ones((1, len(ids)), int), generate_draws(task)])
        assert np.array_equal(t.draw, np.repeat(np.arange(-1, N), len(ids)))
        assert np.array_equal(t.unit, np.tile(np.arange(len(ids)), N + 1))
        assert np.array_equal(t.animal_id, np.tile(ids, N + 1))
        assert np.array_equal(t.multiplicity, schedule.ravel())
        for rep in range(3):
            z = q[(q.task == task) & (q.rep == rep) & (q.draw >= 0)].sort_values("draw")
            a = draws[draws.task == task].sort_values("draw")
            assert np.array_equal(z.draw, a.draw)
            assert np.array_equal(z.status == "ok", a[f"fixed_{rep}"]), (task, rep)
    g = pd.read_csv(T / "32_draw_support.csv").sort_values("draw")
    uk = draws[draws.task == s.UK].sort_values("draw")
    assert np.array_equal(g.draw, uk.draw)
    assert np.array_equal(
        g.counts.str.split(expand=True).to_numpy(int), generate_draws(s.UK)
    )
    assert np.array_equal(g.active, uk.active) and np.array_equal(g.donor > 0, uk.donor)
    for a, b in [
        ("old_status", "fixed_0"),
        ("ten_status", "rebuilt"),
        ("nine_status", "remove99030"),
    ]:
        assert np.array_equal(g[a] == "ok", uk[b])


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    verify_folds()
    tables = calculate()
    compare_runs(tables["draws"], args.check)
    for label, frame in tables.items():
        out = T / f"support_{label}.csv"
        text = frame.to_csv(index=False, float_format="%.16g", lineterminator="\n")
        if args.check:
            assert text == out.read_text(encoding="utf8"), out
        else:
            out.write_text(text, encoding="utf8")
    print("Exact support counts and independent enumeration verified.")
    if args.check:
        print("Matched A27, 5,376 Phase 31 attempts and 256 Phase 32 draw records.")


if __name__ == "__main__":
    main()
