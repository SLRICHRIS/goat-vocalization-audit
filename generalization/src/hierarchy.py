"""Exact two-level sampling on seven species, their recorded IDs and labels.

Run from the project root. Output files use '40h_' to distinguish the two
hierarchical validation questions from other analyses.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import math
from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import lru_cache, reduce
from itertools import combinations
from operator import or_
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "generalization/tables"
IN = ROOT / "partitions/tables"

SPECIES = (
    "Cow/cattle",
    "Goat",
    "Horse",
    "Pig",
    "Przewalski's horse",
    "Sheep",
    "Wild boar",
)
RULES = (
    "GroupKFold",
    "StratifiedGroupKFold",
    "Shuffled",
    "Repeated",
    "LeaveOneOut",
    "Balance",
    "Types",
    "Optimized",
    "Fixed logistic",
)
S = len(SPECIES)
NAMES = range(S)
ALL = (1 << S) - 1
TRIPLES = tuple(combinations(NAMES, 3))


def mask(z):
    return sum(1 << int(i) for i in z)


def separate(m):
    return tuple(i for i in NAMES if m >> i & 1)


def sources():
    # Rebuild call loads from the recorded labels and check each stored split.
    observed = {s: defaultdict(lambda: [0, 0]) for s in SPECIES}
    seen = set()
    for r in csv.DictReader((ROOT / "extension/tables/species_features.csv").open()):
        if r["kept"] != "True":
            continue
        assert r["file"] not in seen
        seen.add(r["file"])
        observed[r["species"]][int(r["animal_id"])][
            ("Negative", "Positive").index(r["valence"])
        ] += 1
    assert len(seen) == 2592 and sum(map(len, observed.values())) == 167
    data = {s: [p[key] for key in sorted(p)] for s, p in observed.items()}
    names = {s: sorted(p) for s, p in observed.items()}
    layout = defaultdict(lambda: defaultdict(dict))
    with gzip.open(IN / "35_assignments.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            s = r["task"]
            if s not in SPECIES:
                continue
            key = s, r["rule"], int(r["rep"])
            z = layout[key][int(r["outer"]), int(r["repeat"])]
            i = int(r["unit"])
            assert names[s][i] == int(r["animal_id"])
            assert [int(r["class0"]), int(r["class1"])] == data[s][i]
            assert i not in z
            z[i] = int(r["fold"])
    known = {}
    for r in csv.DictReader((IN / "35_nested.csv").open()):
        s = r["task"]
        if s in SPECIES:
            known[s, r["rule"], int(r["rep"])] = int(r["numerator"])
            assert int(r["denominator"]) == len(data[s]) ** len(data[s])
    assert len(known) == 168 and set(layout) == set(known)
    return data, layout, known


def masks(s, rules, rep, data, layout):
    # Each training-class obligation is triggered if its outer test has data.
    tab = data[s]
    total = (1 << len(tab)) - 1
    clauses = set()
    for rule in rules:
        fixed = rule == "Fixed logistic"
        rows = layout[s, "Optimized" if fixed else rule, rep]
        assert len(rows) == (20 if rule == "Repeated" else 4)
        for outer, repeat in sorted(rows):
            ids = rows[outer, repeat]
            assert set(ids) == set(layout[s, "Optimized", rep][outer, 0])
            test = total ^ mask(ids)
            assert test
            for fold in [-1] if fixed else sorted(set(ids.values())):
                for label in range(2):
                    carriers = mask(
                        i for i, z in ids.items() if z != fold and tab[i][label]
                    )
                    assert (carriers & test) == 0 and carriers
                    clauses.add((test, carriers))
    return clauses


def subset_counts(n, clauses):
    """Count feasible active-ID subsets of each size with a decision diagram.

    U bits mark clauses not yet supplied. V, a subset of U, marks those whose
    test is already active. Inactive clauses with no possible future test drop
    out. A violated clause with no possible future supplier prunes the branch.
    """
    clauses = sorted(clauses)
    providers = [
        mask(j for j, (t, c) in enumerate(clauses) if c >> i & 1) for i in range(n)
    ]
    tests = [
        mask(j for j, (t, c) in enumerate(clauses) if t >> i & 1) for i in range(n)
    ]
    order = sorted(range(n), key=lambda i: -providers[i].bit_count())
    providers = [providers[i] for i in order]
    tests = [tests[i] for i in order]
    some_provider = [0] * (n + 1)
    some_test = [0] * (n + 1)
    for i in range(n - 1, -1, -1):
        some_provider[i] = some_provider[i + 1] | providers[i]
        some_test[i] = some_test[i + 1] | tests[i]
    # Pack a generating polynomial as an integer. No coefficient exceeds 2**n.
    base = 1 << (n + 1)
    unrestricted = [(1 + base) ** (n - i) for i in range(n + 1)]

    @lru_cache(200000)
    def visit(i, u, v):
        if v & ~some_provider[i]:
            return 0
        if not u:
            return unrestricted[i]
        u1 = u & ~providers[i]
        v1 = (v | tests[i]) & u1
        off = visit(i + 1, u & (some_test[i + 1] | v), v)
        on = visit(i + 1, u1 & (some_test[i + 1] | v1), v1)
        return off + base * on

    q = visit(0, (1 << len(clauses)) - 1, 0)
    visit.cache_clear()
    poly = [(q >> ((n + 1) * k)) % base for k in range(n + 1)]
    assert poly[0] == 1 and poly[n] == 1
    assert all(w <= math.comb(n, k) for k, w in enumerate(poly))
    return poly


@lru_cache(None)
def onto(n, d):
    # Exactly i specified IDs appear in d ordered draws, including all i IDs.
    return tuple(
        sum((-1) ** (i - j) * math.comb(i, j) * j**d for j in range(i + 1))
        for i in range(n + 1)
    )


def count(poly, d):
    n = len(poly) - 1
    return sum(w * v for w, v in zip(onto(n, d), poly))


def compositions(s, total):
    if s == 1:
        yield (total,)
        return
    for k in range(total + 1):
        for rem in compositions(s - 1, total - k):
            yield (k,) + rem


def mass_summary(factors):
    """Independent species occurrences, with pooled duplicate identities."""
    appearances = [0] * S
    success = 0
    for ks in compositions(S, S):
        w = math.factorial(S) // math.prod(math.factorial(k) for k in ks)
        w *= math.prod(f[k] for f, k in zip(factors, ks))
        success += w
        for j, k in enumerate(ks):
            if k:
                appearances[j] += w
    # Different recurrence over number of occupied slots in a species sequence.
    old = [1] + [0] * S
    for f in factors:
        old = [
            sum(math.comb(j, k) * f[k] * old[j - k] for k in range(j + 1))
            for j in range(S + 1)
        ]
    assert old[S] == success
    return success, appearances


def laws(nums, sizes, D):
    independent = []
    reuse = []
    for row, n in zip(nums, sizes):
        d = n**n
        assert D % d == 0
        independent.append([row[k] * (D // d) ** k for k in range(S + 1)])
        reuse.append([1] + [row[1] * D**k // d for k in range(1, S + 1)])
    fixed = math.prod(p[1] for p in independent)
    redraw, inc = mass_summary(independent)
    reused, _ = mass_summary(reuse)
    return (
        F(fixed, D**S),
        F(redraw, (S * D) ** S),
        F(reused, (S * D) ** S),
        [F(a, redraw) for a in inc],
    )


def exact_row(design, method, law, p):
    return dict(
        design=design,
        method=method,
        law=law,
        numerator=p.numerator,
        denominator=p.denominator,
    )


def exhaustive(s, table, layout):
    """Direct fold-by-fold enumeration, packed as one bit per active subset.

    For each label verify that at least two validation folds contain a carrier.
    Fixed logistic needs just one carrier in the entire training set.
    """
    n = len(table)
    assert n == 15
    active = [0] * n
    sizes = [0] * (n + 1)
    for a in range(1 << n):
        bit = 1 << a
        sizes[a.bit_count()] |= bit
        for j in range(n):
            if a >> j & 1:
                active[j] |= bit

    def any_id(indices):
        return reduce(or_, (active[j] for j in indices), 0)

    passes = {}
    for rule in RULES:
        fixed = rule == "Fixed logistic"
        ok = (1 << (1 << n)) - 1
        for rep in range(3):
            for _, row in layout[s, "Optimized" if fixed else rule, rep].items():
                testing = any_id(j for j in range(n) if j not in row)
                for y in (0, 1):
                    one = two = 0
                    for k in set(row.values()):
                        hit = any_id(
                            j for j, v in row.items() if v == k and table[j][y]
                        )
                        two |= one & hit
                        one |= hit
                    ok &= ~testing | (one if fixed else two)
        passes[rule] = ok
    return passes, sizes


def within(data, layout, known, D):
    sizes = [len(data[s]) for s in SPECIES]
    params = [(r, False) for r in RULES] + [
        (r, True) for r in RULES if r != "Optimized"
    ]
    totals = defaultdict(list)
    singles = defaultdict(list)
    polynomials = []
    for s, n in zip(SPECIES, sizes):
        print("Counting within-species layouts", s, flush=True)
        if n == 15:
            direct, k_masks = exhaustive(s, data[s], layout)
        for r, joint in params:
            rules = [r, "Optimized"] if joint else [r]
            by_rep = [masks(s, rules, rep, data, layout) for rep in range(3)]
            reps = [count(subset_counts(n, q), n) for q in by_rep]
            if not joint and r != "Fixed logistic":
                assert reps == [known[s, r, h] for h in range(3)]
            polys = subset_counts(n, set().union(*by_rep))
            ks = [count(polys, n * k) for k in range(S + 1)]
            assert ks[0] == 1 and ks[1] <= min(reps)
            if n == 15:
                good = direct[r]
                if joint:
                    good &= direct["Optimized"]
                assert [(good & subset).bit_count() for subset in k_masks] == polys
            key = r, joint
            totals[key].append(ks)
            singles[key].append([F(w, n**n) for w in reps])
            for k, v in enumerate(polys):
                polynomials.append(
                    dict(
                        task=s,
                        rule=r,
                        joint=int(joint),
                        animals=n,
                        distinct=k,
                        feasible=v,
                        subsets=math.comb(n, k),
                    )
                )
    within_rows = []
    species_rows = []
    exact = []
    for key in params:
        r, joint = key
        fx, rd, ru, inc = laws(totals[key], sizes, D)
        if joint:
            for i in NAMES:
                for k in range(S + 1):
                    assert totals[key][i][k] <= min(
                        totals[r, False][i][k], totals["Optimized", False][i][k]
                    )
        for name, pr in zip(("fixed", "redraw", "reuse"), (fx, rd, ru)):
            exact.append(exact_row("within_pair" if joint else "within", r, name, pr))
        orig = sum(sum(a) for a in singles[key]) / (3 * S)
        three = sum(F(z[1], n**n) for z, n in zip(totals[key], sizes)) / S
        within_rows.append(
            dict(
                rule=r,
                joint=int(joint),
                single_mean=float(orig),
                three_mean=float(three),
                fixed=float(fx),
                redraw=float(rd),
                reuse=float(ru),
                expected_species_given_pass=float(sum(inc)),
            )
        )
        for i, s in enumerate(SPECIES):
            n = sizes[i]
            p = singles[key][i]
            row = dict(
                task=s,
                rule=r,
                joint=int(joint),
                rep0=float(p[0]),
                rep1=float(p[1]),
                rep2=float(p[2]),
                inclusion=float(1 - F(S - 1, S) ** S),
                inclusion_given_pass=float(inc[i]),
            )
            for k in range(1, S + 1):
                row["copies_" + str(k)] = float(F(totals[key][i][k], n ** (n * k)))
            species_rows.append(row)
    return dict(within=within_rows, species=species_rows, subsets=polynomials), exact


def label_masses(data, D):
    """Count paths to two species support masks. Each occurrence has D paths."""
    per = []
    for a in data.values():
        n = len(a)
        single = [
            sum(bool(row[y]) and not row[1 - y] for row in a) ** n * (D // n**n)
            for y in (0, 1)
        ]
        per.append((*single, D - sum(single)))
    steps = []
    for i, (x, y, z) in enumerate(per):
        steps.extend([((1 << i, 0), x), ((0, 1 << i), y), ((1 << i, 1 << i), z)])
    # Ordered draws. A repeated species can gain a label from a later draw.
    mass = {(0, 0): 1}
    for _ in NAMES:
        nxt = defaultdict(int)
        for (a, b), p in mass.items():
            for (u, v), q in steps:
                if q:
                    nxt[a | u, b | v] += p * q
        mass = nxt
    assert sum(mass.values()) == (S * D) ** S
    # Independent calculation via a joint subset CDF and Mobius inversion.
    cumulative = []
    fixed = {}
    reuse = {}
    ideal = {}
    for m in range(1 << (2 * S)):
        a = m & ALL
        b = m >> S
        k = (a | b).bit_count()
        # Number of paths to a subset of the allowed labels and exactly the
        # allowed labels in one occurrence of each represented species.
        allowed = 0
        exact = 1
        for j, (x, y, z) in enumerate(per):
            code = ((a >> j) & 1) + 2 * ((b >> j) & 1)
            allowed += (0, x, y, D)[code]
            exact *= (D, x, y, z)[code]
        cumulative.append(allowed**S)
        if k == S and exact:
            fixed[a, b] = exact
        if k and exact:
            reuse[a, b] = exact * onto(S, S)[k]
        if k and a == b:
            ideal[a, b] = onto(S, S)[k]
    for j in range(2 * S):
        for m in range(1 << (2 * S)):
            if m >> j & 1:
                cumulative[m] -= cumulative[m ^ (1 << j)]
    assert all(mass.get((m & ALL, m >> S), 0) == p for m, p in enumerate(cumulative))
    assert (
        sum(fixed.values()) == D**S
        and sum(reuse.values()) == (S * D) ** S
        and sum(ideal.values()) == S**S
    )
    return dict(fixed=fixed, redraw=mass, reuse=reuse, species_only=ideal)


def pairings(pool):
    if not pool:
        yield ()
        return
    for j, y in enumerate(pool[1:], 1):
        for rem in pairings(pool[1:j] + pool[j + 1 :]):
            yield ((pool[0], y),) + rem


def systems():
    """Enumerate all systems covering each pair exactly once, no lookup table."""
    available = set(combinations(NAMES, 2))
    pairs = {z: set(combinations(z, 2)) for z in TRIPLES}

    def visit(left, z):
        if not left:
            yield tuple(sorted(z))
        else:
            target = min(left)
            for item, edges in pairs.items():
                if target in edges and edges <= left:
                    yield from visit(left - edges, z + [item])

    ans = sorted(set(visit(available, [])))
    assert len(ans) == 30
    return ans


def exclusions(design):
    return frozenset(mask((h, *ab)) for h in NAMES for ab in design[h])


def imbalance(h, row, counts):
    out = F(0)
    for y in range(2):
        total = sum(c[y] for j, c in enumerate(counts) if j != h)
        for a, b in row:
            out += abs(F(counts[a][y] + counts[b][y], total) - F(1, 3))
    return out / 4


def direct_pairs(choices):
    # Independent training-fold check for all possible carrier and active masks.
    # The masks index subsets of the seven recorded species.
    acceptance = {}
    for u in range(1, ALL + 1):
        for a in range(ALL + 1):
            if a & ~u:
                continue
            for h in NAMES:
                if (u >> h) & 1:
                    remaining = u & ~(1 << h)
                    ok = 0
                    for j, matching in enumerate(choices[h]):
                        if a & remaining and all(
                            a & remaining & ~mask(pair)
                            for pair in matching
                            if mask(pair) & remaining
                        ):
                            ok |= 1 << j
                    acceptance[a, u, h] = ok
    return acceptance


def pooled(data, D):
    masses = label_masses(data, D)
    counts = [tuple(map(sum, zip(*a))) for a in data.values()]
    choices = [list(pairings(tuple(j for j in NAMES if j != h))) for h in NAMES]
    assert all(len(c) == 15 for c in choices)
    fair = {h: min(choices[h], key=lambda z: imbalance(h, z, counts)) for h in NAMES}
    designs = {}
    for i, triples in enumerate(systems(), 1):
        design = {
            h: tuple(sorted(tuple(x for x in t if x != h) for t in triples if h in t))
            for h in NAMES
        }
        assert all(design[h] in choices[h] for h in NAMES)
        assert exclusions(design) == set(map(mask, triples))
        designs[f"Cover{i:02d}"] = design
    designs["Balance"] = fair
    # 15 independent matching choices per outer test. Factor by outer test.
    total = 15**S

    def random_count(key):
        n = 1
        for h in NAMES:
            avoid = [t ^ (1 << h) for t in key if (t >> h) & 1]
            n *= sum(
                all(mask(pair) not in avoid for pair in matching)
                for matching in choices[h]
            )
        return n

    direct = direct_pairs(choices)
    # Verify the triple criterion for each design over every carrier mask.
    for des in designs.values():
        forbidden = exclusions(des)
        indexes = [choices[h].index(des[h]) for h in NAMES]
        for u in range(1, ALL + 1):
            for a in range(ALL + 1):
                if a & ~u:
                    continue
                yes = all((direct[a, u, h] >> indexes[h]) & 1 for h in separate(u))
                assert yes == (a.bit_count() >= 3 and a not in forbidden)
    random_cache = {}
    grouped = {}
    for law, d in masses.items():
        weighted = Counter()
        for (a, b), w in d.items():
            active = a | b
            if min(a.bit_count(), b.bit_count()) < 3:
                continue
            key = frozenset(j for j in (a, b) if j.bit_count() == 3)
            weighted[active.bit_count(), key] += w
            if key not in random_cache:
                random_cache[key] = random_count(key)
            verify = math.prod(
                (direct[a, active, h] & direct[b, active, h]).bit_count()
                if active >> h & 1
                else 15
                for h in NAMES
            )
            assert verify == random_cache[key]
        grouped[law] = weighted

    def score(method, law):
        units = Counter()
        for (k, key), w in grouped[law].items():
            if method == "Independent":
                units[k] += w * random_cache[key]
            elif method == "LeaveOneOut" or not (key & omitted[method]):
                units[k] += w
        return units

    omitted = {n: exclusions(v) for n, v in designs.items()}
    scored = {}
    exact = []
    for name in [*designs, "Independent", "LeaveOneOut"]:
        scored[name] = {}
        for law, w in masses.items():
            p = F(
                sum(score(name, law).values()),
                sum(w.values()) * (total if name == "Independent" else 1),
            )
            scored[name][law] = p
            exact.append(exact_row("pooled", name, law, p))
    # Upper bound for any scheme deleting at least eight distinct triples.
    upper = 1 - F(S + math.comb(S, 2) * onto(S, S)[2] + 8 * onto(S, S)[3], S**S)
    best = max(
        [n for n in designs if n.startswith("Cover")], key=lambda n: scored[n]["redraw"]
    )
    assert scored[best]["redraw"] > upper
    assert all(
        upper < scored[n]["redraw"] <= scored[n]["species_only"]
        for n in designs
        if n.startswith("Cover")
    )
    methods = {
        "Coordinated": "Cover01",
        "Balance": "Balance",
        "Independent": "Independent",
        "LeaveOneOut": "LeaveOneOut",
        "Best retrospective": best,
    }
    summary = []
    occupancy = []
    systems_table = []
    for name, v in designs.items():
        desc = " ".join(
            "".join(map(str, separate(z))) for z in sorted(omitted[name], key=separate)
        )
        obj = sum(imbalance(h, v[h], counts) for h in NAMES) / S
        r = dict(
            design=name, triples=len(omitted[name]), excluded=desc, imbalance=float(obj)
        )
        r.update({f"out_{h}": " ".join(f"{a}{b}" for a, b in v[h]) for h in NAMES})
        r.update({k: float(p) for k, p in scored[name].items()})
        systems_table.append(r)
    for title, name in methods.items():
        p = scored[name]
        stats = dict(
            rule=title,
            design=name,
            triples=len(omitted[name]) if name in designs else "",
            **{k: float(t) for k, t in p.items()},
        )
        stats["redraw_failure"] = float(1 - p["redraw"])
        stats["label_penalty"] = float(p["species_only"] - p["redraw"])
        stats["upper_eight"] = float(upper)
        stats["best_gap"] = float(scored[best]["redraw"] - p["redraw"])
        summary.append(stats)
        parts = score(name, "redraw")
        for k in range(1, S + 1):
            mass = F(math.comb(S, k) * onto(S, S)[k], S**S)
            joint = F(
                parts[k],
                sum(masses["redraw"].values())
                * (total if name == "Independent" else 1),
            )
            assert 0 <= joint <= mass
            occupancy.append(
                dict(
                    rule=title,
                    distinct=k,
                    probability=float(mass),
                    given_count=float(joint / mass),
                    joint_success=float(joint),
                    joint_failure=float(mass - joint),
                )
            )
    return dict(pooled=summary, systems=systems_table, occupancy=occupancy), exact


def output(key, rows, check):
    name = OUT / ("40h_" + key + ".csv" + (".gz" if key == "exact" else ""))
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    data = buf.getvalue().encode("utf8")
    if check:
        if name.suffix == ".gz":
            assert gzip.decompress(name.read_bytes()) == data
        else:
            assert name.read_bytes() == data
    elif name.suffix == ".gz":
        name.write_bytes(gzip.compress(data, mtime=0))
    else:
        name.write_bytes(data)
    print(name.name, len(rows), "verified" if check else "written", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    check = cli.parse_args().check
    if not __debug__:
        raise RuntimeError("Checks require Python assertions.")
    if not check:
        OUT.mkdir(parents=True, exist_ok=True)
    data, layout, known = sources()
    D = math.lcm(*(len(a) ** len(a) for a in data.values()))
    transfer, exact = pooled(data, D)
    for key, rows in transfer.items():
        output(key, rows, check)
    single, extra = within(data, layout, known, D)
    for key, rows in single.items():
        output(key, rows, check)
    output("exact", exact + extra, check)
    print("Verified 168 archived nested counts and the pooled three-pair optimum.")


if __name__ == "__main__":
    main()
