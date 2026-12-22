"""Training contributions and supported factorial contrasts. Run from the project root."""

import argparse
import os
import sys
from itertools import combinations, permutations
from math import factorial
from pathlib import Path

for k in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[k] = "1"
sys.path.insert(0, str(Path("extension/src").resolve()))
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from design import PANEL, components, labels, pairs, source
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

T = Path("advanced/tables")
F = Path("advanced/figures")
T.mkdir(parents=True, exist_ok=True)
F.mkdir(parents=True, exist_ok=True)
A = 99030
N = 32
FACTORS = ["Familiar source", "Nearby numbers", "More recordings", "Class weighting"]


def save(name, rows, z=False):
    d = pd.DataFrame(rows)
    d.to_csv(
        T / f"donor_{name}.csv{'.gz' if z else ''}",
        index=False,
        float_format="%.12g",
        compression={"method": "gzip", "mtime": 0} if z else None,
    )
    return d


def load(name, z=False):
    return pd.read_csv(T / f"donor_{name}.csv{'.gz' if z else ''}")


def italian_data():
    d = source()
    m = (
        pd.read_csv("followup/tables/metadata_inputs.csv")
        .query('country=="IT"')
        .reset_index(drop=True)
    )
    assert np.array_equal(d.file.map(lambda x: Path(x).name), m.basename)
    d["token"] = m.token_rank.to_numpy(int)
    assert d.groupby("token").context.nunique().max() == 1
    relevant = d.groupby("token").group.transform("nunique").eq(1) & d.groupby(
        "group"
    ).context.transform("nunique").eq(1)
    test = d.split.eq("testing")
    cc = components(d)
    known = np.isin(cc, cc[test])
    clean = d[relevant & ~test & ~known]
    te = d[relevant & test]
    test_ix = te.groupby("token").groups
    train_ix = clean.groupby("token").groups
    assert clean.groupby("group").token.nunique().max() == 1
    a, b, run = pairs(d)
    touch = {}
    for i, j in zip(a[run >= 0.25], b[run >= 0.25]):
        if test[i] == test[j] or d.group[i] != d.group[j]:
            continue
        if test[i]:
            i, j = j, i
        touch.setdefault(i, set()).add(j)
    donor = {
        token: [i for i in v if i in touch]
        for token, v in d[relevant & ~test].groupby("token").groups.items()
    }
    return d, train_ix, test_ix, donor, touch


def factorial_run():
    d, g, h, donor, touch = italian_data()
    rng = np.random.default_rng(29267)
    x = d[PANEL].to_numpy()
    y = labels(d)
    pred = []
    plans = []
    token = np.array(sorted(g))
    ctx = np.array([y[g[k][0]] for k in token])
    assert len(np.unique(ctx)) == 8
    shuf = {k: rng.permutation(g[k]) for k in token}
    candidates = sorted(set(g) & set(h))
    print(len(candidates), "Italian sources", flush=True)
    for it, k in enumerate(candidates):
        if it % 50 == 0:
            print("Source", it, flush=True)
        te = h[k].to_numpy()
        true = y[te[0]]
        assert np.all(y[te] == true)
        order = token[(ctx == true) & (token != k)]
        order = order[np.lexsort((order, abs(order - k)))]
        near = order[:3]
        far = rng.choice(order[len(order) // 2 :], 4, replace=False)
        assert min(abs(far - k)) > max(abs(near - k))
        optional = {k, *near, *far}
        other = [q for q in token if q not in optional]
        volume = [
            np.array([shuf[q][0] for q in other]),
            np.concatenate([shuf[q] for q in other]),
        ]
        candidate = np.array(
            [shuf[k][0]] + [shuf[q][0] for q in near] + [shuf[q][0] for q in far]
        )
        excerpt = int(rng.choice(donor[k])) if donor[k] else -1
        match = np.array([j in touch.get(excerpt, set()) for j in te])
        assert match.any() == (excerpt >= 0)
        plans.append(
            {
                "token": k,
                "context": d.context[te[0]],
                "test_files": len(te),
                "own": candidate[0],
                "near": " ".join(map(str, candidate[1:4])),
                "far": " ".join(map(str, candidate[4:])),
                "shared": excerpt,
                "near_rank": np.mean(abs(near - k)),
                "far_rank": np.mean(abs(far[1:] - k)),
                "n_small": len(volume[0]) + 4,
                "n_large": len(volume[1]) + 4,
            }
        )
        basis = {}
        for cell in range(24 if excerpt >= 0 else 16):
            if cell >= 16:
                mask = (cell - 16) * 2 + 1
            else:
                mask = cell
            focus = (
                excerpt if cell >= 16 else candidate[0] if mask & 1 else candidate[4]
            )
            nearby = candidate[1:4] if mask & 2 else candidate[5:8]
            train = np.r_[volume[int(bool(mask & 4))], focus, nearby]
            assert (
                len(train) == len(np.unique(train))
                and not np.intersect1d(train, te).size
            )
            yy = y[train]
            assert np.all(yy[-4:] == true)
            scaler = StandardScaler()
            z = scaler.fit_transform(x[train])
            target = scaler.transform(x[te])
            weights = np.bincount(yy)
            if cell in [0, 4]:
                basis[mask & 4] = weights
            assert np.array_equal(weights, basis[mask & 4])
            calc = LogisticRegression(
                max_iter=700, class_weight="balanced" if mask & 8 else None, C=1
            )
            calc.fit(z, yy)
            assert calc.n_iter_.max() < 700
            p = calc.predict_proba(target)
            for i, j in enumerate(te):
                pred.append(
                    (k, j, cell, true, p[i].argmax(), p[i, true], int(match[i]))
                )
    save("factor_plan", plans)
    save(
        "factor_predictions",
        pd.DataFrame(
            pred,
            columns=["token", "row", "cell", "truth", "pred", "probability", "matched"],
        ),
        True,
    )
    summarize_factors()


def shapley(x):
    all_values = []
    for i in range(4):
        allocation = np.zeros(len(x))
        for mask in range(16):
            if mask & (1 << i):
                continue
            k = mask.bit_count()
            allocation += (
                factorial(k)
                * factorial(3 - k)
                / 24
                * (x[:, mask | (1 << i)] - x[:, mask])
            )
        all_values.append(allocation)
    phi = np.column_stack(all_values)
    assert np.allclose(phi.sum(1), x[:, 15] - x[:, 0])
    return phi


def summarize_factors(check=False):
    p = load("factor_predictions", True)
    p["accuracy"] = (p.pred == p.truth).astype(float)
    z = load("factor_plan").set_index("token")
    assert np.all(z.far_rank > z.near_rank)
    assert p.groupby("token").row.nunique().sum() == z.test_files.sum()
    assert np.array_equal(
        p.groupby("token").cell.nunique(), np.where(z.shared >= 0, 24, 16)
    )
    assert p.probability.between(0, 1).all()
    assert p.duplicated(["token", "row", "cell"]).sum() == 0
    dist = []
    records = []
    rng = np.random.default_rng(9325)
    for metric in ["probability", "accuracy"]:
        v = p.groupby(["token", "cell"])[metric].mean().unstack()
        x = v.values[:, :16]
        assert np.isfinite(x).all()
        phi = shapley(x)
        s = pd.DataFrame(phi, columns=FACTORS, index=v.index)
        s["strict"] = x[:, 0]
        s["joint"] = x[:, 15]
        s["net"] = x[:, 15] - x[:, 0]
        for i, j in combinations(range(4), 2):
            rest = [k for k in range(16) if not k & (1 << i | 1 << j)]
            s[f"interaction_{i}_{j}"] = np.mean(
                [
                    x[:, k + (1 << i) + (1 << j)]
                    - x[:, k + (1 << i)]
                    - x[:, k + (1 << j)]
                    + x[:, k]
                    for k in rest
                ],
                axis=0,
            )
        b = p[p.matched == 1].groupby(["token", "cell"])[metric].mean().unstack()
        for data, name in [(v, "direct_group"), (b, "direct_matched")]:
            delta = data.iloc[:, 16:24].to_numpy() - data.iloc[:, 1:16:2].to_numpy()
            s[name] = pd.Series(delta.mean(axis=1), index=data.index)
        assert s.direct_group.notna().sum() == (z.shared >= 0).sum()
        for key, series in s.items():
            a = series.dropna().to_numpy()
            draws = np.array(
                [
                    rng.choice(a, (250, len(a)), replace=True).mean(axis=1)
                    for _ in range(40)
                ]
            ).ravel()
            lo, hi = np.quantile(draws, [0.025, 0.975])
            dist.append(
                {
                    "metric": metric,
                    "effect": key,
                    "n_groups": len(a),
                    "mean": a.mean(),
                    "lo": lo,
                    "hi": hi,
                }
            )
        s["context"] = z.context
        s["metric"] = metric
        records.append(s.reset_index())
    for a, name in [
        (pd.concat(records, ignore_index=True), "allocations"),
        (pd.DataFrame(dist), "factor_effects"),
    ]:
        if check:
            pd.testing.assert_frame_equal(
                a, load(name), check_dtype=False, atol=1e-9, rtol=0
            )
        else:
            save(name, a)


def paired_data():
    d = source("UK")
    d = d[d.context.ne("FoodAnticipation")].copy()
    d["y"] = labels(d, True)
    d = d[d.groupby("animal_id").y.transform("nunique").eq(2)].reset_index(drop=True)
    assert len(d) == 232 and d.animal_id.nunique() == 10
    assert d.query("animal_id == 99030").y.sum() == 146
    return d


class Cohort:
    def __init__(self, d):
        self.x = d[PANEL].to_numpy()
        self.g = d.animal_id.to_numpy(int)
        self.y = d.y.to_numpy(int)
        self.ids = np.unique(self.g)
        self.rows = {a: np.flatnonzero(self.g == a) for a in self.ids}
        self.blocks = {
            a: [u[self.y[u] == j] for j in [0, 1]] for a, u in self.rows.items()
        }
        assert all(min(map(len, b)) > 0 for b in self.blocks.values())
        self.cell = 2 * np.unique(self.g, return_inverse=True)[1] + self.y

    def scores(self, tr, h, multi=None):
        xt = self.x[tr]
        yt = self.y[tr]
        ix = self.cell[tr]
        assert not (self.g[tr] == h).any()
        assert len(np.unique(tr)) == len(tr)
        w = 1 / np.bincount(ix)[ix]
        if multi is not None:
            r = np.array([multi[i] for i in self.g[tr]])
            w *= r
            size = r.sum()
        else:
            size = len(tr)
        w *= size / w.sum()
        # Population standard deviation with the same training weights as the model.
        mu = w @ xt / w.sum()
        sd = np.sqrt((w @ ((xt - mu) ** 2)) / w.sum())
        sd[sd == 0] = 1
        lr = LogisticRegression(C=1, tol=1e-7, max_iter=500)
        lr.fit((xt - mu) / sd, yt, sample_weight=w)
        assert lr.n_iter_.max() < 1000
        te = self.rows[h]
        z = lr.decision_function((self.x[te] - mu) / sd)
        pred = (z > 0).astype(int)
        return sum(np.mean(pred[self.y[te] == j] == j) / 2 for j in [0, 1])

    def enough(self, ids, q):
        return len(ids) > 0 and all(
            sum(len(self.blocks[a][j]) - 1 for a in ids) >= q for j in [0, 1]
        )

    def subset(self, donor, q, rng):
        return np.concatenate([rng.permutation(v)[:q] for v in self.blocks[donor]])

    def exchange(self, ids, donor, q, h, rng, multi=None, restored=None):
        tr = np.concatenate([self.rows[a] for a in ids])
        extras = np.concatenate(
            [rng.permutation(v)[1:] for a in ids for v in self.blocks[a]]
        )
        held = np.concatenate(
            [rng.permutation(extras[self.y[extras] == j])[:q] for j in [0, 1]]
        )
        add = self.subset(donor, q, rng)
        shared = tr[~np.isin(tr, held)]
        ex = np.r_[shared, add]
        assert len(held) == len(add) == 2 * q and np.array_equal(
            np.bincount(self.y[tr]), np.bincount(self.y[ex])
        )
        assert len(np.unique(self.g[shared])) == len(ids)
        assert len(np.unique(self.cell[shared])) == 2 * len(ids)
        if restored is None:
            restored = self.scores(tr, h, multi)
        return (
            self.scores(shared, h, multi),
            restored,
            self.scores(ex, h, multi),
            held,
            add,
        )


def key(a):
    return " ".join(str(k) for k in a)


def trial_rows(d, kind, donor, quotas, seed):
    c = Cohort(d)
    ids = list(c.ids[c.ids != donor])
    rng = np.random.default_rng(seed)
    rows = []
    for h in ids:
        pool = [i for i in ids if i != h]
        restored = c.scores(np.concatenate([c.rows[i] for i in pool]), h)
        for q in quotas:
            if not c.enough(pool, q) or min(map(len, c.blocks[donor])) < q:
                continue
            for r in range(N):
                base, old, new, leave, add = c.exchange(
                    pool, donor, q, h, rng, restored=restored
                )
                rows.append(
                    {
                        "task": kind,
                        "donor": donor,
                        "test": h,
                        "quota": q,
                        "selection": r,
                        "base": base,
                        "restore": old,
                        "introduce": new,
                        "removed": key(leave),
                        "added": key(add),
                    }
                )
    return rows


def pooled(q):
    t = (
        q.groupby(["task", "donor", "quota", "test"])[["base", "restore", "introduce"]]
        .mean()
        .reset_index()
    )
    t["gain_restore"] = t.restore - t.base
    t["gain_introduce"] = t.introduce - t.base
    t["contrast"] = t.introduce - t.restore
    return t


def boot(c):
    ids = c.ids[c.ids != A]
    out = []
    for r in range(500):
        rng = np.random.default_rng(49326 + r)
        m = rng.multinomial(9, np.ones(9) / 9)
        weights = {**dict(zip(ids, m)), A: 1}
        active = list(ids[m > 0])
        row = {
            "draw": r,
            "counts": key(m),
            "active": len(active),
            "eligible": False,
            "base": np.nan,
            "restore": np.nan,
            "introduce": np.nan,
            "contrast": np.nan,
        }
        if all(c.enough([j for j in active if j != h], 2) for h in active):
            a = []
            for h in active:
                subset = [j for j in active if j != h]
                a.append(c.exchange(subset, A, 2, h, rng, weights)[:3])
            base, old, new = np.average(a, axis=0, weights=m[m > 0])
            row.update(
                eligible=True, base=base, restore=old, introduce=new, contrast=new - old
            )
        out.append(row)
    z = save("refits", out)
    print(
        "Bootstrap",
        int(z.eligible.sum()),
        z.contrast.quantile([0.025, 0.5, 0.975]).to_list(),
        flush=True,
    )


def alternatives(c):
    rng = np.random.default_rng(11395)
    out = []
    for b in c.ids:
        if b == A or min(map(len, c.blocks[b])) < 2:
            continue
        for h in c.ids:
            if h in [b, A]:
                continue
            train = np.flatnonzero(~np.isin(c.g, [b, A, h]))
            raw = c.scores(train, h)
            for trial in range(N):
                a1, a2 = c.subset(A, 2, rng), c.subset(b, 2, rng)
                s1 = c.scores(np.r_[train, a1], h)
                s2 = c.scores(np.r_[train, a2], h)
                out.append(
                    {
                        "alternative": b,
                        "test": h,
                        "selection": trial,
                        "base": raw,
                        "focal": s1,
                        "other": s2,
                        "contrast": s1 - s2,
                        "add_focal": key(a1),
                        "add_alternative": key(a2),
                    }
                )
    z = save("alternatives", out)
    print(z.groupby("alternative").contrast.mean(), flush=True)


def leave(c):
    rows = []
    for k in [0, 1, 2]:
        for gone in combinations(c.ids, k):
            keep = [i for i in c.ids if i not in gone]
            for h in keep:
                tr = np.flatnonzero(np.isin(c.g, [i for i in keep if i != h]))
                rows.append(
                    {
                        "n_omitted": k,
                        "omissions": key(gone) or "all_kept",
                        "test": h,
                        "n_calls": len(tr),
                        "balanced_accuracy": c.scores(tr, h),
                    }
                )
    z = save("leave_two", rows)
    return z


def species_sets():
    raw = pd.read_csv("extension/tables/species_features.csv").query("kept")
    assert len(raw) == 2592
    for s, u in raw.groupby("species"):
        q = (
            u[u.groupby("animal_id").valence.transform("nunique").eq(2)]
            .copy()
            .reset_index(drop=True)
        )
        q["y"] = q.valence.eq("Positive").astype(int)
        chosen = q.groupby("animal_id").size().idxmax()
        yield s, q, chosen


def donor_run():
    d = paired_data()
    c = Cohort(d)
    leave(c)
    z = save("uk_trials", trial_rows(d, "UK", A, [1, 2, 4, 6], 95027), True)
    t = save("uk_scores", pooled(z))
    print(
        t.groupby("quota")[["base", "restore", "introduce", "contrast"]].mean(),
        flush=True,
    )
    boot(c)
    alternatives(c)
    rows = []
    for j, (s, q, h) in enumerate(species_sets()):
        rows.extend(trial_rows(q, s, h, [2], 71538 + j))
        print(s, flush=True)
    u = save("species_trials", rows, True)
    z = save("species_scores", pooled(u))
    print(z.groupby("task").contrast.agg(["size", "mean"]), flush=True)


def verify():
    d = paired_data()
    c = Cohort(d)
    raw = load("uk_trials", True)
    assert len(raw) == 9 * 4 * N
    uk = load("uk_scores")
    pd.testing.assert_frame_equal(pooled(raw), uk, check_dtype=False, atol=1e-9, rtol=0)
    assert np.array_equal(np.unique(raw.quota), [1, 2, 4, 6])
    for q in raw.itertuples():
        gone = np.fromstring(q.removed, sep=" ", dtype=int)
        add = np.fromstring(q.added, sep=" ", dtype=int)
        for ix in [gone, add]:
            assert len(set(ix)) == q.quota * 2 and np.all(
                np.bincount(c.y[ix]) == q.quota
            )
        assert np.all(c.g[add] == A) and not np.isin(c.g[gone], [A, q.test]).any()
        if q.selection == 0 and q.quota == 2:
            tr = np.flatnonzero(~np.isin(c.g, [A, q.test]))
            base = tr[~np.isin(tr, gone)]
            assert len(np.unique(c.cell[base])) == 16
            np.testing.assert_allclose(
                [
                    c.scores(base, q.test),
                    c.scores(tr, q.test),
                    c.scores(np.r_[base, add], q.test),
                ],
                [q.base, q.restore, q.introduce],
                atol=1e-9,
            )
    prior = pd.read_csv("followup/tables/individual_by_goat.csv").query(
        "cohort=='paired' and model=='fixed'"
    )
    old = pd.read_csv("followup/tables/individual_sensitivity.csv")
    l = load("leave_two")
    assert len(l) == 10 + 90 + 45 * 8
    np.testing.assert_allclose(
        l[l.n_omitted == 0].balanced_accuracy,
        prior.sort_values("animal_id").balanced_accuracy,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        l[l.n_omitted == 1].groupby("omissions").balanced_accuracy.mean(),
        old[old.omit != "restrict_min_3"].sort_values("omit").balanced_accuracy,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        uk.restore.mean(), old[old.omit == "99030"].balanced_accuracy.iloc[0], atol=1e-9
    )
    b = load("refits")
    assert len(b) == 500 and np.array_equal(b.eligible, b.contrast.notna())
    assert np.allclose(
        b[b.eligible].contrast, b[b.eligible].introduce - b[b.eligible].restore
    )
    for q in b.itertuples():
        counts = np.fromstring(q.counts, dtype=int, sep=" ")
        active = c.ids[c.ids != A][counts > 0]
        assert counts.sum() == 9 and q.active == len(active)
        assert q.eligible == all(
            c.enough([i for i in active if i != h], 2) for h in active
        )
    alt = load("alternatives")
    assert alt.alternative.nunique() == 5 and len(alt) == 5 * 8 * N
    for q in alt.itertuples():
        assert q.test not in [A, q.alternative]
        for s, g in [(q.add_focal, A), (q.add_alternative, q.alternative)]:
            ix = np.fromstring(s, dtype=int, sep=" ")
            assert (
                len(set(ix)) == 4
                and np.all(c.g[ix] == g)
                and np.all(np.bincount(c.y[ix]) == 2)
            )
    spec = load("species_trials", True)
    pd.testing.assert_frame_equal(
        pooled(spec), load("species_scores"), check_dtype=False, atol=1e-9, rtol=0
    )
    for s, v, donor in species_sets():
        h = Cohort(v)
        w = spec[spec.task == s]
        assert len(w) == (len(h.ids) - 1) * N and w.donor.eq(donor).all()
        for q in w.itertuples():
            rem = np.fromstring(q.removed, sep=" ", dtype=int)
            add = np.fromstring(q.added, sep=" ", dtype=int)
            assert not np.isin(h.g[rem], [q.test, donor]).any() and np.all(
                h.g[add] == donor
            )
            assert len(set(rem)) == len(set(add)) == 4
            assert np.all(np.bincount(h.y[rem]) == 2) and np.all(
                np.bincount(h.y[add]) == 2
            )
    it, train, test, shared, matched = italian_data()
    p = load("factor_plan")
    o = load("factor_predictions", True)
    assert set(p.token) == set(train) & set(test) and p.token.is_unique
    assert np.array_equal(o.truth, labels(it)[o.row]) and np.array_equal(
        o.token, it.token.to_numpy()[o.row]
    )
    assert it.split.iloc[o.row].eq("testing").all()
    assert o.groupby(["token", "row", "cell"]).size().eq(1).all()
    for row in p.itertuples():
        k = row.token
        near = np.fromstring(row.near, sep=" ", dtype=int)
        far = np.fromstring(row.far, sep=" ", dtype=int)
        train_rows = np.r_[row.own, near, far]
        assert row.own in train[k]
        keys = it.token.to_numpy()[train_rows]
        assert len(set(keys)) == 8 and it.context.iloc[train_rows].eq(row.context).all()
        assert all(i in train[g] for i, g in zip(train_rows, keys))
        assert min(abs(keys[4:] - k)) > max(abs(keys[1:4] - k))
        assert (
            row.n_small == len(train) - 4
            and row.n_large
            == sum(len(group) for j, group in train.items() if j not in set(keys)) + 4
        )
        q = o[o.token == k]
        assert set(q.row) == set(test[k])
        assert np.array_equal(
            np.unique(q.cell), np.arange(24 if row.shared >= 0 else 16)
        )
        if row.shared >= 0:
            assert (
                row.shared in shared[k]
                and set(q.row[q.matched == 1]) == matched[row.shared]
            )
    # Independently check the subset formula by enumerating all 24 entry orders.
    estimates = load("allocations")
    assert len(p) == 436 and p.test_files.sum() == 760 and (p.shared >= 0).sum() == 100
    o["accuracy"] = o.pred.eq(o.truth).astype(float)
    for metric in ["probability", "accuracy"]:
        targets = o[o.cell < 16].groupby(["token", "cell"])[metric].mean().unstack()
        place = np.zeros((len(targets), 4))
        for path in permutations(range(4)):
            arm = 0
            for j in path:
                place[:, j] += (targets[arm + (1 << j)] - targets[arm]).to_numpy() / 24
                arm += 1 << j
        check = (
            estimates[estimates.metric == metric]
            .set_index("token")
            .loc[targets.index, FACTORS]
        )
        np.testing.assert_allclose(check, place, rtol=0, atol=1e-9)
    summarize_factors(True)
    print(
        "Verified matched quota exchanges, training-domain restrictions, UK refits and omissions, seven-species arms, Italian support and Shapley sums."
    )


NAVY = "#112F47"
TEAL = "#007565"
BLUE = "#315BA6"
RUST = "#B44722"
SLATE = "#466373"
GRID = "#DAE5EB"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": NAVY,
        "axes.labelcolor": NAVY,
        "axes.titlecolor": NAVY,
        "xtick.color": SLATE,
        "ytick.color": NAVY,
        "axes.spines.left": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": GRID,
        "axes.axisbelow": True,
        "xtick.major.size": 3,
        "ytick.major.size": 0,
        "pdf.fonttype": 42,
    }
)


def page(title, sub, foot):
    f = plt.figure(figsize=(11.25, 5.5))
    for x, y, text, size, color, weight in [
        (0.036, 0.912, title, 17, NAVY, "bold"),
        (0.036, 0.846, sub, 10.5, SLATE, "normal"),
        (0.036, 0.045, foot, 9.1, SLATE, "normal"),
    ]:
        t = f.text(x, y, text, fontsize=size, color=color, weight=weight)
        if t.get_window_extent().width > f.bbox.width * 0.93:
            t.set_fontsize(size * f.bbox.width * 0.93 / t.get_window_extent().width)
    return f


def panel(f, x, w, title, horiz=True, h=0.53, b=0.19):
    a = f.add_axes([x, b, w, h])
    a.set_title(title, fontsize=11, loc="left", weight="bold", pad=10)
    a.grid(axis="x" if horiz else "y", color=GRID, lw=0.75)
    return a


def chart(f, stem):
    f.savefig(F / (stem + ".pdf"), metadata={"CreationDate": None})
    f.savefig(F / (stem + ".png"), dpi=170)
    plt.close(f)


def donor_plots():
    t = load("uk_scores")
    m = t.groupby("quota").mean(numeric_only=True)
    q = t[t.quota == 2].sort_values("test")
    f = page(
        "What changes when a different goat supplies four calls?",
        "The same nine UK goats are tested one at a time. Each comparison uses equal counts of isolation and frustration calls in the exchanged quota.",
        "Each point averages 32 selections of observed recordings. A new donor also adds one caller to training. The recipients and test calls stay fixed.",
    )
    a = panel(f, 0.077, 0.371, "Balanced accuracy by training choice", False)
    for key, caption, col, shape in [
        ("introduce", "Add from goat 99030", TEAL, "o"),
        ("restore", "Restore the withheld calls", BLUE, "s"),
        ("base", "Reduced training set", SLATE, "^"),
    ]:
        a.plot(
            m.index,
            100 * m[key],
            color=col,
            label=caption,
            marker=shape,
            lw=1.8,
            ls="--" if key == "base" else "-",
        )
    a.set_xlim(0.7, 6.3)
    a.set_ylim(56, 71)
    a.set_xticks(m.index)
    a.set_ylabel("Balanced accuracy (%)")
    a.set_xlabel("Exchanged calls per context")
    a.legend(loc="upper left", frameon=False, fontsize=9.4)
    b = panel(f, 0.568, 0.378, "Two calls per context, by test goat")
    b.axvline(0, c=SLATE, lw=1)
    y = np.arange(len(q))
    b.barh(y, q.contrast * 100, color=np.where(q.contrast >= 0, TEAL, RUST), height=0.6)
    b.set_yticks(y, q.test.astype(str))
    b.invert_yaxis()
    b.set_xlim(-8, 31)
    b.set_xlabel("Add from 99030 minus restore (points)")
    for j, val in enumerate(q.contrast):
        b.text(
            val * 100 + (0.6 if val >= 0 else -0.6),
            j,
            f"{val * 100:+.1f}",
            va="center",
            ha="left" if val >= 0 else "right",
            size=9,
        )
    chart(f, "11_donor_quota")
    boot = load("refits")
    valid = boot.contrast.dropna() * 100
    q = (
        load("alternatives")
        .groupby(["alternative", "test"])
        .mean(numeric_only=True)
        .reset_index()
    )
    f = page(
        "What happens when the training sample changes?",
        "The left panel refits the matched quota comparison. The right panel uses a common seven-goat base and adds one new donor to either arm.",
        f"{len(valid)} of {len(boot)} recipient resamples supported the quota. Both donors are excluded from the eight test goats in each comparison at right.",
    )
    a = panel(f, 0.079, 0.377, "Donor 99030 versus restoring four calls", False)
    lo, hi = np.quantile(valid, [0.025, 0.975])
    a.hist(valid, bins=20, color=BLUE, edgecolor="white", lw=0.5)
    a.axvline(0, ymax=0.85, c=NAVY, lw=1)
    for z in [lo, hi]:
        a.axvline(z, ymax=0.85, c=RUST, ls="--", lw=1.5)
    a.set_ylim(0, a.get_ylim()[1] * 1.20)
    a.text(
        0.5,
        0.925,
        f"Middle 95%    {lo:+.2f} to {hi:+.2f} points",
        color=RUST,
        ha="center",
        transform=a.transAxes,
        weight="bold",
        fontsize=9.4,
    )
    a.set_xlabel("Balanced accuracy difference (points)")
    a.set_ylabel("Eligible resamples")
    b = panel(f, 0.571, 0.387, "Donor 99030 versus another new donor")
    b.axvline(0, c=SLATE, lw=1)
    for j, (alt, r) in enumerate(q.groupby("alternative")):
        b.scatter(
            r.contrast * 100,
            j + np.linspace(-0.18, 0.18, len(r)),
            c=BLUE,
            s=21,
            alpha=0.66,
            marker="o",
            label="Test goat" if j == 0 else None,
        )
        b.scatter(
            100 * r.contrast.mean(),
            j,
            s=66,
            color=RUST,
            edgecolor="white",
            lw=0.7,
            marker="D",
            label="Mean" if j == 0 else None,
            zorder=5,
        )
    b.set_yticks(range(q.alternative.nunique()), sorted(q.alternative.unique()))
    b.set_ylim(4.6, -1.4)
    b.legend(ncol=2, loc="upper left", frameon=False, fontsize=9.1)
    b.set_xlabel("Balanced accuracy difference (points)")
    chart(f, "12_donor_refits")
    l = load("leave_two")
    t = l[l.n_omitted == 2].groupby("omissions").balanced_accuracy.mean() * 100
    u = load("species_scores").groupby("task").contrast.agg(["size", "mean"])
    f = page(
        "The donor comparison changes with the prediction task",
        "Left, two goats are omitted before the UK analysis. Right, each species has its own most frequently recorded paired donor and a valence task.",
        "Rows at right give the number of test animals. UK goats recur in the seven-species collection. The two panels use different biological contrasts.",
    )
    a = panel(f, 0.081, 0.323, "UK goat pairs removed", False)
    z = t.index.str.contains("99030")
    for j, (values, col) in enumerate([(t[z], RUST), (t[~z], BLUE)]):
        vals = values.to_numpy()
        a.scatter(
            j + np.linspace(-0.16, 0.16, len(vals)), vals, color=col, s=18, alpha=0.78
        )
        a.hlines(np.mean(vals), j - 0.27, j + 0.27, color=NAVY, lw=2.5)
        a.text(
            j,
            0.949,
            f"Mean {np.mean(vals):.2f}%",
            transform=a.get_xaxis_transform(),
            ha="center",
            va="center",
            weight="bold",
            size=9.2,
        )
    a.set_xlim(-0.5, 1.5)
    a.set_ylim(50, 87)
    a.set_xticks([0, 1], ["99030 omitted\n9 pairs", "99030 kept\n36 pairs"])
    a.set_ylabel("Eight-goat balanced accuracy (%)")
    b = panel(f, 0.621, 0.329, "Two calls per valence")
    b.axvline(0, c=SLATE, lw=1)
    y = np.arange(len(u))
    b.barh(y, 100 * u["mean"], color=np.where(u["mean"] >= 0, TEAL, RUST), height=0.56)
    b.set_yticks(y, [f"{s}   ({int(r['size'])})" for s, r in u.iterrows()])
    b.invert_yaxis()
    b.set_xlim(
        min(-3.8, 100 * u["mean"].min() - 0.8), max(1.25, 100 * u["mean"].max() + 0.8)
    )
    b.set_xlabel("New donor minus restore (points)")
    for j, v in enumerate(100 * u["mean"]):
        b.text(
            v + (0.06 if v >= 0 else -0.06),
            j,
            f"{v:+.2f}",
            va="center",
            ha="left" if v >= 0 else "right",
            size=9,
        )
    chart(f, "13_donor_sensitivity")


def factor_plots():
    v = load("factor_effects")
    p = load("factor_plan")
    f = page(
        "Four training choices and their joint effect",
        f"Each of {len(p)} Italian sources is evaluated under 16 training conditions. The first four rows allocate the total change across all 24 orders.",
        "Bars show conditional 95% ranges from resampling sources with fitted predictions fixed. The allocation describes this particular change in design.",
    )
    for j, (metric, caption) in enumerate(
        [
            ("probability", "Correct-context probability"),
            ("accuracy", "Top-one accuracy"),
        ]
    ):
        q = v[v.metric == metric].set_index("effect").loc[FACTORS + ["net"]]
        a = panel(f, 0.19 + j * 0.405, 0.36, caption)
        a.axvline(0, c=SLATE, lw=1)
        ys = np.arange(5)
        a.axhspan(3.58, 4.42, color="#EDF5F6")
        a.hlines(ys, q.lo * 100, q.hi * 100, color=[BLUE] * 4 + [TEAL], lw=2, zorder=2)
        a.scatter(
            q["mean"] * 100,
            ys,
            c=[BLUE] * 4 + [TEAL],
            s=52,
            zorder=4,
            linewidth=0.6,
            edgecolor="white",
        )
        a.set_yticks(ys, FACTORS + ["Total change"] if j == 0 else [""] * 5)
        a.set_ylim(4.5, -0.65)
        a.set_xlabel("Change (percentage points)")
        lo, hi = a.get_xlim()
        pad = (hi - lo) * 0.1
        a.set_xlim(lo - pad, hi + pad)
        for k, r in enumerate(q.itertuples()):
            a.text(
                r.mean * 100,
                k - 0.27,
                f"{r.mean * 100:+.2f}",
                ha="center",
                weight="bold",
                size=9,
                color=[BLUE, TEAL][k == 4],
            )
    chart(f, "14_donor_factorial")
    n = (p.shared >= 0).sum()
    f = page(
        "Interactions and shared excerpts answer different questions",
        "Left, a difference of differences averaged over the other choices. Right, a clean training call is exchanged for one with shared audio.",
        f"Direct overlap requires a familiar source. The separate exchange uses {n} eligible sources. Bars are conditional source-resampling ranges.",
    )
    q = v[v.metric == "probability"].set_index("effect")
    for j, (axeslabels, keys, title) in enumerate(
        [
            (
                [
                    "Source × neighbours",
                    "Source × volume",
                    "Source × weighting",
                    "Neighbours × volume",
                    "Neighbours × weighting",
                    "Volume × weighting",
                ],
                [f"interaction_{i}_{k}" for i, k in combinations(range(4), 2)],
                "Factor interactions",
            ),
            (
                [
                    "All test calls in\neligible sources",
                    "Only test calls with\na shared excerpt",
                ],
                ["direct_group", "direct_matched"],
                "Within familiar sources",
            ),
        ]
    ):
        x = q.loc[keys]
        a = panel(f, [0.202, 0.701][j], [0.29, 0.259][j], title)
        y = np.arange(len(x))
        color = [BLUE, TEAL][j]
        a.axvline(0, c=SLATE, lw=1)
        a.hlines(y, x.lo * 100, x.hi * 100, color=color, lw=2)
        a.scatter(
            x["mean"] * 100, y, s=48, c=color, edgecolor="white", lw=0.6, zorder=4
        )
        a.set_yticks(y, axeslabels)
        a.tick_params(axis="y", labelsize=9.3)
        a.set_ylim(len(x) - 0.45, -0.55)
        a.set_xlabel("Correct-class score change (points)", fontsize=9.4)
        if j:
            for k, r in enumerate(x.itertuples()):
                a.text(
                    r.mean * 100,
                    k - 0.12,
                    f"{r.mean * 100:+.2f}",
                    ha="center",
                    weight="bold",
                    size=9,
                    color=color,
                )
    chart(f, "15_donor_interactions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--plots", action="store_true")
    args = parser.parse_args()
    if not args.check and not args.plots:
        donor_run()
        factorial_run()
    verify()
    if not args.check:
        donor_plots()
        factor_plots()
