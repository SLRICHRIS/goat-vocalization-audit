"""A28. Common-support pitch specification curves with paired cluster bands."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
from itertools import combinations, product
from math import comb, factorial
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from stability import PANEL, close, uk_data, read, save

PANELS = {"full": PANEL, "compact": ["active_s", "amp_iqr_db", "zcr", "centroid_hz"]}
PITCH = {"none": [], "nsdf": ["f0_hz"], "praat": ["praat_hz"]}
SEED = 28301
R = 5000


def inputs():
    x = pd.read_csv("results/IT_calls.csv")
    design = pd.read_csv("extension/tables/italy_design.csv")
    x = x.merge(design[["file", "group", "linked"]], on="file", validate="one_to_one")
    assert len(x) == 4147 and x.groupby("group").linked.nunique().max() == 1
    u = uk_data()
    u["group"] = u.animal_id
    for task, raw in [("IT", x), ("UK", u)]:
        for support in ["both", "strict"]:
            a = raw.loc[raw.f0_hz.gt(0) & raw.praat_hz.gt(0)].copy()
            if support == "strict":
                a = a.loc[a.pitch_agree_qc == 1]
            before = len(a)
            if task == "UK":
                a = a.loc[a.groupby("group").context.transform("nunique") == 2].copy()
                a["linked"] = a.group
            assert np.isfinite(a[PANEL + ["f0_hz", "praat_hz"]]).all().all()
            yield task, support, a.reset_index(drop=True), before


def assignments(y, groups, block):
    assert all(len(set(block[groups == u])) == 1 for u in np.unique(groups))
    folds = {"group": block}
    for seed in range(SEED, SEED + 3):
        rng = np.random.default_rng(seed)
        codes = block.copy()
        for label in np.unique(y):
            ix = y == label
            codes[ix] = rng.permutation(block[ix])
        folds[str(seed)] = codes
    out = []
    for key, f in folds.items():
        for k in np.unique(block):
            te = f == k
            assert np.array_equal(np.bincount(y[te]), np.bincount(y[block == k]))
            assert set(y[~te]) == set(y)
        out.append((key, f))
    return out


def bootstrap(n, task):
    # Exact multinomial law for UK animals via stars and bars. Reorderings of
    # the same n resampled IDs have identical contributions and are weighted.
    if task == "UK":
        cuts = np.array(list(combinations(range(2 * n - 1), n - 1)), dtype=int)
        draws = np.diff(cuts, axis=1, prepend=-1, append=2 * n - 1) - 1
        assert len(draws) == comb(2 * n - 1, n - 1)
        fact = np.array([factorial(x) for x in range(n + 1)], dtype=float)
        prob = fact[n] / (n ** n * fact[draws].prod(axis=1))
    else:
        draws = np.random.default_rng(SEED).multinomial(n, np.ones(n) / n, size=R)
        prob = np.full(R, 1. / R)
    close(prob.sum(), 1.)
    assert (draws.sum(axis=1) == n).all()
    return draws.astype(float), prob


def aggregate(a, group):
    z = np.zeros((group.max() + 1, a.shape[1]), dtype=float)
    np.add.at(z, group, a)
    return z


def scores(y, p, unit, draws, weighting):
    # Sufficient statistics for an arbitrary whole-unit resampling weight.
    true = np.eye(p.shape[1])[y]
    guess = np.eye(p.shape[1])[p.argmax(axis=1)]
    brier = ((p - true) ** 2).sum(axis=1, keepdims=True)
    atoms = aggregate(np.column_stack([true * guess, true + guess, brier,
                                       np.ones(len(p))]), unit)
    if weighting == "group":
        atoms = atoms / atoms[:, -1, None]
    z = np.vstack([atoms.sum(axis=0), draws @ atoms])
    tp, total = np.split(z[:, :-2], 2, axis=1)
    f1 = (2 * tp / total).mean(axis=1)
    return np.column_stack([f1, z[:, -2] / z[:, -1]])


def probabilities(X, y, folds, model):
    out = []
    for _, fold in folds:
        p = np.zeros((len(y), y.max() + 1))
        for k in np.unique(fold):
            train = fold != k
            if model == "logistic":
                clf = LogisticRegression(C=1., class_weight="balanced", max_iter=1000, tol=1e-6)
                s = StandardScaler().fit(X[train])
                tr, te = s.transform(X[train]), s.transform(X[~train])
            else:
                clf = ExtraTreesClassifier(n_estimators=80, min_samples_leaf=2,
                                           random_state=42, n_jobs=1, class_weight="balanced")
                tr, te = X[train], X[~train]
            clf.fit(tr, y[train])
            p[~train] = clf.predict_proba(te)
        close(p.sum(axis=1), 1.)
        out.append(p)
    return out


def simultaneous(draws, centers, prob):
    deviation = draws - centers
    sd = np.sqrt(prob @ (draws - prob @ draws) ** 2)
    assert np.all(sd > 0)
    maxdev = np.abs(deviation / sd).max(axis=1)
    order = np.argsort(maxdev)
    q = maxdev[order][np.searchsorted(prob[order].cumsum(), .95)]
    return sd, q


def analyse():
    warnings.simplefilter("error", ConvergenceWarning)
    curves, records, support_rows = [], [], []
    for task, support, d, before in inputs():
        key = dict(task=task, support=support)
        y, labels = pd.factorize(d.context, sort=True)
        g, names = pd.factorize(d.group, sort=True)
        block = pd.factorize(d.linked, sort=True)[0]
        folds = assignments(y, g, block)
        counts, prob = bootstrap(len(names), task)
        ok = np.all((counts @ aggregate(np.eye(len(labels))[y], g)) > 0, axis=1)
        retained, mass = ok.sum(), prob[ok].sum()
        z, prob = counts[ok], prob[ok] / mass
        for name, fold in folds:
            shared = np.zeros(len(d), dtype=bool)
            for k in np.unique(fold):
                shared[fold == k] = np.isin(g[fold == k], g[fold != k])
            if name == "group":
                assert not shared.any()
            for k in np.unique(fold):
                sel = fold == k
                for i, label in enumerate(labels):
                    mask = sel & (y == i)
                    records.append(dict(**key, assignment=name, fold=k, context=label,
                                        test=mask.sum(), test_shared=shared[mask].sum(),
                                        train=(~sel & (y == i)).sum()))
        estimates, deltas = [], []
        for panel, pitch, model in product(PANELS, PITCH, ["logistic", "trees"]):
            X = d[PANELS[panel] + PITCH[pitch]].to_numpy()
            predictions = probabilities(X, y, folds, model)
            for weighting in ["file", "group"]:
                group, *file = [scores(y, p, g, z, weighting) for p in predictions]
                file_mean = np.mean(file, axis=0)
                gap = (file_mean - group) * np.array([1., -1.])
                row = dict(**key, panel=panel, pitch=pitch, model=model, weight=weighting)
                for j, m in enumerate(("f1", "brier")):
                    row["file_" + m] = file_mean[0, j]
                    row["group_" + m] = group[0, j]
                    row["gap_" + m] = gap[0, j]
                    row["file_sd_" + m] = np.std([score[0, j] for score in file], ddof=1)
                estimates.append(row)
                deltas.append(gap)
        flat = np.column_stack(deltas)
        sd, q = simultaneous(flat[1:], flat[0], prob)
        for j, row in enumerate(estimates):
            for i, metric in enumerate(("f1", "brier")):
                sigma = sd[2 * j + i]
                row["sd_" + metric] = sigma
                row["lo_" + metric] = row["gap_" + metric] - q * sigma
                row["hi_" + metric] = row["gap_" + metric] + q * sigma
        frame = pd.DataFrame(estimates)
        curves.extend(estimates)
        support_rows.append(dict(**key, before_pair_requirement=before, calls=len(y),
                                 units=len(names), folds=len(np.unique(block)),
                                 labels=len(labels), specs=len(frame), comparisons=flat.shape[1],
                                 count_vectors=len(ok), eligible=retained, excluded_mass=max(0., 1. - mass) if not ok.all() else 0.,
                                 simultaneous_multiplier=q,
                                 positive_f1=(frame.gap_f1 > 0).sum(),
                                 lower_above_zero_f1=(frame.lo_f1 > 0).sum(),
                                 positive_brier=(frame.gap_brier > 0).sum(),
                                 lower_above_zero_brier=(frame.lo_brier > 0).sum()))
        print(task, support, support_rows[-1], flush=True)
    save("28_curve", curves)
    save("28_support", support_rows)
    save("28_folds", records)


def check():
    from sklearn.metrics import f1_score
    curve, supports, records = read("28_curve"), read("28_support"), read("28_folds")
    assert len(curve) == 96 and len(supports) == 4
    assert not curve.duplicated(["task", "support", "panel", "pitch", "model", "weight"]).any()
    for task, support, d, before in inputs():
        def sel(frame):
            return frame.loc[(frame.task == task) & (frame.support == support)]
        r = sel(supports).iloc[0]
        a, b = sel(curve), sel(records)
        assert len(a) == r.specs == 24 and 2 * len(a) == r.comparisons == 48
        assert len(d) == r.calls and d.group.nunique() == r.units and r.before_pair_requirement == before
        assert b.groupby("assignment").test.sum().eq(len(d)).all()
        assert b.groupby(["fold", "context"]).test.nunique().eq(1).all()
        assert b.loc[b.assignment == "group", "test_shared"].sum() == 0
        assert b.train.min() > 0 and r.eligible <= r.count_vectors
        assert (0 <= r.excluded_mass <= 1) and r.simultaneous_multiplier > 0
        assert np.isfinite(a.select_dtypes("number")).all().all()
        if task == "UK":
            assert r.count_vectors == comb(2 * r.units - 1, r.units - 1)
            assert r.eligible == r.count_vectors
            draws, law = bootstrap(r.units, task)
            close(law @ draws, np.ones(r.units))
            close(law @ np.square(draws - 1), np.full(r.units, 1. - 1. / r.units))
        for m, sign in [("f1", 1), ("brier", -1)]:
            gap = a["gap_" + m]
            close(gap, sign * (a["file_" + m] - a["group_" + m]))
            half = r.simultaneous_multiplier * a["sd_" + m]
            close(a["lo_" + m], gap - half)
            close(a["hi_" + m], gap + half)
            assert (gap > 0).sum() == r["positive_" + m]
            assert (gap > half).sum() == r["lower_above_zero_" + m]
        # Repeat one specification per family, using sklearn metrics directly.
        y = pd.factorize(d.context, sort=True)[0]
        g = pd.factorize(d.group, sort=True)[0]
        block = pd.factorize(d.linked, sort=True)[0]
        xs = d[PANELS["compact"] + PITCH["praat"]].to_numpy()
        p = probabilities(xs, y, assignments(y, g, block), "logistic")
        for score in ["file", "group"]:
            v = a.query("model=='logistic' and pitch=='praat' and panel=='compact' and weight==@score").iloc[0]
            w = np.ones(len(g)) if score == "file" else 1. / np.bincount(g)[g]
            f = [f1_score(y, z.argmax(axis=1), sample_weight=w, average="macro") for z in p]
            loss = [np.average(np.square(z - np.eye(z.shape[1])[y]).sum(axis=1), weights=w) for z in p]
            close([v.group_f1, v.file_f1, v.group_brier, v.file_brier],
                  [f[0], np.mean(f[1:]), loss[0], np.mean(loss[1:])])
    print("A28 passed. Checked 96 specifications and repeated four fitted comparisons.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    if not parser.parse_args().check:
        analyse()
    check()
