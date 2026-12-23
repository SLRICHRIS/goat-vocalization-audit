"""Verify complete Phase 38 exports from the repository root.

Counts and feasibility are recomputed independently. Five selected resamples
also rerun the whole pipeline with the public scikit-learn estimators.
"""

import os

for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "generalization/src"))
import refit38 as R

T = ROOT / "generalization/tables"
P = ROOT / "partitions/tables"
A = ROOT / "refits/tables"
TASKS = [
    "Cow/cattle",
    "Goat",
    "Horse",
    "Pig",
    "Przewalski's horse",
    "Sheep",
    "Wild boar",
    "UK paired",
    "UK nine",
]
RULES = [
    "GroupKFold",
    "StratifiedGroupKFold",
    "Shuffled",
    "Repeated",
    "LeaveOneOut",
    "Balance",
    "Types",
    "Optimized",
    "Fixed logistic",
]
MODE = ["rebuild", "preserve"]
JOB = ["task", "draw", "rep"]
FIT = JOB + ["mode", "rule"]
MEASURES = ["unit_f1", "unit_brier", "call_f1", "call_brier"]
MODELS = ["Logistic14", "Logistic7", "Forest14", "ExtraTrees7"]
EPS = 2e-12


def read(path):
    return pd.read_csv(
        path,
        float_precision="round_trip",
        keep_default_na=False,
        na_values={k: [""] for k in MEASURES},
    )


def check_weights(w, work, f, draws, history):
    expected = {(t, -1, r) for t in TASKS for r in range(3)} | {
        (t, d, d % 3) for t in TASKS for d in draws
    }
    assert (
        not work.duplicated(JOB).any()
        and set(work[JOB].itertuples(index=False, name=None)) == expected
    )
    assert not f.duplicated(FIT).any() and len(f) == 18 * len(expected)
    assert (
        set(f[JOB].itertuples(index=False, name=None)) == expected
        and set(f["mode"]) == set(MODE)
        and set(f.rule) == set(RULES)
    )
    assert not w.duplicated(JOB + ["unit"]).any()
    assert (work.panels.between(0, 4) & (work.unique_fits >= work.panels)).all()
    wt = {}
    old = read(A / "31_weights.csv.gz").set_index(["task", "draw", "unit"]).sort_index()
    uk = read(A / "32_draw_support.csv").set_index("draw")
    for (t, j, r), group in w.groupby(JOB, sort=False):
        group = group.sort_values("unit")
        ids = history[t, r][0]
        n = len(ids)
        assert np.array_equal(group.unit, np.arange(n)) and np.array_equal(
            group.animal_id, ids
        )
        b = group.multiplicity.to_numpy()
        assert b.dtype.kind in "ui" and b.sum() == n and min(b) >= 0
        if j == -1:
            assert np.all(b == 1)
        elif t in TASKS[:7]:
            src = old.loc[(t, j)].sort_index()
            assert np.array_equal(src.multiplicity, b) and np.array_equal(
                src.animal_id, ids
            )
        elif t == "UK paired":
            assert uk.loc[j, "counts"] == " ".join(map(str, b))
            assert uk.loc[j, "donor"] == int(b[ids == 99030].item())
        else:
            assert n == 9 and 99030 not in ids
            sample = np.random.default_rng([380031, 8, j]).integers(n, size=n)
            assert b.tolist() == [sum(sample == i) for i in range(n)]
        wt[t, j, r] = b
    assert set(wt) == expected
    return wt


def verify_original(f):
    orig = read(P / "35_scores.csv").pivot(
        index=["task", "rep", "rule"], columns="weight", values=["f1", "brier"]
    )
    orig.columns = [weight + "_" + metric for metric, weight in orig.columns]
    choices = read(P / "35_panels.csv").set_index(["task", "rep", "rule", "outer"])
    assert len(orig) == 243 and len(choices) == 864
    for mode in MODE:
        matched = f[(f.draw == -1) & (f["mode"] == mode)].set_index(
            ["task", "rep", "rule"]
        )
        assert len(matched) == 243 and matched.status.eq("ok").all()
        np.testing.assert_allclose(
            orig[MEASURES], matched.loc[orig.index, MEASURES], atol=EPS, rtol=0
        )
        for key, seq in matched.choices.items():
            if key[-1] == RULES[-1]:
                continue
            for token in seq.split():
                fold, pick = token.split(":")
                model, cut = pick.split("@")
                arch = choices.loc[(*key, int(fold))]
                assert MODELS[int(model)] == arch.model and float(cut) == arch.cutoff


def observed_counts():
    """Reconstruct the contributing IDs and call counts from screened releases."""
    supplied = read(ROOT / "extension/tables/species_features.csv")
    uk = read(ROOT / "results/UK_calls.csv")
    near = read(ROOT / "results/UK_near_duplicates.csv")
    excluded = near[near.contained_flag == 1]
    bad = set(excluded.file_a) | set(excluded.file_b)
    uk = uk.loc[
        (~uk.file.isin(bad)) & uk.context.isin(["FoodFrustration", "ShortIsolation"])
    ]
    pairs = pd.crosstab(uk.animal_id, uk.context)
    pairs = pairs.loc[(pairs > 0).all(axis=1), ["FoodFrustration", "ShortIsolation"]]
    sources = {"UK paired": pairs, "UK nine": pairs.drop(index=99030)}
    assert supplied.kept.dtype.kind == "b" and supplied.kept.sum() == 2592
    assert [tab.to_numpy().sum() for tab in sources.values()] == [232, 69]
    for t, df in supplied[supplied.kept].groupby("species"):
        sources[t] = pd.crosstab(df.animal_id, df.valence)[["Negative", "Positive"]]
    assert set(sources) == set(TASKS)
    return sources


def archive():
    sources = observed_counts()
    assignments = read(P / "35_assignments.csv.gz")
    original = read(P / "35_predictions.csv.gz")
    original = original[original.rule == RULES[-1]]
    inp = {}
    for (t, r), panel in assignments.groupby(["task", "rep"]):
        df = (
            panel[["unit", "animal_id", "class0", "class1"]]
            .drop_duplicates()
            .sort_values("unit")
        )
        n = len(df)
        assert df.unit.tolist() == list(range(n)) and df.animal_id.is_unique
        labels = df[["class0", "class1"]].to_numpy()
        assert np.array_equal(sources[t].index, df.animal_id) and np.array_equal(
            labels, sources[t]
        )
        rows = original[(original.task == t) & (original.rep == r)]
        g = rows.unit.to_numpy()
        test = rows.groupby("unit").outer
        assert test.nunique().eq(1).all()
        outer = test.first().to_numpy()
        assert set(outer) == set(range(4))
        assert np.array_equal(
            np.bincount(2 * g + rows.label, minlength=2 * n).reshape(n, 2), labels
        )
        folds = {}
        for (h, rule, repeat), part in panel.groupby(["outer", "rule", "repeat"]):
            assert sorted(part.unit) == np.flatnonzero(outer != h).tolist()
            # Every observed label must span at least two occupied folds.
            cells = [tuple(group.unit) for _, group in part.groupby("fold")]
            folds.setdefault((h, rule), []).append(
                [sum(1 << int(i) for i in cell) for cell in cells]
            )
        assert len(folds) == 4 * 8 and all(
            len(v) == (5 if k == "Repeated" else 1) for (_, k), v in folds.items()
        )
        inp[t, r] = (df.animal_id.to_numpy(), labels, outer, folds)
    return inp


def regenerated(tab, need):
    """Run public grouped splitters directly on the archived weighted class counts."""
    if len(tab) < 3:
        return {rule: "insufficient_groups" for rule in need}
    yy = np.repeat(np.arange(tab.size) % 2, tab.ravel())
    gg = np.repeat(np.arange(len(tab)), tab.sum(1))
    failures = {}
    for name, cv in zip(RULES[:2], [GroupKFold(3), StratifiedGroupKFold(3)]):
        if name not in need:
            continue
        if name == RULES[1] and tab.sum(0).max() < 3:
            failures[name] = "stratification_unavailable"
            continue
        trainable = True
        val_folds = 0
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="The least populated class in y has only",
                category=UserWarning,
            )
            for train, validation in cv.split(gg, yy, gg):
                if len(validation):
                    val_folds += 1
                    trainable &= bool(np.unique(yy[train]).size == 2)
        if val_folds < 2:
            failures[name] = "inner_folds"
        elif not trainable:
            failures[name] = "inner_class"
    return failures


def structural(history, wt, f):
    """Independently reconstruct the first unsupported test per design."""
    byjob = {}
    for row in f.itertuples(index=False):
        byjob.setdefault((row.task, row.draw, row.rep), {})[row.mode, row.rule] = row
    for job, b in wt.items():
        t, j, r = job
        ids, c, outer, folds = history[t, r]
        use = b > 0
        active = int(use.sum())
        has = int(99030 in ids[use]) if t in ("Goat", "UK paired", "UK nine") else -1
        valid = sorted(set(outer[use]))
        obs = byjob[job]
        first = {}
        if (c[use].sum(0) == 0).any():
            first = {k: ("scoring_class", -1) for k in obs}
        for h in valid:
            sel = use & (outer != h)
            dev = np.flatnonzero(sel)
            mask = sum(1 << int(i) for i in dev)
            cols = [sum(1 << int(i) for i in dev if c[i, lab]) for lab in (0, 1)]
            minimum = min(x.bit_count() for x in cols)
            if minimum == 0:
                for k in obs:
                    first.setdefault(k, ("outer_class", h))
                break
            for name in RULES[:-1]:
                for assignment in folds[h, name]:
                    if sum(bool(z & mask) for z in assignment) < 2:
                        first.setdefault(("preserve", name), ("inner_folds", h))
                    elif any(sum(bool(z & u) for z in assignment) < 2 for u in cols):
                        first.setdefault(("preserve", name), ("inner_class", h))
            # Three mixed-label validation folds require three carriers per
            # label. For two labels these counts suffice under balanced sizes.
            if minimum < 2:
                for name in RULES[:-1]:
                    status = (
                        "insufficient_groups"
                        if name in RULES[:2] and len(dev) < 3
                        else "inner_class"
                    )
                    first.setdefault(("rebuild", name), (status, h))
                continue
            if minimum < 3:
                for name in ("Shuffled", "Repeated", "Balance", "Types", "Optimized"):
                    first.setdefault(("rebuild", name), ("insufficient_carriers", h))
            need = {name for name in RULES[:2] if ("rebuild", name) not in first}
            if need:
                for k, v in regenerated(c[dev] * b[dev, None], need).items():
                    first.setdefault(("rebuild", k), (v, h))
        for key, row in obs.items():
            assert row.active == active and row.has99030 == has
            expected = first.get(key, ("ok", -1))
            assert (row.status, row.failure_outer) == expected, (
                job,
                key,
                row.status,
                row.failure_outer,
                expected,
            )
            seq = row.choices.split()
            required = (
                valid
                if row.status == "ok"
                else [h for h in valid if h < row.failure_outer]
            )
            assert [int(t.split(":")[0]) for t in seq] == required
            for token in seq:
                model, cut = token.split(":")[1].split("@")
                assert int(model) in range(4) and float(cut) in (0.35, 0.5, 0.65)
                if row.rule == RULES[-1]:
                    assert model == "0" and float(cut) == 0.5


def score_checks(history, w, f, held):
    success = f[f.status == "ok"].set_index(FIT)
    assert np.isfinite(success[MEASURES].to_numpy()).all()
    assert f.loc[f.status != "ok", MEASURES].isna().all().all()
    assert not held.duplicated(FIT + ["unit"]).any()
    assert (held[["tn", "fp", "fn", "tp"]] >= 0).all().all()
    assert all(held[k].dtype.kind in "ui" for k in ["tn", "fp", "fn", "tp"])
    count = []
    for (t, r), (_, c, *_) in history.items():
        count.extend((t, r, i, *row) for i, row in enumerate(c))
    c = pd.DataFrame(count, columns=["task", "rep", "unit", "neg", "pos"])
    z = held.merge(c, on=["task", "rep", "unit"], validate="many_to_one")
    z = z.merge(w, on=JOB + ["unit"], validate="many_to_one")
    assert len(z) == len(held)
    assert (
        (z.multiplicity > 0).all()
        and (z.tn + z.fp == z.neg).all()
        and (z.tp + z.fn == z.pos).all()
    )
    assert z.sum_loss.between(0, 2 * (z.neg + z.pos) + EPS).all()
    grp = z.groupby(FIT, sort=False)
    m = grp.size()
    assert len(m) == len(success) and np.array_equal(m, success.loc[m.index, "active"])
    keys = ["tn", "fp", "fn", "tp", "sum_loss"]
    for k, weight in [
        ("call", z.multiplicity),
        ("unit", z.multiplicity / (z.neg + z.pos)),
    ]:
        table = z[keys].mul(weight, axis=0).groupby(grp.ngroup(), sort=False).sum()
        tn, fp, fn, tp, loss = table.to_numpy().T
        f1 = tn / (2 * tn + fp + fn) + tp / (2 * tp + fp + fn)
        brier = loss / (tn + fp + fn + tp)
        assert np.isfinite(f1).all() and np.isfinite(brier).all()
        for metric, y in [("f1", f1), ("brier", brier)]:
            np.testing.assert_allclose(
                success.loc[m.index, k + "_" + metric], y, atol=EPS, rtol=0
            )
    shared = success.reset_index().query("rule in ['Fixed logistic','LeaveOneOut']")
    a = shared[shared["mode"] == "rebuild"].set_index(JOB + ["rule"])
    b = shared[shared["mode"] == "preserve"].set_index(JOB + ["rule"])
    assert a.index.equals(b.index) and (a.choices == b.choices).all()
    np.testing.assert_allclose(a[MEASURES], b[MEASURES], atol=EPS, rtol=0)


def public_check(data):
    cases = [
        (TASKS[4], 0, 0),
        (TASKS[4], 8, 2),  # exercises failures in both modes
        ("UK paired", 0, 0),
        ("UK paired", 1, 1),
        ("UK nine", 0, 0),
    ]
    for job in cases:
        results = R.run(job, reference=True)
        for name, vals in zip(("fits", "held", "weights", "work"), results):
            table = data[name]
            t, j, r = job
            observed = table[
                (table.task == t) & (table.draw == j) & (table.rep == r)
            ].reset_index(drop=True)
            expected = pd.DataFrame(vals, columns=R.TABLES[name])
            pd.testing.assert_frame_equal(
                observed,
                expected,
                check_dtype=False,
                check_exact=False,
                atol=EPS,
                rtol=0,
            )
    print(
        f"Public estimator reruns matched {len(cases)} task draws including UK with and without goat 99030."
    )


def verify(data, draws=range(256)):
    history = archive()
    w, work, f, h = [data[k] for k in ("weights", "work", "fits", "held")]
    wt = check_weights(w, work, f, draws, history)
    verify_original(f)
    structural(history, wt, f)
    score_checks(history, w, f, h)
    print(
        f"Verified {len(wt):,} task designs and {len(f):,} feasibility decisions, including {f.status.ne('ok').sum():,} failed attempts. Recomputed {4 * f.status.eq('ok').sum():,} metrics from {len(h):,} held-out ID rows and matched Phase 35 controls."
    )
    public_check(data)


if __name__ == "__main__":
    assert __debug__
    verify({name: read(T / f"38_{name}.csv.gz") for name in R.TABLES})
