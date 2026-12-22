"""Phase 32. Nested holdouts rebuilt on the active UK animal panel."""

import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

sys.path.insert(0, str(Path("audit/src").resolve()))
import selection as s

T = Path("refits/tables")
X, Y, G, _, LABELS, IDS, FILES = s.data(s.UK)
N = len(IDS)
D = int(np.where(IDS == 99030)[0].item())
assert LABELS.tolist() == ["FoodFrustration", "ShortIsolation"]
assert N == 10 and len(Y) == 232 and np.all(np.bincount(G * 2 + Y, minlength=N * 2) > 0)
assert G[G != D].size == 69
METHODS = ["strict", "file", "logistic", "constant"]
POLICIES = METHODS[:2]
MEASURES = [
    "f1",
    "brier",
    "recall_isolation",
    "recall_frustration",
    "balanced",
    "mean_ba",
]
OLD = (
    pd.read_csv("audit/tables/27_draws.csv")
    .query("task=='UK paired' and source=='cluster'")
    .set_index("draw")
)
assert OLD.index.tolist() == list(range(256))
warnings.simplefilter("error", ConvergenceWarning)


def save(name, tab, gz=False):
    df = pd.DataFrame(tab)
    df.to_csv(
        T / ("32_" + name + ".csv" + (".gz" if gz else "")),
        index=False,
        float_format="%.16g",
        compression={"method": "gzip", "mtime": 0} if gz else None,
    )


def read(name, gz=False):
    return pd.read_csv(T / ("32_" + name + ".csv" + (".gz" if gz else "")))


def draw_counts(j):
    rng = np.random.default_rng(270001 + j)
    return np.bincount(rng.integers(0, N, N), minlength=N)


def predict(tr, te, freq, seed):
    assert not np.intersect1d(tr, te).size and np.all(freq[G[tr]] > 0)
    assert len(set(Y[tr])) == len(set(Y[te])) == 2
    return s.probabilities(X[tr], Y[tr], freq[G[tr]], X[te], 2, seed)


@lru_cache(maxsize=128)
def strict_fit(counts):
    """Only held-out predictions are available. Unusable training outputs stay NaN."""
    freq = np.asarray(counts)
    mask = freq[G] > 0
    pr = np.full((4, len(Y), 2), np.nan)
    pr[:, ~mask], _ = predict(np.flatnonzero(mask), np.flatnonzero(~mask), freq, s.SEED)
    return pr


def fold_ids(ix, target):
    strict = G[ix].copy()
    file = strict.copy()
    rng = np.random.default_rng(s.SPLIT + int(target))
    for k in range(2):
        mask = Y[ix] == k
        file[mask] = rng.permutation(strict[mask])
    assert np.array_equal(
        np.bincount(2 * strict + Y[ix]), np.bincount(2 * file + Y[ix])
    )
    return strict, file


def select(y, pred, w):
    out = []
    for pr in pred:
        opts = [(*s.scores(y, pr, w, t), t) for t in (0.5, 0.35, 0.65)]
        out.append(opts[s.best(opts)])
    return out, s.best(out)


def nesting(freq, detail=False):
    active = np.flatnonzero(freq)
    if len(active) < 3:
        raise s.Unsupported("fewer_than_three_paired_animals")
    gt = freq[G] > 0
    preds = np.full((len(Y), 4), np.nan)
    cuts = np.full_like(preds, np.nan)
    inner_rows, labels, trace = [], [], []
    drift, least, shared, held = 0, len(Y), 0, 0
    for target in active:
        te = np.flatnonzero(G == target)
        tr = np.flatnonzero(gt & (G != target))
        assert not set(G[te]) & set(G[tr])
        assert np.unique(G[tr]).size == len(active) - 1
        w = s.weights(G[tr], freq)
        strict, file = fold_ids(tr, target)
        if detail:
            labels.append(
                pd.DataFrame(
                    dict(
                        test_goat=IDS[target],
                        file=FILES[tr],
                        animal=IDS[G[tr]],
                        label=LABELS[Y[tr]],
                        strict=IDS[strict],
                        shuffled=IDS[file],
                    )
                )
            )
        final, top = predict(tr, te, freq, s.SEED + 3)
        wins = []
        for j, (rule, assignment) in enumerate(zip(POLICIES, [strict, file])):
            inner = np.full((4, len(tr), 2), np.nan)
            for goat in np.unique(strict):
                val = assignment == goat
                it, iv = tr[~val], tr[val]
                assert target not in G[it] and target not in G[iv]
                nlab = np.bincount(Y[it], minlength=2)
                assert nlab.min() > 0
                least = min(least, nlab.min())
                if rule == "strict":
                    assert not set(G[it]) & set(G[iv])
                    comp = freq.copy()
                    comp[[target, goat]] = 0
                    assert np.array_equal(np.flatnonzero(comp[G]), it)
                    inner[:, val] = strict_fit(tuple(comp))[:, iv]
                else:
                    selected = tr[strict == goat]
                    assert np.array_equal(np.bincount(Y[selected]), np.bincount(Y[iv]))
                    change = np.bincount(Y[iv], weights=freq[G[iv]]) - np.bincount(
                        Y[selected], weights=freq[G[selected]]
                    )
                    drift = max(drift, int(abs(change).max()))
                    shared += np.isin(G[iv], G[it]).sum()
                    held += len(iv)
                    inner[:, val], _ = predict(it, iv, freq, s.SEED)
            assert np.isfinite(inner).all() and np.allclose(inner.sum(axis=2), 1)
            results, pick = select(Y[tr], inner, w)
            preds[te, j] = final[pick, :, 1]
            cuts[te, j] = results[pick][2]
            wins.extend((pick, results[pick][2]))
            if detail:
                for k, (f1, bl, th) in enumerate(results):
                    inner_rows.append(
                        dict(
                            test_goat=IDS[target],
                            policy=rule,
                            model=s.MODELS[k],
                            selected=int(pick == k),
                            threshold=th,
                            inner_f1=f1,
                            inner_brier=bl,
                            outer_top_seven=top,
                            train_goats=len(active) - 1,
                            train_calls=len(tr),
                            train_isolation=Y[tr].sum(),
                            test_calls=len(te),
                        )
                    )
        trace.append(
            dict(
                test_goat=IDS[target],
                strict_model=s.MODELS[wins[0]],
                strict_cut=wins[1],
                file_model=s.MODELS[wins[2]],
                file_cut=wins[3],
            )
        )
        preds[te, 2] = final[0, :, 1]
        preds[te, 3] = 0.5
        cuts[te, 2:] = 0.5
    assert np.isfinite(preds[gt]).all() and np.isnan(preds[~gt]).all()
    quality = dict(
        min_inner_class=int(least),
        max_weighted_gap=drift,
        file_share=shared / held,
        min_inner_goats=int(len(active) - 2),
    )
    return preds, cuts, quality, trace, inner_rows, labels


def metric(y, p, t, g, freq, weighting):
    w = s.weights(g, freq) if weighting == "animal" else freq[g]
    hard = (p > t).astype(int)
    f1, b = s.scores(y, np.column_stack([1 - p, p]), w, t)
    by_class = [np.average(hard[y == c] == c, weights=w[y == c]) for c in (0, 1)]
    hits = np.bincount(2 * g + y, weights=hard == y, minlength=2 * N)
    total = np.bincount(2 * g + y, minlength=2 * N)
    ids = np.unique(g)
    ba = (hits.reshape(N, 2)[ids] / total.reshape(N, 2)[ids]).mean(axis=1)
    return dict(
        f1=f1,
        brier=b,
        recall_isolation=by_class[1],
        recall_frustration=by_class[0],
        balanced=np.mean(by_class),
        mean_ba=np.average(ba, weights=freq[ids]),
    )


def score(freq, design, preds, cuts, detail=False):
    use = freq[G] > 0
    if design != "all":
        use = use & (G != D)
    ix = np.flatnonzero(use)
    assert np.isfinite(preds[ix]).all()
    out, animals, rows = [], [], []
    for k, rule in enumerate(METHODS):
        for weighting in ("animal", "call") if detail else ("animal",):
            stats = metric(Y[ix], preds[ix, k], cuts[ix, k], G[ix], freq, weighting)
            out.append(
                dict(
                    design=design,
                    policy=rule,
                    weight=weighting,
                    animals=np.unique(G[ix]).size,
                    calls=len(ix),
                    **stats,
                )
            )
        if detail:
            for i in np.unique(G[ix]):
                z = ix[G[ix] == i]
                vals = metric(Y[z], preds[z, k], cuts[z, k], G[z], freq, "animal")
                animals.append(
                    dict(
                        design=design,
                        policy=rule,
                        animal=IDS[i],
                        isolation=Y[z].sum(),
                        frustration=len(z) - Y[z].sum(),
                        **vals,
                    )
                )
            j = pd.DataFrame(
                dict(
                    design=design,
                    policy=rule,
                    row=ix,
                    file=FILES[ix],
                    animal=IDS[G[ix]],
                    label=LABELS[Y[ix]],
                    prob_isolation=preds[ix, k],
                    threshold=cuts[ix, k],
                    decision=LABELS[(preds[ix, k] > cuts[ix, k]).astype(int)],
                )
            )
            rows.append(j)
    return out, animals, rows


def observed():
    summaries, animals, predictions, sel, assign, checks = [], [], [], [], [], []
    for run in ["ten", "nine"]:
        freq = np.ones(N, int)
        freq[D] = int(run == "ten")
        p, c, q, _, cand, folds = nesting(freq, True)
        print(run, q, flush=True)
        checks.append(dict(run=run, **q))
        sel.extend([dict(run=run, **u) for u in cand])
        assign.append(pd.concat(folds).assign(run=run))
        for design in ["all", "with"] if run == "ten" else ["without"]:
            result, a, j = score(freq, design, p, c, True)
            summaries.extend(result)
            animals.extend(a)
            predictions.extend(j)
    save("scores", summaries)
    save("animals", animals)
    save("predictions", pd.concat(predictions), True)
    save("selections", sel)
    save("assignments", pd.concat(assign), True)
    save("design", checks)
    print(
        pd.DataFrame(summaries)
        .query("weight=='animal'")
        .round(4)
        .to_string(index=False),
        flush=True,
    )


def one_draw(j):
    freq = draw_counts(j)
    old = OLD.loc[j]
    base = dict(
        draw=j,
        counts=" ".join(map(str, freq)),
        donor=int(freq[D]),
        active=int((freq > 0).sum()),
        old_status=old.status,
        old_delta=old.delta_f1,
    )
    assert base["active"] == old.units
    results, trace = [], []
    for run in ["ten", "nine"]:
        if run == "nine":
            freq[D] = 0
        try:
            if run == "ten" or base["donor"] > 0:
                p, c, q, dec, _, _ = nesting(freq)
            else:
                if base["ten_status"] != "ok":
                    base["nine_status"] = base["ten_status"]
                    continue
            base[run + "_status"] = "ok"
            for k, v in q.items():
                base[run + "_" + k] = v
            trace.extend(dict(draw=j, run=run, **t) for t in dec)
            designs = (
                ["without"]
                if run == "nine"
                else (["all", "with"] if base["donor"] > 0 else ["all"])
            )
            for panel in designs:
                scores = score(freq, panel, p, c)[0]
                results.extend(dict(draw=j, **r) for r in scores)
        except (s.Unsupported, ConvergenceWarning) as exc:
            base[run + "_status"] = str(exc).splitlines()[0]
    return base, results, trace


def omission(i):
    freq = np.ones(N, int)
    freq[[D, i]] = 0
    p, c, *_ = nesting(freq)
    return [dict(omitted=IDS[i], **r) for r in score(freq, "without", p, c)[0]]


def install():
    import engines

    strict_fit.cache_clear()
    engines.install()


def rerun(jobs, reference=False):
    observed()
    info, vals, trace = [], [], []
    with ProcessPoolExecutor(jobs, initializer=None if reference else install) as ex:
        for i, (m, r, t) in enumerate(ex.map(one_draw, range(len(OLD)))):
            info.append(m)
            vals.extend(r)
            trace.extend(t)
            if (i + 1) % 16 == 0:
                print("Draws completed", i + 1, flush=True)
        save("draw_support", info)
        save("draws", vals, True)
        save("draw_choices", trace, True)
        tab = list(ex.map(omission, [i for i in range(N) if i != D]))
        save("omissions", [row for entry in tab for row in entry])


def ranges():
    m = read("draw_support").set_index("draw")
    values = read("draws", True)
    keys = ["draw", "policy"]
    sides = {k: v.set_index(keys)[MEASURES] for k, v in values.groupby("design")}
    # The two sides use the same non-donor targets and weights within a draw.
    parts = [values[["draw", "design", "policy"] + MEASURES]]
    parts.append(
        (sides["with"] - sides["without"])
        .dropna()
        .reset_index()
        .assign(design="difference")
    )
    z = pd.concat(parts, ignore_index=True)
    a = z[z.policy == "strict"].set_index(["draw", "design"])[MEASURES]
    b = z[z.policy == "file"].set_index(["draw", "design"])[MEASURES]
    z = pd.concat(
        [z, (a - b).reset_index().assign(policy="strict-file")], ignore_index=True
    )
    prior = OLD.loc[OLD.status == "ok", ["delta_f1", "delta_brier"]].copy()
    prior.columns = ["f1", "brier"]
    both = (a - b).xs("all", level="design")[["f1", "brier"]]
    z = pd.concat(
        [
            z,
            prior.reset_index().assign(design="old", policy="strict-file"),
            (both - prior)
            .dropna()
            .reset_index()
            .assign(design="rebuilt-old", policy="strict-file"),
        ],
        ignore_index=True,
    )
    tabs = []
    for subset, ix in [
        ("full", m.index),
        ("present", m[m.donor > 0].index),
        ("absent", m[m.donor == 0].index),
        ("shared", m[m.old_status == "ok"].index),
        ("recovered", m[m.old_status != "ok"].index),
    ]:
        for (design, rule), group in z[z.draw.isin(ix)].groupby(["design", "policy"]):
            if design in ("old", "rebuilt-old") and subset != "shared":
                continue
            if design in ("with", "difference") and subset in ("full", "absent"):
                continue
            assert group.draw.is_unique
            for key in MEASURES:
                v = group[key].dropna()
                if v.empty:
                    continue
                q = v.quantile([0.025, 0.10, 0.5, 0.90, 0.975])
                # Two previously failed draws retained the donor. Preserve their
                # values without reporting a central uncertainty range from n=2.
                if len(v) < 40:
                    q.loc[[0.025, 0.10, 0.90, 0.975]] = np.nan
                tabs.append(
                    dict(
                        design=design,
                        policy=rule,
                        subset=subset,
                        metric=key,
                        n=len(v),
                        mean=v.mean(),
                        lo=q.iloc[0],
                        lower80=q.iloc[1],
                        median=q.iloc[2],
                        upper80=q.iloc[3],
                        hi=q.iloc[4],
                        sd=v.std(),
                        mcse_mean=v.std() / np.sqrt(len(v)),
                        minimum=v.min(),
                        maximum=v.max(),
                    )
                )
    return pd.DataFrame(tabs)


def verify_observed():
    # Recompute the score report from held-out probabilities and hard calls.
    from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score

    scores = read("scores")
    pred = read("predictions", True)
    indiv = read("animals")
    sel = read("selections")
    fold = read("assignments", True)
    info = read("design").set_index("run")
    assert len(scores) == 24 and len(indiv) == 112 and len(pred) == 4 * (232 + 69 + 69)
    assert len(sel) == (10 + 9) * 2 * 4 and len(fold) == 232 * 9 + 69 * 8
    assert not pred.duplicated(["design", "policy", "file"]).any()
    assert np.array_equal(pred.file, FILES[pred.row])
    assert np.array_equal(pred.label, LABELS[Y[pred.row]])
    assert np.array_equal(pred.animal, IDS[G[pred.row]])
    assert pred.prob_isolation.between(0, 1).all()
    d = pred.prob_isolation - pred.threshold
    assert ((d.abs() < 1e-13) | ((d > 0) == (pred.decision == LABELS[1]))).all()
    assert pred.loc[pred.policy == "constant", "prob_isolation"].eq(0.5).all()
    assert pred.loc[pred.policy == "constant", "decision"].eq(LABELS[0]).all()
    for (design, rule), p in pred.groupby(["design", "policy"]):
        keep = np.ones(len(G), bool) if design == "all" else G != D
        assert np.array_equal(p.row, np.flatnonzero(keep))
        yy = (p.label == LABELS[1]).astype(int).to_numpy()
        hh = (p.decision == LABELS[1]).astype(int).to_numpy()
        prob = p.prob_isolation.to_numpy()
        freqs = p.groupby("animal").animal.transform("size").to_numpy()
        saved = scores[(scores.design == design) & (scores.policy == rule)]
        individual = indiv[(indiv.design == design) & (indiv.policy == rule)]
        for animal in individual.itertuples():
            a = p.animal == animal.animal
            assert np.isclose(animal.balanced, balanced_accuracy_score(yy[a], hh[a]))
            assert np.isclose(animal.brier, 2 * np.mean((prob[a] - yy[a]) ** 2))
        for r in saved.itertuples():
            wt = 1 / freqs if r.weight == "animal" else np.ones(len(freqs))
            recall = recall_score(yy, hh, sample_weight=wt, average=None)
            np.testing.assert_allclose(
                [
                    r.f1,
                    r.brier,
                    r.recall_frustration,
                    r.recall_isolation,
                    r.balanced,
                    r.mean_ba,
                ],
                [
                    f1_score(yy, hh, sample_weight=wt, average="macro"),
                    2 * np.average((prob - yy) ** 2, weights=wt),
                    *recall,
                    balanced_accuracy_score(yy, hh, sample_weight=wt),
                    individual.balanced.mean(),
                ],
                atol=1e-12,
            )
    raw = pd.read_csv("results/UK_calls.csv").set_index("file").loc[FILES]
    assert raw.sha256.is_unique and raw.pcm_trim_sha256.is_unique
    assert np.array_equal(raw.animal_id, IDS[G]) and np.array_equal(
        raw.context, LABELS[Y]
    )
    for run, n in [("ten", 10), ("nine", 9)]:
        targets = IDS if n == 10 else np.delete(IDS, D)
        assert set(fold[fold.run == run].test_goat) == set(targets)
        assert info.at[run, "max_weighted_gap"] == 0
        seen = 0
        count = 0
        for target in targets:
            group = fold[(fold.run == run) & (fold.test_goat == target)]
            tr = np.flatnonzero(np.isin(IDS[G], targets) & (IDS[G] != target))
            assert np.array_equal(FILES[tr], group.file)
            assert np.array_equal(group.strict, group.animal)
            assert np.array_equal(IDS[G[tr]], group.animal)
            assert np.array_equal(LABELS[Y[tr]], group.label)
            strict, shuffled = fold_ids(tr, np.where(IDS == target)[0].item())
            assert np.array_equal(group.shuffled, IDS[shuffled])
            assert np.array_equal(group.strict, IDS[strict])
            for i in np.unique(strict):
                hold = shuffled == i
                seen += np.isin(G[tr][hold], G[tr][~hold]).sum()
                count += hold.sum()
            assert set(group.animal) == set(targets) - {target}
            for rule in POLICIES:
                sub = sel[
                    (sel.run == run) & (sel.test_goat == target) & (sel.policy == rule)
                ]
                assert sub.model.tolist() == s.MODELS and sub.selected.sum() == 1
                winner = sub.sort_values(
                    ["inner_f1", "inner_brier"], ascending=[False, True], kind="stable"
                ).iloc[0]
                assert int(winner.selected) == 1
                design = "all" if n == 10 else "without"
                rows = pred[
                    (pred.design == design)
                    & (pred.policy == rule)
                    & (pred.animal == target)
                ]
                assert (
                    len(rows) == winner.test_calls
                    and rows.threshold.eq(winner.threshold).all()
                )
        assert np.isclose(seen / count, info.at[run, "file_share"])
    a = pred[(pred.design == "all") & (pred.animal != 99030)].drop(columns="design")
    b = pred[pred.design == "with"].drop(columns="design")
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))
    # Repeat one observed training composition with only the target in the external test call.
    # This also checks that the strict cache never depends on additional excluded recordings.
    for n in [9, 10]:
        target, inner = 0, 1
        f = np.ones(N, dtype=int)
        f[D] = int(n == 10)
        f[[target, inner]] = 0
        train = np.flatnonzero(f[G])
        test = np.flatnonzero(G == inner)
        p, _ = predict(train, test, f, s.SEED)
        np.testing.assert_allclose(p, strict_fit(tuple(f))[:, test], atol=1e-12)


def check_engines():
    # Validate every outer prediction and each candidate probability in 19
    # observed fits against the public implementation, independently of resampling.
    import engines

    df = read("predictions", True)
    sel = read("selections")
    for run, n in [("ten", 10), ("nine", 9)]:
        freq = np.ones(N, dtype=int)
        freq[D] = int(n == 10)
        design = "all" if n == 10 else "without"
        for goat in np.flatnonzero(freq):
            tr = np.flatnonzero((freq[G] > 0) & (G != goat))
            te = np.flatnonzero(G == goat)
            a, t = predict(tr, te, freq, s.SEED + 3)
            b, u = engines.fast(X[tr], Y[tr], freq[G[tr]], X[te], 2, s.SEED + 3)
            assert t == u
            np.testing.assert_array_equal(a, b)
            for rule in POLICIES + ["logistic"]:
                if rule == "logistic":
                    j = 0
                else:
                    winner = sel[
                        (sel.run == run)
                        & (sel.test_goat == IDS[goat])
                        & (sel.policy == rule)
                        & (sel.selected == 1)
                    ]
                    j = s.MODELS.index(winner.model.item())
                    assert t == winner.outer_top_seven.item()
                scores = df[
                    (df.design == design)
                    & (df.policy == rule)
                    & (df.animal == IDS[goat])
                ].prob_isolation
                np.testing.assert_allclose(scores, a[j, :, 1], atol=1e-12, rtol=1e-12)


def verify_draws():
    info = read("draw_support").set_index("draw")
    vals = read("draws", True)
    choices = read("draw_choices", True)
    assert info.index.equals(OLD.index)
    assert np.array_equal(info.old_status, OLD.status)
    np.testing.assert_allclose(info.old_delta, OLD.delta_f1, equal_nan=True)
    assert (info.donor > 0).sum() == 167 and info.old_status.eq("ok").sum() == 165
    assert info.ten_status.eq("ok").all() and info.nine_status.eq("ok").all()
    assert not vals.duplicated(["draw", "design", "policy"]).any()
    assert len(vals) == 4 * (256 * 2 + 167)
    assert len(choices) == info.active.sum() * 2 - (info.donor > 0).sum()
    assert vals.loc[vals.policy == "constant", "brier"].eq(0.5).all()
    assert np.isfinite(vals[MEASURES]).all().all()
    assert not choices.duplicated(["draw", "run", "test_goat"]).any()
    assert (
        choices.strict_model.isin(s.MODELS).all()
        and choices.file_model.isin(s.MODELS).all()
    )
    for j, row in info.iterrows():
        freq = draw_counts(j)
        assert np.array_equal(freq, np.fromstring(row["counts"], sep=" ", dtype=int))
        assert row.donor == freq[D] and row.active == (freq > 0).sum()
        sub = choices[choices.draw == j]
        tests = vals[vals.draw == j]
        assert set(sub[sub.run == "ten"].test_goat) == set(IDS[freq > 0])
        assert set(sub[sub.run == "nine"].test_goat) == set(IDS[freq > 0]) - {99030}
        assert row.ten_min_inner_goats == row.active - 2
        assert row.nine_min_inner_goats == row.active - (freq[D] > 0) - 2
        assert 0 < row.nine_min_inner_class and 0 < row.ten_min_inner_class
        for d in ["all", "with", "without"] if row.donor > 0 else ["all", "without"]:
            z = tests[tests.design == d]
            assert list(z.policy) == METHODS
            eligible = (freq[G] > 0) & ((G != D) | (d == "all"))
            assert (
                z.calls.eq(eligible.sum()).all()
                and z.animals.eq(len(set(G[eligible]))).all()
            )
        for run in ["ten", "nine"]:
            counts = freq.copy()
            if run == "nine":
                counts[D] = 0
            drift = 0
            for target in np.flatnonzero(counts):
                tr = np.flatnonzero((counts[G] > 0) & (G != target))
                st, fl = fold_ids(tr, target)
                w = counts[G[tr]]
                a = np.bincount(2 * st + Y[tr], weights=w, minlength=2 * N)
                b = np.bincount(2 * fl + Y[tr], weights=w, minlength=2 * N)
                drift = max(drift, abs(a - b).max())
            assert row[run + "_max_weighted_gap"] == drift
        if row.donor == 0:
            np.testing.assert_allclose(
                tests[tests.design == "all"][MEASURES],
                tests[tests.design == "without"][MEASURES],
            )
    pd.testing.assert_frame_equal(
        read("ranges"), ranges(), check_dtype=False, rtol=1e-10, atol=1e-12
    )
    omissions = read("omissions")
    assert len(omissions) == 36 and set(omissions.omitted) == set(IDS) - {99030}
    assert omissions.animals.eq(8).all()
    # Reconstruct a draw that failed in A27 and a draw that saw 99030.
    for j in [
        info[info.donor == 0].active.idxmin(),
        info[info.donor > 0].active.idxmin(),
    ]:
        _, records, _ = one_draw(j)
        pd.testing.assert_frame_equal(
            vals[vals.draw == j].reset_index(drop=True),
            pd.DataFrame(records),
            check_dtype=False,
            atol=1e-11,
            rtol=1e-10,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument(
        "--reference",
        action="store_true",
        help="Use public forest estimators for every resample",
    )
    args = parser.parse_args()
    if not args.check:
        rerun(args.jobs, args.reference)
        save("ranges", ranges())
    verify_observed()
    if not args.reference:
        check_engines()
    verify_draws()
    print(
        "Verified all 19 observed outer folds, held-out scores, matching, 256 compositions, "
        "two public-API draw rechecks and nine omissions."
    )
