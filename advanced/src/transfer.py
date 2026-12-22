"""Retrospective analyses of within-animal transfer in OpenFARM.

Run from the repository root. See advanced/docs/transfer_plan.md.
"""

import argparse
import os
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"

import matplotlib as mpl

mpl.use("Agg")
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from sklearn.metrics import roc_auc_score

T = Path("advanced/tables")
P = Path("advanced/figures")
T.mkdir(exist_ok=True, parents=True)
P.mkdir(exist_ok=True, parents=True)
R = Path("extension/tables")
FEATURES = [
    "active_s",
    "amp_iqr_db",
    "amp_change_db",
    "zcr",
    "centroid_hz",
    "rolloff85_hz",
    "entropy",
    "flatness",
] + [f"mfcc{i:02}" for i in range(1, 7)]
D = len(FEATURES)
BOOT = 2000
MATCH = 50
SEED = 29741
MODELS = ("Rank", "Absolute")
MAP = {
    "Cow/cattle": {
        "Visual / full": ["VisualReunion", "FullSeparation"],
        "Physical": ["PhysicalReunion", "PhysicalSeparation"],
    },
    "Horse": {
        "Group": ["GroupReunion", "GroupSeparation"],
        "Individual": ["IndividualReunion", "IndividualSeparation"],
    },
    "Przewalski's horse": {
        "Food / separation": ["FoodAnticipation", "GroupSeparation"],
        "Interactions": ["AffiliativeInteractions", "AgonisticInteractions"],
    },
}


def path(name):
    return (
        T
        / f"transfer_{name}.csv{'.gz' if name in ['predictions', 'fits', 'draws', 'purge_draws'] else ''}"
    )


def put(name, x):
    target = path(name)
    table = pd.DataFrame(x)
    table.to_csv(
        target,
        index=False,
        float_format="%.15g",
        compression={"method": "gzip", "mtime": 0} if target.suffix == ".gz" else None,
    )
    return table


def read(name):
    return pd.read_csv(path(name), dtype={"animal_id": str})


def family(x):
    for suffix, tag in [
        ("Separation", "Separation"),
        ("Isolation", "Separation"),
        ("Reunion", "Reunion"),
        ("Food", "Food"),
    ]:
        if suffix in x:
            return tag
    return x


def load():
    x = pd.read_csv(R / "species_features.csv", dtype={"animal_id": str}).query("kept")
    m = pd.read_csv("results/Ungulate_manifest.csv", dtype={"animal_id": str})
    d = x.merge(m, on=["file", "species", "animal_id", "valence"], validate="1:1")
    assert (
        len(d) == 2592
        and d.sha256.is_unique
        and d.file.is_unique
        and d.species.nunique() == 7
    )
    assert (
        d.animal_id.notna().all() and d.groupby("context").valence.nunique().eq(1).all()
    )
    assert (
        d.valence.isin(["Positive", "Negative"]).all()
        and np.isfinite(d[FEATURES]).all().all()
    )
    d["label"] = d.valence.eq("Positive").astype(int)
    d["id"] = d.species + "|" + d.animal_id
    d["family"] = d.context.map(family)
    assert d.id.nunique() == 167 and d.context.nunique() == 15
    return d


def eligible(q, minimum=1):
    cells = (
        q.groupby(["id", "label"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=[0, 1], fill_value=0)
    )
    return q[q.id.isin(cells.index[cells.min(axis=1) >= minimum])]


def moments(q):
    """Per-animal moments of calls and all positive-minus-negative comparisons."""
    rows = []
    for _, a in q.groupby("id", sort=True):
        x = a[FEATURES].to_numpy()
        y = a.label.to_numpy()
        u = x[y == 1]
        v = x[y == 0]
        assert len(u) and len(v)
        p = u.mean(0)
        n = v.mean(0)
        m = (u.T @ u / len(u) + v.T @ v / len(v)) / 2
        h = 2 * m - np.outer(p, n) - np.outer(n, p)
        rows.append(np.r_[(p + n) / 2, p - n, m.ravel(), h.ravel()])
    return np.vstack(rows)


def fit(moment, weights, reg=0.1):
    """Solve both ridge problems in raw coordinates with training-only rescaling."""
    z = weights @ moment
    center = z[:, :D]
    delta = z[:, D : 2 * D]
    a, h = z[:, 2 * D :].reshape(len(z), 2, D, D).transpose(1, 0, 2, 3)
    cov = a - center[:, :, None] * center[:, None, :]
    penalty = reg * cov.diagonal(axis1=1, axis2=2)[:, :, None] * np.eye(D)
    assert np.all(penalty.diagonal(axis1=1, axis2=2) > 0)
    beta = np.linalg.solve(h + penalty, delta[..., None])[:, :, 0]
    gamma = np.linalg.solve(cov + penalty, (delta / 4)[..., None])[:, :, 0]
    return center, {"Rank": beta, "Absolute": gamma}


def groupweights(ids):
    species = np.array([tag.split("|")[0] for tag in ids])
    names, idx, count = np.unique(species, return_inverse=True, return_counts=True)
    return 1 / (len(names) * count[idx])


def learn(a, q, models, reg=0.1):
    names = sorted(a.id.unique())
    assert not set(names).intersection(q.id)
    center, coef = fit(moments(a), groupweights(names)[None, :], reg)
    x = q[FEATURES].to_numpy()
    return {model: ((x - center[0]) @ coef[model][0]) for model in models}


def auc(z):
    p = z.score.to_numpy()
    y = z.label.to_numpy()
    u = p[y == 1, None]
    v = p[None, y == 0]
    assert u.size and v.size
    return (u > v).mean() + 0.5 * (u == v).mean()


class Study:
    def __init__(self):
        self.pred = []
        self.fits = []

    def add(self, tr, te, strategy, trial=0, reg=0.1, models=("Rank",), scores=None):
        assert len(tr) and len(te) and te.species.nunique() == 1
        assert set(tr.id).isdisjoint(te.id) and set(tr.file).isdisjoint(te.file)
        if scores is None:
            scores = learn(tr, te, models, reg)
        key = len(self.fits)
        self.fits.append(
            {
                "fit": key,
                "strategy": strategy,
                "trial": trial,
                "reg": reg,
                "species": te.species.iloc[0],
                "train_species": tr.species.nunique(),
                "train_ids": tr.id.nunique(),
                "train_calls": len(tr),
                "test_ids": te.id.nunique(),
                "test_calls": len(te),
                "train_rows": " ".join(map(str, sorted(tr.index))),
            }
        )
        p = te[["file"]].copy()
        p["fit"] = key
        for model, val in scores.items():
            p[model] = val
        self.pred.append(
            p.melt(id_vars=["fit", "file"], var_name="model", value_name="score")
        )

    def save(self, d):
        fits = put("fits", self.fits)
        scores = put("predictions", pd.concat(self.pred))
        animal, stats = summarize(scores, fits, d)
        put("animal", animal)
        return put("scores", stats)


def summarize(scores, fits, d):
    z = scores.merge(
        fits[["fit", "strategy", "trial"]], on="fit", validate="m:1"
    ).merge(d[["file", "species", "animal_id", "label"]], on="file", validate="m:1")
    animal = []
    keys = ["strategy", "trial", "species", "model"]
    for k, q in z.groupby([*keys, "animal_id"]):
        assert q.file.is_unique
        animal.append([*k, len(q), q.label.sum(), auc(q)])
    a = pd.DataFrame(animal, columns=keys + ["animal_id", "calls", "positive", "auc"])
    b = a.groupby(keys, as_index=False).agg(
        test_ids=("animal_id", "size"), test_calls=("calls", "sum"), auc=("auc", "mean")
    )
    return a, b


def primary(study, d):
    q = eligible(d)
    assert q.id.nunique() == 104 and len(q) == 2147
    strict = eligible(d, 3)
    assert strict.id.nunique() == 71 and len(strict) == 1666
    previous = pd.read_csv(R / "species_transfer_predictions.csv")
    for strategy, sub, reg in [
        ("main", q, 0.1),
        ("three", strict, 0.1),
        ("omit", q[q.id != "Goat|99030"], 0.1),
        ("weak", q, 0.01),
        ("strong", q, 1.0),
    ]:
        for s, te in sub.groupby("species"):
            study.add(sub[sub.species != s], te, strategy, reg=reg, models=MODELS)
    # Earlier models were trained on all six species' calls, even those without
    # both labels per animal. Restrict only their test predictions here.
    for s, te in q.groupby("species"):
        old = (
            previous.loc[previous.species == s]
            .pivot(index="file", columns="model", values="p")
            .loc[te.file]
        )
        study.add(
            d[d.species != s], te, "phase13", scores={m: old[m].to_numpy() for m in old}
        )


def sample_weights(d):
    """Refit after drawing animals once per replicate, reusing that draw across all folds."""
    q = eligible(d)
    ids = sorted(q.id.unique())
    species = np.array([i.split("|")[0] for i in ids])
    names = np.unique(species)
    rng = np.random.default_rng(SEED)
    weights = np.zeros((BOOT + 1, len(ids)))
    for s in names:
        mask = species == s
        n = mask.sum()
        weights[0, mask] = 1 / n
        weights[1:, mask] = rng.multinomial(n, np.full(n, 1 / n), size=BOOT) / n
    return q, ids, species, names, weights


def bootstrap(d):
    q, ids, species, names, weights = sample_weights(d)
    moments_by_id = moments(q)
    values = []
    for s in names:
        target = species == s
        w = weights[:, ~target] / (len(names) - 1)
        _, beta = fit(moments_by_id[~target], w)
        hold = np.zeros((BOOT + 1, 2))
        for i in np.flatnonzero(target):
            a = q.loc[q.id == ids[i]]
            X = a[FEATURES].to_numpy()
            y = a.label.to_numpy()
            diff = (X[y == 1, None] - X[None, y == 0]).reshape(-1, D)
            for k, model in enumerate(MODELS):
                for lo in range(0, len(hold), 150):
                    chunk = slice(lo, lo + 150)
                    scores = diff @ beta[model][chunk].T
                    hold[chunk, k] += weights[chunk, i] * (
                        (scores > 0).mean(0) + 0.5 * (scores == 0).mean(0)
                    )
        values.append(
            pd.DataFrame(
                {
                    "draw": np.arange(BOOT + 1),
                    "species": s,
                    "rank_auc": hold[:, 0],
                    "absolute_auc": hold[:, 1],
                    "gain": hold[:, 0] - hold[:, 1],
                }
            )
        )
    b = pd.concat(values)
    pooled = b.groupby("draw", as_index=False)[
        ["rank_auc", "absolute_auc", "gain"]
    ].mean()
    pooled["species"] = "Seven-species mean"
    return pd.concat([b, pooled], ignore_index=True)


def intervals(b):
    results = []
    for s, u in b.groupby("species"):
        for metric in ["rank_auc", "absolute_auc", "gain"]:
            point = u.loc[u.draw == 0, metric].item()
            dist = u.loc[u.draw > 0, metric]
            results.append(
                [s, metric, point, dist.mean(), *dist.quantile([0.025, 0.975]).tolist()]
            )
    return pd.DataFrame(
        results, columns=["species", "metric", "point", "draw_mean", "lo", "hi"]
    )


def removal(study, d):
    rng = np.random.default_rng(SEED + 1)
    rows = []
    for s, te in eligible(d).groupby("species"):
        base = d[d.species != s]
        for col in ["context", "family"]:
            # Use ALL target context codes, including target IDs with only one label.
            target = d[d.species == s][col].unique()
            rem = base[~base[col].isin(target)]
            a = eligible(rem)
            loss = set(base[col].unique()) & set(target)
            groups = base.groupby(["id", "label"]).groups
            quotas = [
                (np.array(groups[k]), len(h)) for k, h in a.groupby(["id", "label"])
            ]
            changed = {base.id.loc[ix[0]] for ix, n in quotas if len(ix) > n}
            rows.append(
                {
                    "species": s,
                    "mode": col,
                    "excluded": " ".join(sorted(target)),
                    "found": " ".join(sorted(loss)) or "-",
                    "surviving_calls": len(rem),
                    "surviving_positive": rem.label.sum(),
                    "train_calls": len(a),
                    "train_species": a.species.nunique(),
                    "train_ids": a.id.nunique(),
                    "exchangeable_ids": len(changed),
                }
            )
            if not len(a):
                continue
            study.add(a, te, col)
            for trial in range(1, (MATCH if changed else 1) + 1):
                sample = np.concatenate(
                    [
                        rng.choice(ix, n, replace=False) if len(ix) > n else ix
                        for ix, n in quotas
                    ]
                )
                tr = base.loc[sorted(sample)]
                study.add(tr, te, col + "_match", trial=trial)
    return pd.DataFrame(rows)


def purge_summary(scores, b):
    table = b.copy()
    m = scores[(scores.strategy == "main") & (scores.model == "Rank")].set_index(
        "species"
    )

    def calc(r):
        z = scores[(scores.model == "Rank") & (scores.species == r.species)]
        x = z[z.strategy == r.mode]
        c = z[z.strategy == r.mode + "_match"]
        if not len(x):
            return [m.auc.loc[r.species], np.nan, np.nan, np.nan, np.nan, np.nan, 0]
        return [
            m.auc.loc[r.species],
            x.auc.item(),
            c.auc.mean(),
            x.auc.item() - c.auc.mean(),
            c.auc.min(),
            c.auc.max(),
            len(c),
        ]

    extra = pd.DataFrame(
        [calc(row) for row in table.itertuples()],
        columns=[
            "baseline",
            "purged",
            "matched",
            "difference",
            "match_min",
            "match_max",
            "controls",
        ],
    )
    return pd.concat([table, extra], axis=1)


def protocols(study, d):
    rows = []
    for s, items in MAP.items():
        labels = list(items)
        available = {
            tag: eligible(d[(d.species == s) & d.context.isin(tokens)])
            for tag, tokens in items.items()
        }
        for i, tag in enumerate(labels):
            other = labels[1 - i]
            name = other + " to " + tag
            tgt = available[tag]
            for who, te in tgt.groupby("id"):
                for kind, train_group in [("cross", other), ("same", tag)]:
                    u = available[train_group]
                    tr = u[u.id != who]
                    if len(tr):
                        study.add(tr, te, "protocol_" + kind, trial=i)
                    rows.append(
                        {
                            "species": s,
                            "trial": i,
                            "comparison": name,
                            "arm": kind,
                            "animal_id": te.animal_id.iloc[0],
                            "source": train_group,
                            "target": tag,
                            "train_ids": tr.id.nunique(),
                            "train_calls": len(tr),
                            "test_calls": len(te),
                        }
                    )
    return pd.DataFrame(rows)


def protocol_summary(animals, rows):
    q = animals[animals.strategy.str.startswith("protocol_")].copy()
    q["arm"] = q.strategy.str.split("_").str[-1]
    fields = ["species", "animal_id", "trial", "arm"]
    w = rows.merge(q[fields + ["auc"]], on=fields, how="left", validate="1:1")
    ans = []
    for (s, j), z in w.groupby(["species", "trial"]):
        a = z.pivot(index="animal_id", columns="arm", values="auc").dropna()
        cross = z[z.arm == "cross"]
        ans.append(
            {
                "species": s,
                "trial": j,
                "comparison": z.comparison.iloc[0],
                "ids_available": len(cross),
                "ids_paired": len(a),
                "test_calls": cross[cross.animal_id.isin(a.index)].test_calls.sum(),
                "train_cross_min": cross.train_ids.min(),
                "train_cross_max": cross.train_ids.max(),
                "train_same_min": z[z.arm == "same"].train_ids.min(),
                "cross": a["cross"].mean(),
                "same": a["same"].mean(),
                "difference": (a["cross"] - a["same"]).mean(),
            }
        )
    return pd.DataFrame(ans)


def sensitivity(stats):
    rows = []
    for (arm, model), q in stats[
        stats.strategy.isin(["main", "omit", "weak", "strong", "three", "phase13"])
    ].groupby(["strategy", "model"]):
        rows.append(
            {
                "strategy": arm,
                "model": model,
                "ids": q.test_ids.sum(),
                "calls": q.test_calls.sum(),
                "species": len(q),
                "auc": q.auc.mean(),
            }
        )
    return pd.DataFrame(rows)


def run():
    d = load()
    context = d.groupby(
        ["species", "context", "family", "valence"], as_index=False
    ).agg(calls=("file", "size"), ids=("animal_id", "nunique"))
    put("contexts", context)
    put(
        "cohort",
        d[["file", "species", "animal_id", "context", "label", "family"]].assign(
            row=d.index,
            paired=d.index.isin(eligible(d).index),
            three=d.index.isin(eligible(d, 3).index),
        ),
    )
    study = Study()
    primary(study, d)
    print("Main fits done", flush=True)
    b = put("draws", bootstrap(d))
    ci = put("intervals", intervals(b))
    print(ci.round(4).to_string(index=False), flush=True)
    r = removal(study, d)
    proto = put("protocol_folds", protocols(study, d))
    stats = study.save(d)
    print(
        put("sensitivity", sensitivity(stats)).round(4).to_string(index=False),
        flush=True,
    )
    print(
        put("purge", purge_summary(stats, r)).round(4).to_string(index=False),
        flush=True,
    )
    print(
        put("protocol", protocol_summary(read("animal"), proto))
        .round(4)
        .to_string(index=False),
        flush=True,
    )
    posthoc()


def verify():
    d = load()
    m = read("cohort")
    eq = np.testing.assert_allclose
    assert m.row.tolist() == d.index.tolist()
    pd.testing.assert_frame_equal(
        m[d[["file", "species", "animal_id", "context", "label", "family"]].columns],
        d[["file", "species", "animal_id", "context", "label", "family"]],
    )
    assert np.array_equal(m.paired, d.index.isin(eligible(d).index))
    assert np.array_equal(m.three, d.index.isin(eligible(d, 3).index))
    assert d.sha256.nunique() == 2592
    fits = read("fits")
    pred = read("predictions")
    s = read("scores")
    animals = read("animal")
    p, g = summarize(pred, fits, d)

    def same(a, b):
        pd.testing.assert_frame_equal(a, b, rtol=1e-9, atol=1e-9, check_dtype=False)

    same(p, animals)
    same(g, s)
    same(sensitivity(s), read("sensitivity"))
    same(protocol_summary(animals, read("protocol_folds")), read("protocol"))
    b = read("draws")
    assert all(b.groupby("species").size() == BOOT + 1)
    assert b.groupby("draw").size().eq(8).all()
    same(intervals(b), read("intervals"))
    phase20 = b.query("draw==0 and species!='Seven-species mean'").set_index("species")
    for key, col in zip(MODELS, ["rank_auc", "absolute_auc"]):
        same_series = s[(s.strategy == "main") & (s.model == key)].set_index("species")
        eq(phase20[col], same_series.auc.loc[phase20.index], rtol=1e-9)
    purge = read("purge")
    same(
        purge_summary(
            s,
            purge.drop(
                columns=[
                    "baseline",
                    "purged",
                    "matched",
                    "difference",
                    "match_min",
                    "match_max",
                    "controls",
                ]
            ),
        ),
        purge,
    )
    assert not pred.duplicated(["fit", "file", "model"]).any()
    assert set(pred.fit) == set(fits.fit)
    assert np.isfinite(pred.score).all()
    lookup = d.reset_index().set_index("file")
    predicted = {k: v for k, v in pred.groupby("fit")}
    quota = {}
    for r in fits.itertuples():
        tr = d.loc[[int(i) for i in r.train_rows.split()]]
        test = predicted[r.fit]
        te = lookup.loc[test.file.unique()]
        assert (
            len(tr) == r.train_calls and tr.file.is_unique and len(te) == r.test_calls
        )
        assert te.species.eq(r.species).all() and not set(tr.id) & set(te.id)
        assert te.id.nunique() == r.test_ids and tr.id.nunique() == r.train_ids
        assert te.groupby("id").label.nunique().min() == 2
        if r.strategy != "phase13":
            assert tr.groupby("id").label.nunique().min() == 2
        if r.strategy.startswith("protocol_"):
            assert tr.species.eq(r.species).all()
            if r.strategy.endswith("cross"):
                assert not set(tr.context) & set(te.context)
            else:
                assert set(tr.context) == set(te.context)
        else:
            assert r.species not in set(tr.species)
        if r.strategy in ["context", "family"]:
            assert set(tr[r.strategy]).isdisjoint(d[d.species == r.species][r.strategy])
            quota[(r.strategy, r.species)] = tr.groupby(["id", "label"]).size()
        if r.strategy.endswith("_match"):
            assert (
                tr.groupby(["id", "label"])
                .size()
                .equals(quota[(r.strategy.split("_")[0], r.species)])
            )
        if r.strategy == "main":
            # Independent check by explicit differences, without the moment shortcut.
            x = tr[FEATURES].to_numpy()
            w = 1 / tr.groupby(["id", "label"]).file.transform("size").to_numpy()
            w /= tr.groupby("species").id.transform("nunique").to_numpy()
            w /= w.sum()
            center = w @ x
            sd = np.sqrt(w @ (x - center) ** 2)
            z = (x - center) / sd
            coef = np.linalg.solve(
                (z.T * w) @ z + 0.1 * np.eye(D), (z.T * w) @ (tr.label.to_numpy() - 0.5)
            )
            diff = []
            weights = []
            for _, a in tr.groupby("id"):
                u = (a[FEATURES].to_numpy() - center) / sd
                y = a.label.to_numpy()
                pair = (u[y == 1, None] - u[None, y == 0]).reshape(-1, D)
                diff.append(pair)
                weights.extend(
                    [
                        1
                        / (
                            len(pair)
                            * tr[tr.species == a.species.iloc[0]].id.nunique()
                            * 6
                        )
                    ]
                    * len(pair)
                )
            A = np.concatenate(diff)
            wb = np.array(weights)
            beta = np.linalg.solve((A.T * wb) @ A + 0.1 * np.eye(D), A.T @ wb)
            for key, v in zip(MODELS, [beta, coef]):
                a = test[test.model == key]
                observed = lookup.loc[a.file]
                eq(
                    (observed[FEATURES].to_numpy() - center) / sd @ v,
                    a.score,
                    atol=1e-9,
                )
                ref = animals[
                    (animals.strategy == "main")
                    & (animals.species == r.species)
                    & (animals.model == key)
                ].set_index("animal_id")
                for who, h in observed.assign(score=a.score.to_numpy()).groupby(
                    "animal_id"
                ):
                    eq(roc_auc_score(h.label, h.score), ref.auc.loc[who], atol=1e-10)
    assert len(quota) == sum(purge.train_ids > 0)
    bx = read("purge_draws")
    assert bx.groupby("species").size().eq(BOOT + 1).all()
    assert len(bx) == 7 * (BOOT + 1) and not bx[["draw", "species"]].duplicated().any()
    same(aggregate_purge(bx), read("purge_intervals"))
    eq(bx.excluded_auc - bx.rank_auc, bx.change, atol=1e-10)
    eq(bx.excluded_auc - bx.matched_auc, bx.matched_change, atol=1e-10)
    eq(bx.rank_auc, b[b.species != "Seven-species mean"].rank_auc, atol=1e-10)
    exact = purge[purge["mode"] == "context"].set_index("species")
    points = bx[bx.draw == 0].set_index("species").loc[exact.index]
    eq(points.excluded_auc, exact.purged, atol=1e-10)
    eq(points.matched_auc, exact.matched, atol=1e-10)
    assert (bx.active_species >= 1).all()
    assert not purge[purge.train_ids == 0].purged.notna().any()
    assert all(animals[animals.strategy == "main"].groupby("model").size() == 104)
    print(
        f"Checked {len(fits):,} training assignments, {len(pred):,} held-out scores, all animal AUCs, direct pair solutions and {BOOT:,} recorded refit summaries."
    )


def aggregate_purge(z):
    groups = []
    for tag, rows in [
        ("all seven", z),
        ("six targets", z[z.species != "Przewalski's horse"]),
    ]:
        group = rows.groupby("draw")[
            ["rank_auc", "excluded_auc", "matched_auc", "change", "matched_change"]
        ].mean()
        for metric in group:
            draws = group.loc[1:, metric]
            groups.append(
                [
                    tag,
                    metric,
                    group.loc[0, metric],
                    draws.mean(),
                    *draws.quantile([0.025, 0.975]).tolist(),
                ]
            )
    return pd.DataFrame(
        groups, columns=["targets", "metric", "point", "mean", "lo", "hi"]
    )


def posthoc():
    q, ids, species, names, weights = sample_weights(load())
    fits = read("fits")
    b = read("draws")
    frames = []
    for s in names:
        rows = fits[
            (fits.species == s) & fits.strategy.isin(["context", "context_match"])
        ].sort_values("trial")
        tr = q.loc[list(map(int, rows.iloc[0].train_rows.split()))]
        trids = sorted(tr.id.unique())
        col = np.array([ids.index(who) for who in trids])
        w = weights[:, col].copy()
        n_active = np.zeros(len(w), int)
        for source in np.unique(species[col]):
            ix = species[col] == source
            total = w[:, ix].sum(1)
            n_active += total > 0
            w[:, ix] /= np.where(total > 0, total, 1)[:, None]
        assert n_active.min() > 0
        w /= n_active[:, None]
        te = q[q.species == s]
        comparisons = []
        for who, animal in te.groupby("id"):
            i = ids.index(who)
            y = animal.label.to_numpy()
            x = animal[FEATURES].to_numpy()
            v = (x[y == 1, None] - x[None, y == 0]).reshape(-1, D)
            comparisons.append((i, v))
        aucs = []
        for fitrow in rows.itertuples():
            train = q.loc[list(map(int, fitrow.train_rows.split()))]
            assert sorted(train.id.unique()) == trids
            _, beta = fit(moments(train), w)
            hold = np.zeros(len(w))
            for i, v in comparisons:
                for lo in range(0, len(w), 180):
                    z = slice(lo, lo + 180)
                    out = v @ beta["Rank"][z].T
                    hold[z] += weights[z, i] * (
                        (out > 0).mean(0) + 0.5 * (out == 0).mean(0)
                    )
            aucs.append(hold)
        v = b[b.species == s][["species", "draw", "rank_auc"]].reset_index(drop=True)
        v["active_species"] = n_active
        v["excluded_auc"] = aucs[0]
        v["matched_auc"] = np.mean(aucs[1:], axis=0)
        v["change"] = v.excluded_auc - v.rank_auc
        v["matched_change"] = v.excluded_auc - v.matched_auc
        frames.append(v)
        print(s, len(rows), np.sum(n_active < n_active[0]), flush=True)
    b = put("purge_draws", pd.concat(frames))
    print(
        put("purge_intervals", aggregate_purge(b)).round(4).to_string(index=False),
        flush=True,
    )


NAVY = "#112F47"
TEAL = "#007565"
BLUE = "#315BA6"
RUST = "#B44722"
MUTED = "#48647A"
CLOUD = "#D5E3E9"
LIGHT = "#EFF5F7"
TOTAL = "Seven-species mean"
NAMES = {
    "Cow/cattle": "Cattle",
    "Goat": "Goat",
    "Horse": "Horse",
    "Pig": "Pig",
    "Przewalski's horse": "Przewalski’s horse",
    "Sheep": "Sheep",
    "Wild boar": "Wild boar",
    TOTAL: "Equal-species mean",
}


def page(title, sub, note):
    f = plt.figure(figsize=(11.25, 5.5))
    f.text(0.034, 0.91, title, color=NAVY, fontsize=17.5, fontweight="bold")
    f.text(0.034, 0.84, sub, fontsize=10.4, color=MUTED)
    f.text(0.034, 0.042, note, fontsize=9.4, color=MUTED)
    return f


def ax(f, start, width, title, labels, lo, hi, unit, ref=None, top=0.71, bottom=0.18):
    a = f.add_axes([start, bottom, width, top - bottom])
    a.set_yticks(range(len(labels)), labels)
    a.set_ylim(len(labels) - 0.48, -0.52)
    a.set_xlim(lo, hi)
    a.set_title(title, fontsize=11, weight="bold", loc="left", pad=9)
    a.set_xlabel(unit, labelpad=6)
    a.grid(axis="x", linewidth=0.65, color=CLOUD)
    if ref is not None:
        a.axvline(ref, color=MUTED, linewidth=1, ls="--")
    return a


def export(f, stem):
    f.canvas.draw()
    r = f.canvas.get_renderer()
    for txt in f.texts:
        z = txt.get_window_extent(r)
        assert z.x1 < f.bbox.x1 and z.x0 > 0, (stem, txt.get_text(), z)
    f.savefig(P / (stem + ".png"), dpi=170)
    f.savefig(P / (stem + ".pdf"), metadata={"CreationDate": None})
    plt.close(f)


def legend(f, groups, start=0.18, y=0.811):
    shapes = [
        Line2D([], [], marker=sh, color=c, lw=0, ms=7, label=label)
        for label, c, sh in groups
    ]
    f.legend(
        handles=shapes,
        loc="upper left",
        bbox_to_anchor=(start, y),
        ncol=len(groups),
        fontsize=9.7,
        frameon=False,
        borderaxespad=0,
        handletextpad=0.3,
        columnspacing=2,
    )


def plots():
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": NAVY,
            "axes.labelcolor": NAVY,
            "xtick.color": MUTED,
            "ytick.color": NAVY,
            "axes.edgecolor": CLOUD,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "pdf.fonttype": 42,
            "ytick.major.size": 0,
            "xtick.major.size": 3,
        }
    )
    cohort = read("cohort")
    order = list(NAMES)[:-1]
    animals = cohort.drop_duplicates(["species", "animal_id"])
    b = (
        animals.groupby("species")
        .agg(
            total=("animal_id", "size"),
            paired=("paired", "sum"),
            strict=("three", "sum"),
        )
        .loc[order]
    )
    labels = [NAMES[k] for k in order]
    y = np.arange(len(order))
    f = page(
        "Which animals contribute to a within-animal test?",
        "Of 167 animal IDs, 104 have both valence labels. Requiring at least three calls per label leaves 71 animals.",
        "Eligibility depends on the recorded labels. The more restrictive cohort includes just two Przewalski’s horses.",
    )
    a = ax(
        f,
        0.188,
        0.751,
        "Animal coverage by species",
        labels,
        0,
        37,
        "Animals",
        top=0.64,
    )
    for j, (col, color) in enumerate(
        [("strict", TEAL), ("paired", BLUE), ("total", CLOUD)]
    ):
        width = b[col].to_numpy() - (
            b[["strict", "paired"][j - 1]].to_numpy() if j else 0
        )
        left = b[col].to_numpy() - width
        a.barh(y, width, left=left, color=color, height=0.64)
        for i, (v, z) in enumerate(zip(left, width)):
            if z > 0:
                a.text(
                    v + z / 2,
                    i,
                    str(z),
                    ha="center",
                    va="center",
                    fontsize=9.5,
                    weight="bold",
                    color=NAVY if j == 2 else "white",
                )
    legend(
        f,
        [
            ("Three or more per label", TEAL, "s"),
            ("One or two for at least one label", BLUE, "s"),
            ("Only one label", CLOUD, "s"),
        ],
        0.181,
    )
    export(f, "05_transfer_cohort")
    z = read("intervals")
    f = page(
        "Can a model rank two calls from a new species?",
        "We score positive versus negative calls within each animal. The paired and absolute regressions train on exactly the same animals.",
        "Bars show central 95% ranges from 2,000 animal resamples with complete refits. The seven species and their protocols stay fixed.",
    )
    tags = order + [TOTAL]
    y = np.arange(8)
    left = ax(
        f,
        0.187,
        0.394,
        "Within-animal ranking",
        [NAMES[k] for k in tags],
        0.18,
        1.01,
        "AUC",
        0.5,
        top=0.64,
    )
    right = ax(
        f,
        0.649,
        0.31,
        "Paired minus absolute",
        [""] * 8,
        -0.17,
        0.33,
        "AUC difference",
        0,
        top=0.64,
    )
    for a in (left, right):
        a.axhspan(6.55, 7.45, color=LIGHT, zorder=-1)
    for m, a, shift, col, marker in [
        ("rank_auc", left, -0.13, TEAL, "o"),
        ("absolute_auc", left, 0.13, BLUE, "D"),
        ("gain", right, 0, RUST, "o"),
    ]:
        q = z[z.metric == m].set_index("species").loc[tags]
        a.hlines(y + shift, q.lo, q.hi, lw=1.6, color=col)
        a.scatter(
            q.point,
            y + shift,
            color=col,
            marker=marker,
            edgecolor="white",
            s=37,
            linewidth=0.5,
            zorder=3,
        )
    legend(
        f,
        [
            ("Paired ranker", TEAL, "o"),
            ("Absolute regression", BLUE, "D"),
            ("Difference", RUST, "o"),
        ],
        0.179,
    )
    export(f, "06_transfer_ranking")
    q = read("sensitivity")
    f = page(
        "The ranking advantage changes with eligibility",
        "Each row gives the mean of seven held-species AUCs. Each animal has equal influence within its species.",
        "Varying the ridge penalty changes both fits. Omitting goat 99030 removes 217 calls. The stricter cohort has 71 animals and 1,666 calls.",
    )
    specs = ["main", "three", "omit", "weak", "strong"]
    vals = (
        q[q.strategy.isin(specs)]
        .pivot(index="strategy", columns="model", values="auc")
        .loc[specs]
    )
    a = ax(
        f,
        0.276,
        0.426,
        "Ranking performance",
        [
            "Main analysis",
            "At least three per label",
            "Excluding goat 99030",
            "Ridge penalty 0.01",
            "Ridge penalty 1.0",
        ],
        0.55,
        0.64,
        "Mean within-animal AUC",
        top=0.647,
    )
    g = ax(
        f,
        0.77,
        0.186,
        "Paired minus absolute",
        [""] * 5,
        -2,
        3,
        "AUC points (×100)",
        0,
        top=0.647,
    )
    y = np.arange(len(vals))
    a.hlines(y, vals.Rank, vals.Absolute, color=CLOUD, lw=3)
    for key, col, marker, v in [
        ("Rank", TEAL, "o", -0.20),
        ("Absolute", BLUE, "D", 0.21),
    ]:
        a.scatter(vals[key], y, s=58, color=col, marker=marker, zorder=3)
        for i, t in enumerate(vals[key]):
            a.text(
                t,
                i + v,
                f"{t:.3f}",
                ha="center",
                va="bottom" if v < 0 else "top",
                color=col,
                fontsize=9.4,
            )
    delta = 100 * (vals.Rank - vals.Absolute)
    g.barh(y, delta, height=0.35, color=[TEAL if t > 0 else RUST for t in delta])
    for i, t in enumerate(delta):
        g.text(
            t + (0.07 if t >= 0 else -0.07),
            i,
            f"{t:+.2f}",
            ha="left" if t >= 0 else "right",
            va="center",
            size=9.3,
        )
    legend(f, [("Paired ranker", TEAL, "o"), ("Absolute regression", BLUE, "D")], 0.269)
    export(f, "07_transfer_sensitivity")
    t = read("purge")
    q = t[t["mode"] == "context"].set_index("species").loc[order]
    f = page(
        "Withholding the species and its exact context codes",
        "All 15 context codes map to a single valence each. Controls retain the same source animals and per-label counts as the exclusion.",
        "Cattle share no exact codes. For wild boar, exclusion removes whole training animals. Neither comparison has alternative within-animal subsets.",
    )
    y = np.arange(len(q))
    a = ax(
        f,
        0.187,
        0.432,
        "Held-species score",
        labels,
        0.2,
        0.9,
        "Within-animal AUC",
        0.5,
        top=0.644,
    )
    g = ax(
        f,
        0.696,
        0.266,
        "Training eligibility",
        [""] * len(y),
        0,
        106,
        "Paired animals",
        top=0.644,
    )
    a.hlines(y, q.baseline, q.purged, color=CLOUD, lw=2.5)
    a.scatter(q.baseline, y, s=44, color=BLUE, marker="D", zorder=2)
    a.scatter(q.purged, y, s=40, color=RUST, zorder=3)
    a.scatter(q.matched, y + 0.186, s=47, color=TEAL, marker="^", zorder=4)
    g.barh(y, 104 - b.paired, height=0.58, color=CLOUD)
    g.barh(y, q.train_ids, height=0.58, color=TEAL)
    for i, v in enumerate(q.train_ids):
        g.text(
            v - 1.9, i, str(v), color="white", weight="bold", va="center", ha="right"
        )
    legend(
        f,
        [
            ("Species only", BLUE, "D"),
            ("Species and codes", RUST, "o"),
            ("Matched control", TEAL, "^"),
            ("Eligible before exclusion", CLOUD, "s"),
            ("After", TEAL, "s"),
        ],
        0.111,
    )
    export(f, "08_transfer_exclusion")
    f = page(
        "Broader exclusions can leave no trainable contrast",
        "We group food-related conditions, separations including isolation, and reunions. Each point uses the same test animals as before.",
        "For Przewalski’s horse only 192 positive-labelled training calls remain. The other six targets train on just two or three source species each.",
    )
    q = t[t["mode"] == "family"].set_index("species").loc[order]
    a = ax(
        f,
        0.188,
        0.436,
        "Held-species score",
        labels,
        0.18,
        0.9,
        "Within-animal AUC",
        0.5,
        top=0.644,
    )
    g = ax(
        f,
        0.691,
        0.27,
        "Remaining training support",
        [""] * len(y),
        0,
        62,
        "Animals with both labels",
        top=0.644,
    )
    a.hlines(y, q.baseline, q.purged, color=CLOUD, lw=2.5)
    a.scatter(q.baseline, y, s=44, color=BLUE, marker="D", zorder=3)
    a.scatter(q.purged, y, s=40, color=RUST, zorder=4)
    a.scatter(q.matched, y + 0.18, s=46, color=TEAL, marker="^", zorder=4)
    a.text(0.205, 4, "No paired source animals", color=RUST, va="center", fontsize=9.2)
    g.barh(y, q.train_ids, height=0.55, color=TEAL)
    for i, r in enumerate(q.itertuples()):
        g.text(
            r.train_ids + 1,
            i,
            f"{r.train_ids} IDs",
            va="center",
            fontsize=9.1,
            color=RUST if not r.train_ids else NAVY,
        )
    legend(
        f,
        [
            ("Species only", BLUE, "D"),
            ("Species and context families", RUST, "o"),
            ("Matched control", TEAL, "^"),
        ],
        0.18,
    )
    export(f, "09_transfer_families")
    f = page(
        "Does a contrast transfer across procedures?",
        "Training excludes each test animal. The comparison fit uses other animals under the target procedure. Both arms use the same test calls.",
        "Rows give training → test procedures. Animal counts differ between training arms. The final two rows include fits with only one or two training animals.",
    )
    q = read("protocol")
    names = [
        "Cattle   Physical → visual / full",
        "Cattle   Visual / full → physical",
        "Horse   Individual → group",
        "Horse   Group → individual",
        "Przewalski   Interactions → food / separation",
        "Przewalski   Food / separation → interactions",
    ]
    a = ax(
        f,
        0.387,
        0.45,
        "Within-animal ranking",
        names,
        0.13,
        1.031,
        "Held-animal AUC",
        0.5,
        top=0.644,
    )
    y = np.arange(6)
    a.axhspan(3.52, 5.48, color=LIGHT, zorder=-1)
    a.hlines(y, q["same"], q["cross"], color=CLOUD, lw=3)
    a.scatter(q["same"], y, s=48, color=BLUE, marker="D", zorder=3)
    a.scatter(q["cross"], y, s=45, color=RUST, zorder=4)
    for i, n in enumerate(q.ids_paired):
        a.text(1.12, i, str(n), fontsize=10, weight="bold", ha="center", va="center")
    f.text(0.882, 0.666, "Test IDs", fontsize=10.2, weight="bold", ha="center")
    legend(f, [("Other procedure", RUST, "o"), ("Same procedure", BLUE, "D")], 0.38)
    export(f, "10_transfer_procedures")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    opt = cli.add_mutually_exclusive_group()
    opt.add_argument(
        "--plots",
        action="store_true",
        help="Regenerate plots from the published tables",
    )
    opt.add_argument(
        "--check",
        action="store_true",
        help="Verify assignments and recompute held scores",
    )
    args = cli.parse_args()
    if not (args.plots or args.check):
        run()
    if not args.plots:
        verify()
    if not args.check:
        plots()
