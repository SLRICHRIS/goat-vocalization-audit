"""Italian numerical order and context identifiability. Run from the repository root."""

import argparse
import itertools
import os
import sys
from pathlib import Path

for key in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy.optimize import linprog
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path("extension/src").resolve()))
from design import PANEL, source

T = Path("advanced/tables")
P = Path("advanced/figures")
SEED = 194722
N = 999
RADII = (0, 1, 2, 5, 10, 20)
COLS = ["context", "prefix", "files"]
FAMILIES = {
    "All": np.arange(14),
    "Duration and level": np.arange(3),
    "Spectrum": np.arange(3, 8),
    "MFCC": np.arange(8, 14),
}


def put(name, df, compress=False):
    a = pd.DataFrame(df)
    a.to_csv(
        T / ("order_" + name + (".csv.gz" if compress else ".csv")),
        index=False,
        float_format="%.12g",
        compression={"method": "gzip", "mtime": 0} if compress else None,
    )
    return a


def get(name):
    return pd.read_csv(T / ("order_" + name + ".csv"))


def load():
    d = source()
    m = (
        pd.read_csv("followup/tables/metadata_inputs.csv")
        .query("country=='IT'")
        .sort_values("row")
    )
    assert np.array_equal(m.basename, d.file.str.split("/").str[-1])
    assert np.array_equal(m.context, d.context)
    d["number"] = m.number.to_numpy(dtype=np.int64)
    d["batch"] = m.batch.to_numpy()
    d["prefix"] = d.batch.str.split("-").str[0]
    d = d[d.groupby("group").context.transform("nunique") == 1].copy()
    assert len(d) == 4142 and d.groupby("group").number.nunique().max() == 1
    g = d.groupby("number", sort=True)
    assert g.prefix.nunique().max() == g.context.nunique().max() == 1
    q = (
        g[["prefix", "context"]]
        .first()
        .join(g[PANEL].median())
        .join(g.size().rename("files"))
        .reset_index()
    )
    assert len(q) == 846 and np.isfinite(q[PANEL]).all().all()
    q.insert(0, "rank", np.arange(1, len(q) + 1))
    q["y"] = pd.Categorical(q.context).codes.astype(int)
    return d, q


def scalar(y, p):
    a = np.bincount(y * 8 + p, minlength=64).reshape(8, 8)
    return (2 * a.diagonal() / (a.sum(0) + a.sum(1))).mean()


def generators(q):
    """A fold holds exactly one test token. Keep training composition fixed over radius."""
    y = q.y.to_numpy()
    target = np.eye(8)[y]
    ix = np.arange(len(q))
    dist = np.abs(ix[:, None] - ix)
    cell = pd.get_dummies(pd.MultiIndex.from_frame(q[COLS]).to_flat_index()).to_numpy(
        dtype=np.int32
    )
    labels = np.argmax(cell, axis=1)
    groups = list(q.groupby(COLS).indices.values())
    for cap, rad in [(20, RADII), (40, (0, 40))]:
        held = dist <= cap
        count = (~held) @ target
        supported = count.min(1) >= 8
        assert supported.sum() == (846 if cap == 20 else 738)
        budget = held.astype(np.int32) @ cell
        # The ordering of candidates within each matched stratum is frozen for each seed.
        for r in range(12):
            rng = np.random.default_rng(SEED + cap * 100 + r)
            jitter = rng.random(dist.shape)
            for h in rad:
                if h == cap:
                    if r:
                        continue
                    mask = held
                else:
                    mask = np.zeros_like(held)
                    priority = jitter - (dist <= h)
                    for ids in groups:
                        quota = budget[:, labels[ids[0]]]
                        order = np.argsort(priority[:, ids], axis=1)
                        a, b = np.where(np.arange(len(ids))[None, :] < quota[:, None])
                        mask[a, ids[order[a, b]]] = True
                    assert (mask[dist <= h]).all()
                    assert np.array_equal(mask.astype(np.int32) @ cell, budget)
                yield cap, h, r, mask, supported


def lda(q, mask, supported):
    """Fold-specific class means and pooled covariance from sufficient statistics."""
    W = np.ascontiguousarray((~mask[supported]).astype(float))
    Z = np.eye(8)[q.y.to_numpy()]
    count = W @ Z
    assert count.min() >= 8
    denom = W.sum(1) - 8

    def score(X):
        k = X.shape[1]
        # Fixed units. The diagonal shrinkage rule is invariant to this rescaling.
        raw = np.column_stack(
            [
                (Z[:, :, None] * X[:, None, :]).reshape(len(X), -1),
                (X[:, :, None] * X[:, None, :]).reshape(len(X), -1),
            ]
        )
        moments = W @ raw
        total = moments[:, : 8 * k].reshape(-1, 8, k)
        mu = total / count[:, :, None]
        cov = (
            moments[:, 8 * k :].reshape(-1, k, k) - mu.transpose(0, 2, 1) @ total
        ) / denom[:, None, None]
        shrink = 0.75 * cov + 0.25 * cov * np.eye(k)
        beta = np.linalg.solve(shrink, mu.transpose(0, 2, 1)).transpose(0, 2, 1)
        return np.einsum("ijk,ijk->ij", X[supported, None, :] - 0.5 * mu, beta).argmax(
            1
        )

    return score


def buffer(q):
    X = q[PANEL].to_numpy() / np.array([1, 10, 10, 1, 1000, 1000, 1, 1] + [10] * 6)
    y = q.y.to_numpy()
    pred = q[["rank", "number", "prefix", "context", "files", "y"]].copy()
    pred["min_train20"] = (
        (
            (np.abs(np.subtract.outer(np.arange(len(q)), np.arange(len(q)))) > 20)
            @ np.eye(8)[y]
        )
        .min(1)
        .astype(int)
    )
    pred["min_train40"] = (
        (
            (np.abs(np.subtract.outer(np.arange(len(q)), np.arange(len(q)))) > 40)
            @ np.eye(8)[y]
        )
        .min(1)
        .astype(int)
    )
    fits = {}
    vals = {}
    allpred = {}
    for cap, h, r, mask, sup in generators(q):
        fn = lda(q, mask, sup)
        p = fn(X)
        if cap == 20 and r == 0 and h in (0, 20):
            fits[h] = fn
        z = np.full(len(q), -1)
        z[sup] = p
        allpred[f"cap{cap}_r{h}_seed{r}"] = z
        vals[cap, h, r] = {
            "cap": cap,
            "radius": h,
            "allocation": r,
            "eligible": int(sup.sum()),
            "min_per_class": int(np.bincount(y[sup]).min()),
            "macro_f1": scalar(y[sup], p),
            "accuracy": np.mean(y[sup] == p),
            "isolation_recall": np.mean(p[y[sup] == 7] == 7),
        }
    put("predictions", pd.concat([pred, pd.DataFrame(allpred)], axis=1), True)
    metrics = put("allocations", list(vals.values()))
    stats = []
    for (cap, h), g in metrics.groupby(["cap", "radius"]):
        ctrl = metrics[(metrics.cap == cap) & (metrics.radius == 0)]
        d = ctrl.macro_f1.to_numpy() - g.macro_f1.to_numpy()
        stats.append(
            {
                "cap": cap,
                "radius": h,
                "eligible": g.eligible.iloc[0],
                "min_per_class": g.min_per_class.iloc[0],
                "main_f1": g.macro_f1.iloc[0],
                "mean_f1": g.macro_f1.mean(),
                "min_f1": g.macro_f1.min(),
                "max_f1": g.macro_f1.max(),
                "main_drop": d[0],
                "mean_drop": d.mean(),
                "min_drop": d.min(),
                "max_drop": d.max(),
                "mean_isolation_recall": g.isolation_recall.mean(),
            }
        )
    print(put("buffer", stats).round(4).to_string(index=False), flush=True)

    def deficit(ix):
        a = X[ix]
        return scalar(y, fits[0](a)) - scalar(y, fits[20](a))

    return deficit


def seq_setup(q, by):
    """Z scores are descriptive within strata, and never used for classification."""
    X = q[PANEL].to_numpy()
    labels = np.arange(len(q))
    cells = sorted(q.groupby(by).indices.items())
    Z = np.zeros_like(X)
    edges = []
    cuts = []
    for key, ix in cells:
        ix = np.sort(ix)
        Z[ix] = (X[ix] - X[ix].mean(0)) / X[ix].std(0)
        u = ix[:-1][np.diff(ix) == 1]
        edges.extend(u)
        n = len(ix)
        left = np.arange(int(np.ceil(0.2 * n)), int(np.floor(0.8 * n)) + 1)
        cuts.append((key, ix, left, np.sqrt(n / (left * (n - left)))))
    rank = np.array(edges)

    def statistics(permutation=labels, detail=False):
        z = Z[permutation]
        moran = np.mean(z[rank] * z[rank + 1])
        peak = 0
        rows = []
        for key, ix, k, f in cuts:
            path = np.cumsum(z[ix], axis=0)[k - 1, :] * f[:, None]
            score = np.mean(path**2, axis=1)
            i = score.argmax()
            peak = max(peak, score[i])
            if detail:
                rows.append(
                    {
                        "context": key[0],
                        "prefix": key[1],
                        "tokens": len(ix),
                        "left": int(k[i]),
                        "last_rank_left": ix[k[i] - 1] + 1,
                        "first_rank_right": ix[k[i]] + 1,
                        "scan": score[i],
                    }
                )
        return rows if detail else (moran, peak)

    return statistics, Z, rank, cells


def rank_dependence(q, deficit):
    calc, z, edges, _cells = seq_setup(q, ["context", "prefix"])
    _simple, un, raw_edges, _ = seq_setup(q, ["context"])
    put("cuts", calc(detail=True))
    out = []
    for tag, features, ee, by in [
        ("Context", un, raw_edges, ["context"]),
        ("Context and prefix", z, edges, ["context", "prefix"]),
    ]:
        for name, ix in FAMILIES.items():
            val = features[:, ix]
            for lag in range(1, 51):
                match = (q[by].to_numpy()[:-lag] == q[by].to_numpy()[lag:]).all(axis=1)
                dy = val[:-lag][match] - val[lag:][match]
                if lag == 1:
                    assert len(dy) == len(ee)
                out.append(
                    {
                        "condition": tag,
                        "family": name,
                        "lag": lag,
                        "pairs": len(dy),
                        "semivariance": np.mean(dy**2) / 2,
                        "moran": np.mean(val[:-lag][match] * val[lag:][match]),
                    }
                )
    put("lag", out)
    strata = list(q.groupby(COLS).indices.values())
    gen = np.random.default_rng(SEED)
    a = np.arange(len(q))
    M = []
    for r in range(N + 1):
        if r:
            for ids in strata:
                if len(ids) > 1:
                    a[ids] = gen.permutation(ids)
        m, scan = calc(a)
        M.append({"draw": r, "moran": m, "scan": scan, "gap": deficit(a)})
        if r % 200 == 0:
            print(r, M[-1], flush=True)
    boot = put("permutations", M)
    tests = []
    for col in ["moran", "scan", "gap"]:
        x = boot[col].to_numpy()
        b = (x[1:] >= x[0] - 1e-12).sum()
        tests.append(
            {
                "statistic": col,
                "observed": x[0],
                "null_mean": x[1:].mean(),
                "null_lo": np.quantile(x[1:], 0.025),
                "null_hi": np.quantile(x[1:], 0.975),
                "extreme": b,
                "p": (1 + b) / (N + 1),
            }
        )
    tests = pd.DataFrame(tests).sort_values("p")
    tests["holm3"] = np.minimum(
        1, np.maximum.accumulate(tests.p.to_numpy() * [3, 2, 1])
    )
    print(put("tests", tests).to_string(index=False), flush=True)


def design_matrix(frame, field):
    table = pd.crosstab(frame.context, frame[field])
    present = table.to_numpy() > 0
    r, c = np.nonzero(present)
    nc, ng = present.shape
    X = np.column_stack((np.eye(nc)[r], np.eye(ng)[c]))
    rows = table.index.to_numpy()
    cols = table.columns.to_numpy()
    return X, present, rows, cols


def graph_analysis(d, q):
    summary = []
    contrasts = []
    singular = []
    basis = []
    cells = []
    uk = source("UK")
    for study, frame, field in [
        ("Italy prefix", d, "prefix"),
        ("Italy full", d, "batch"),
        ("Italy linked", d, "group"),
        ("UK caller", uk, "group"),
    ]:
        X, mat, ctx, nui = design_matrix(frame, field)
        nc = len(ctx)
        k = len(nui)
        _, s, vt = np.linalg.svd(X, full_matrices=True)
        rank = int((s > s[0] * max(X.shape) * np.finfo(float).eps).sum())
        comp, cid = connected_components(X.T @ X, directed=False)
        assert rank == nc + k - comp
        null = vt[rank:]
        assert abs(X @ null.T).max() < 1e-9
        for no, v in enumerate(s):
            singular.append(
                {"study": study, "position": no + 1, "value": v, "nonzero": no < rank}
            )
        # Stable component indicator vectors span the same null space.
        for j, col in enumerate(np.r_[ctx, nui]):
            basis.append(
                {
                    "study": study,
                    "term": "context" if j < nc else "nuisance",
                    "label": col,
                    "component": cid[j] + 1,
                    "coefficient": 1 if j < nc else -1,
                }
            )
        for (context2, tag), f in frame.groupby(["context", field]):
            cells.append(
                {
                    "study": study,
                    "context": context2,
                    "marker": tag,
                    "recordings": len(f),
                    "tokens": f.number.nunique() if "number" in f else np.nan,
                }
            )
        direct = 0
        estimable = 0
        for u, v in itertools.combinations(range(nc), 2):
            overlap = np.sum(mat[u] & mat[v])
            residual = np.linalg.norm(null[:, u] - null[:, v])
            ok = residual < 1e-9
            assert ok == (cid[u] == cid[v])
            direct += int(overlap > 0)
            estimable += int(ok)
            contrasts.append(
                {
                    "study": study,
                    "a": ctx[u],
                    "b": ctx[v],
                    "shared_markers": overlap,
                    "direct": overlap > 0,
                    "null_projection": residual,
                    "additive_estimable": ok,
                }
            )
        summary.append(
            {
                "study": study,
                "contexts": nc,
                "markers": k,
                "cells": len(X),
                "possible": nc * k,
                "rank": rank,
                "nullity": nc + k - rank,
                "components": comp,
                "cycles": len(X) - rank,
                "condition_nonzero": s[0] / s[rank - 1],
                "direct": direct,
                "estimable": estimable,
                "all_pairs": nc * (nc - 1) // 2,
            }
        )
    put("singular", singular)
    put("components", basis)
    put("contrasts", contrasts)
    put("cells", cells)
    print(put("graph", summary).round(4).to_string(index=False), flush=True)
    # Conditional sensitivity illustration, with no assumptions on residual variance.
    a = q.assign(log=np.log2(q.centroid_hz))
    X, present, ctx, nui = design_matrix(a, "prefix")
    nc = len(ctx)
    k = len(nui)
    response = a.groupby(["context", "prefix"]).log.mean().unstack().to_numpy()[present]
    coef = np.linalg.lstsq(X, response, rcond=None)[0]
    assert np.allclose(X @ coef, response)
    D = np.array(
        [
            np.eye(nc + k)[nc + i] - np.eye(nc + k)[nc + j]
            for i, j in itertools.permutations(range(k), 2)
        ]
    )
    minimum = linprog(
        np.r_[np.zeros(nc + k), 1],
        A_eq=np.c_[X, np.zeros(len(X))],
        b_eq=response,
        A_ub=np.c_[D, -np.ones(len(D))],
        b_ub=np.zeros(len(D)),
        bounds=(None, None),
    )
    assert minimum.success
    b0 = minimum.fun
    rows = []
    for i, j in itertools.combinations(range(nc), 2):
        delta = np.eye(nc + k)[i] - np.eye(nc + k)[j]
        for slack in [0, 0.25, 0.5, 1, np.inf]:
            solve = []
            for sgn in (1, -1):
                kw = (
                    {}
                    if np.isinf(slack)
                    else {"A_ub": D, "b_ub": np.full(len(D), b0 + slack)}
                )
                result = linprog(
                    sgn * delta, A_eq=X, b_eq=response, bounds=(None, None), **kw
                )
                assert result.status in (0, 3)
                solve.append(sgn * result.fun if result.success else -sgn * np.inf)
            rows.append(
                {
                    "a": ctx[i],
                    "b": ctx[j],
                    "minimum": b0,
                    "slack": slack,
                    "bound": b0 + slack,
                    "lo": solve[0],
                    "hi": solve[1],
                    "width": solve[1] - solve[0],
                }
            )
    ans = put("bounds", rows)
    assert np.isfinite(ans.query("slack==0").lo).all()
    assert np.isfinite(ans.loc[np.isinf(ans.slack), "lo"]).sum() == 8
    print("Smallest prefix spread, octaves", b0, flush=True)


def probes(q):
    rows = []
    raw = []
    for fixed, target in [("prefix", "context"), ("context", "prefix")]:
        for fixed_id, z in q.groupby(fixed):
            name = "Within " + fixed
            labels = pd.Categorical(z[target])
            y = labels.codes.astype(int)
            if len(np.unique(y)) < 2:
                continue
            assert np.bincount(y).min() >= 5
            matrix = z[PANEL].to_numpy()
            folds = np.zeros(len(y), int)
            p = np.zeros_like(y)
            for j, (train, test) in enumerate(
                StratifiedKFold(5, shuffle=True, random_state=SEED).split(matrix, y)
            ):
                m = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(class_weight="balanced", C=1, max_iter=1000),
                )
                m.fit(matrix[train], y[train])
                p[test] = m.predict(matrix[test])
                folds[test] = j + 1
            raw.append(
                pd.DataFrame(
                    {
                        "task": name,
                        "fixed": fixed_id,
                        "rank": z["rank"],
                        "fold": folds,
                        "truth": labels.categories[y],
                        "prediction": labels.categories[p],
                    }
                )
            )
            rows.append(
                {
                    "task": name,
                    "fixed": fixed_id,
                    "tokens": len(y),
                    "classes": len(np.unique(y)),
                    "balanced_accuracy": balanced_accuracy_score(y, p),
                    "reference": 1 / len(np.unique(y)),
                    "macro_f1": f1_score(y, p, average="macro"),
                }
            )
    put("probe_predictions", pd.concat(raw))
    print(put("probes", rows).round(4).to_string(index=False), flush=True)


# Plots
NAVY = "#112F47"
BLUE = "#315BA6"
RUST = "#B44722"
TEAL = "#007565"
MUTED = "#466074"
PALE = "#EAF3F4"
GRID = "#D5E3E8"
SHORT = [
    "Feed distribution",
    "Heat",
    "Injury or death",
    "Reunion",
    "Separation",
    "Parturition",
    "Visitors",
    "Social isolation",
]
SORTED_PREFIX = ["766775b6cb", "6c6c958649", "57d4dcd5f5", "67f8c46c97", "5658b4dcf"]
mplstyle = {
    "font.size": 10,
    "text.color": NAVY,
    "axes.labelcolor": NAVY,
    "axes.edgecolor": GRID,
    "axes.spines.top": False,
    "axes.spines.left": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "ytick.major.size": 0,
    "xtick.major.size": 0,
    "pdf.fonttype": 42,
}


def canvas(title, sub, foot):
    f = plt.figure(figsize=(11.25, 5.5))
    f.text(0.036, 0.911, title, size=17, weight="bold")
    f.text(0.036, 0.843, sub, size=10.3, color=MUTED)
    f.text(0.036, 0.04, foot, size=9.1, color=MUTED)
    return f


def axis(f, x, w, title, y=0.2, h=0.52):
    a = f.add_axes([x, y, w, h])
    a.set_title(title, fontweight="bold", loc="left", pad=12, fontsize=11, color=NAVY)
    return a


def save(f, name):
    f.savefig(P / (name + ".pdf"), metadata={"CreationDate": None})
    f.savefig(P / (name + ".png"), dpi=175)
    plt.close(f)


def graph_fig():
    f = canvas(
        "Which contexts can be compared within the archive?",
        "Only ten of the forty possible context and filename prefix combinations occur in the 4,142 eligible Italian recordings.",
        "Letters A–E name the five ingestion prefixes. These strings have no verified mapping to recording sessions, farms or animals.",
    )
    b = (
        get("cells")
        .query("study=='Italy prefix'")
        .pivot(index="context", columns="marker", values="tokens")[SORTED_PREFIX]
    )
    a = axis(f, 0.177, 0.30, "Unique numeric tokens per cell", y=0.196, h=0.505)
    names = [SHORT[i] for i in [1, 5, 0, 2, 3, 4, 6, 7]]
    m = b.iloc[[1, 5, 0, 2, 3, 4, 6, 7]].to_numpy()
    from matplotlib.colors import ListedColormap

    a.imshow(
        np.where(np.isfinite(m), 1, 0), cmap=ListedColormap([PALE, TEAL]), aspect="auto"
    )
    a.set_yticks(range(8), names)
    a.set_xticks(range(5), list("ABCDE"))
    for i in range(8):
        for j in range(5):
            if np.isfinite(m[i, j]):
                a.text(
                    j,
                    i,
                    str(int(m[i, j])),
                    ha="center",
                    va="center",
                    color="white",
                    weight="bold",
                )
    a.set_xticks(np.arange(-0.5, 5), minor=True)
    a.set_yticks(np.arange(-0.5, 8), minor=True)
    a.tick_params(which="minor", length=0)
    a.grid(which="minor", color="white", lw=1.8)
    a.set_xlabel("Prefix", labelpad=5)
    b = axis(
        f,
        0.631,
        0.332,
        "Context pairs with direct or indirect support",
        y=0.196,
        h=0.505,
    )
    u = get("graph")
    y = np.arange(len(u))
    values = (
        np.c_[u.direct, u.estimable - u.direct, u.all_pairs - u.estimable]
        * 100
        / u.all_pairs.to_numpy()[:, None]
    )
    left = np.zeros(len(u))
    for i, (c, label) in enumerate(
        [(TEAL, "Direct"), (BLUE, "Indirect"), (GRID, "Unresolved")]
    ):
        b.barh(y, values[:, i], left=left, color=c, height=0.6, label=label)
        for j, v in enumerate(values[:, i]):
            if v > 0:
                b.text(
                    left[j] + v / 2,
                    j,
                    str(round(v * u.all_pairs[j] / 100)),
                    ha="center",
                    va="center",
                    color="white" if i != 2 else NAVY,
                    weight="bold",
                )
        left += values[:, i]
    b.set_yticks(
        y,
        [
            "Italy · 5 prefixes",
            "Italy · 15 full IDs",
            "Italy · 848 sources",
            "UK · 19 callers",
        ],
    )
    b.set_xlim(0, 100)
    b.set_ylim(3.55, -0.55)
    b.set_xticks([])
    b.spines["bottom"].set_visible(False)
    b.legend(
        frameon=False,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.42, -0.035),
        fontsize=9.1,
        columnspacing=1,
        handlelength=1.3,
    )
    save(f, "01_context_support")


def bounds_fig():
    f = canvas(
        "How far can filename information separate the contexts?",
        "Within each Italian context, an acoustic model can distinguish prefixes when both occur. Isolation shares a prefix only with visitors.",
        "Bars on the left are sensitivity bounds under an assumed additive model. The two prefix classification tasks on the right each have two classes.",
    )
    bounds = get("bounds")
    a = axis(
        f,
        0.177,
        0.346,
        "Context minus isolation, log₂ spectral centroid",
        y=0.238,
        h=0.466,
    )
    a.axvline(0, c=MUTED, lw=1, ls="--")
    for j, (margin, color) in enumerate([(0, BLUE), (0.5, RUST)]):
        z = bounds[(bounds.b == "Social isolation") & (bounds.slack == margin)]
        y = np.arange(7) + 0.14 * (2 * j - 1)
        a.hlines(
            y, z.lo, z.hi, lw=2, color=color, label=f"{z.bound.iloc[0]:.2f} octaves"
        )
        a.scatter(np.r_[z.lo, z.hi], np.r_[y, y], s=18, color=color, zorder=3)
    a.set_yticks(np.arange(7), SHORT[:7])
    a.set_ylim(6.5, -0.55)
    a.set_xlim(-2.05, 1.7)
    a.set_xticks([-2, -1, 0, 1])
    a.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.44, -0.09),
        ncol=2,
        fontsize=9,
        title="Assumed maximum prefix spread",
        title_fontsize=9,
    )
    b = axis(f, 0.69, 0.267, "Balanced accuracy from audio", y=0.238, h=0.466)
    z = get("probes")
    b.barh(
        np.arange(6),
        100 * z.balanced_accuracy,
        height=0.55,
        color=[TEAL] * 4 + [BLUE] * 2,
    )
    b.scatter(
        100 * z.reference, range(6), marker="|", color="white", s=78, zorder=3, lw=1.7
    )
    b.set_yticks(
        np.arange(6),
        [
            "Context in E",
            "Context in D",
            "Context in B",
            "Context in A",
            "Prefix in feed",
            "Prefix in injury",
        ],
    )
    b.axhline(3.5, c=GRID)
    b.set_xlim(0, 100)
    b.set_xticks([0, 25, 50, 75, 100])
    b.set_ylim(5.55, -0.55)
    for i, v in enumerate(z.balanced_accuracy):
        b.text(
            v * 100 - 1.6,
            i,
            f"{v:.1%}",
            va="center",
            ha="right",
            color="white",
            weight="bold",
            size=9.1,
        )
    b.set_xlabel("White marks show uniform guessing", labelpad=9, fontsize=9.1)
    save(f, "02_context_bounds")


def lag_fig():
    f = canvas(
        "Nearby filename numbers have similar acoustic features",
        "The analysis compares distinct tokens only within the same context and prefix. The scan evaluates all eligible cuts in each cell.",
        "A semivariance near 1 is the reference for unrelated standardized measurements. A peak in filename rank does not establish a change in time.",
    )
    a = axis(
        f, 0.08, 0.414, "Acoustic dissimilarity by rank distance", y=0.204, h=0.505
    )
    z = get("lag")
    a.axhline(1, color=MUTED, lw=0.95, ls="--")
    for name, c in zip(FAMILIES, [NAVY, RUST, TEAL, BLUE]):
        v = z[(z.condition == "Context and prefix") & (z.family == name)]
        a.plot(
            v.lag,
            v.semivariance,
            lw=2.1 if name == "All" else 1.2,
            color=c,
            label=name,
            alpha=1 if name == "All" else 0.86,
        )
    a.set_xlim(1, 50)
    a.set_ylabel("Mean semivariance")
    a.set_ylim(0.56, 1.36)
    a.set_xticks([1, 10, 20, 30, 40, 50])
    a.set_xlabel("Distance in occupied filename ranks", labelpad=7)
    a.legend(ncol=2, frameon=False, loc="lower right", fontsize=9)
    b = axis(f, 0.682, 0.279, "Largest mean shift in each cell", y=0.204, h=0.505)
    cuts = get("cuts")
    labels = [
        "Feed · B",
        "Feed · A",
        "Heat · A",
        "Injury · C",
        "Injury · B",
        "Reunion · D",
        "Separation · D",
        "Parturition · A",
        "Visitors · E",
        "Isolation · E",
    ]
    y = np.arange(len(cuts))
    b.barh(
        y,
        cuts.scan,
        height=0.66,
        color=[RUST if v == cuts.scan.max() else TEAL for v in cuts.scan],
    )
    null = get("permutations").query("draw>0").scan.quantile(0.95)
    b.axvline(null, c=MUTED, lw=1.25, ls="--")
    b.set_xticks([0, 5, 10, 15, 20, 25])
    b.set_xlim(0, 25)
    b.set_yticks(y, labels)
    b.set_ylim(9.55, -0.55)
    b.set_xlabel(
        "Scan score   /   dashed line is the 95th percentile\nof the permuted maximum across all cells",
        fontsize=9,
        labelpad=6,
    )
    save(f, "03_acoustic_rank")


def buffer_fig():
    u = get("buffer").query("cap==20")
    v = get("permutations").query("draw>0")
    q = get("tests").query("statistic=='gap'").iloc[0]
    f = canvas(
        "Excluding nearby tokens lowers acoustic classification scores",
        "Each of the same 846 tokens is held out once. Every radius preserves the training counts by context, prefix and exact token size.",
        "An allocation is a matched choice of training tokens. Permutations exchange observed feature vectors within matching cells and refit both models.",
    )
    a = axis(f, 0.088, 0.397, "Eight-context macro F1", y=0.207, h=0.495)
    a.fill_between(
        u.radius,
        u.min_f1 * 100,
        u.max_f1 * 100,
        color="#CDE7E4",
        label="Range over 12 allocations",
    )
    a.plot(
        u.radius, 100 * u.main_f1, "o-", c=TEAL, lw=2, ms=5, label="Fixed allocation"
    )
    a.set_ylabel("Macro F1 (%)")
    a.set_xticks(u.radius)
    a.set_xlim(-0.8, 20.8)
    a.set_ylim(29.5, 40.4)
    a.set_xlabel("Excluded ranks on either side of a test token", labelpad=6)
    a.grid(axis="y", color=GRID, lw=0.8)
    a.legend(frameon=False, fontsize=9, loc="upper right")
    for i in [0, -1]:
        a.annotate(
            f"{u.main_f1.iloc[i]:.2%}",
            (u.radius.iloc[i], 100 * u.main_f1.iloc[i]),
            ha="left" if not i else "right",
            xytext=(0, 11 if not i else 9),
            textcoords="offset points",
            weight="bold",
            color=TEAL,
        )
    b = axis(f, 0.588, 0.37, "Matched radius 0 minus radius 20", y=0.207, h=0.495)
    b.hist(v.gap * 100, bins=26, color=BLUE, edgecolor="white")
    b.axvline(100 * q.observed, color=RUST, lw=2)
    b.set_ylabel("Permutation count")
    b.set_xlabel("Difference in macro F1 points", labelpad=6)
    b.set_xlim(min(-4, 100 * v.gap.min() - 0.5), 8)
    b.text(
        0.886,
        0.88,
        f"{q.observed * 100:.2f} points",
        ha="right",
        transform=b.transAxes,
        color=RUST,
        weight="bold",
    )
    b.text(
        0.886,
        0.74,
        f"Holm p = {q.holm3:.3f}",
        ha="right",
        transform=b.transAxes,
        color=RUST,
        size=9.5,
    )
    b.text(
        0.886,
        0.39,
        "999 restricted\npermutations",
        ha="right",
        transform=b.transAxes,
        color=MUTED,
    )
    save(f, "04_rank_buffer")


def plots():
    with plt.rc_context(mplstyle):
        graph_fig()
        bounds_fig()
        lag_fig()
        buffer_fig()


def verify(d, q):
    audit = get("graph").set_index("study")
    for study, frame, field in [
        ("Italy prefix", d, "prefix"),
        ("Italy full", d, "batch"),
        ("Italy linked", d, "group"),
        ("UK caller", source("UK"), "group"),
    ]:
        X, present, ctx, _labels = design_matrix(frame, field)
        s = get("singular").query("study==@study")
        assert np.linalg.matrix_rank(X) == audit.loc[study, "rank"] == s.nonzero.sum()
        assert np.isclose(np.square(s.value).sum(), 2 * len(X))
        assert audit.loc[study, "cycles"] == len(X) - audit.loc[study, "rank"]
        # Verify null-space contrasts by transitive closure of direct overlap.
        reachable = (present.astype(int) @ present.T) > 0
        for h in range(len(ctx)):
            reachable |= reachable[:, [h]] & reachable[[h], :]
        C = get("contrasts").query("study==@study")
        for row in C.itertuples():
            i, j = np.searchsorted(ctx, [row.a, row.b])
            assert (present[i] & present[j]).sum() == row.shared_markers
            assert reachable[i, j] == row.additive_estimable
        assert C.additive_estimable.sum() == audit.loc[study, "estimable"]
        assert C.direct.sum() == audit.loc[study, "direct"]
    b = get("bounds")
    contrasts = get("contrasts").query("study=='Italy prefix'")
    for (a, c), v in b.groupby(["a", "b"]):
        t = contrasts[(contrasts.a == a) & (contrasts.b == c)].iloc[0]
        assert np.all(np.diff(v.lo) <= 1e-9) and np.all(np.diff(v.hi) >= -1e-9)
        assert (np.isfinite(v.hi.iloc[-1])) == t.additive_estimable
        if t.additive_estimable:
            assert v.width.max() < 1e-8
    raw = get("probe_predictions")
    for row in get("probes").itertuples():
        v = raw[(raw.task == row.task) & (raw.fixed == str(row.fixed))]
        assert v["rank"].is_unique and len(v) == row.tokens
        assert np.isclose(
            balanced_accuracy_score(v.truth, v.prediction), row.balanced_accuracy
        )
    # Match every score to its released predictions.
    p = pd.read_csv(T / "order_predictions.csv.gz")
    assert np.array_equal(q.number, p.number) and np.array_equal(q.y, p.y)
    a = get("allocations")
    assert len(a) == 74
    for row in a.itertuples():
        z = p[f"cap{row.cap}_r{row.radius}_seed{row.allocation}"]
        ok = z != -1
        assert np.array_equal(ok, p[f"min_train{row.cap}"] >= 8)
        assert ok.sum() == row.eligible
        assert np.isclose(f1_score(p.y[ok], z[ok], average="macro"), row.macro_f1)
        assert np.isclose((p.y[ok] == z[ok]).mean(), row.accuracy)
        assert np.isclose((z[ok & (p.y == 7)] == 7).mean(), row.isolation_recall)
    for row in get("buffer").itertuples():
        v = a[(a.cap == row.cap) & (a.radius == row.radius)].macro_f1.to_numpy()
        baseline = a[(a.cap == row.cap) & (a.radius == 0)].macro_f1.to_numpy()
        assert np.isclose(v.mean(), row.mean_f1) and np.isclose(
            row.main_drop, baseline[0] - v[0]
        )
    y = q.y.to_numpy()
    X = q[PANEL].to_numpy()
    # Direct fold calculation uses the original feature units and residuals.
    for cap, r, seed, mask, sup in generators(q):
        if cap == 20 and not seed and r in (0, 20):
            for j in [0, 15, 205, 408, 536, 666, 799, 845]:
                tr = ~mask[j]
                m = np.stack([X[tr & (y == c)].mean(axis=0) for c in range(8)])
                residual = X[tr] - m[y[tr]]
                cov = residual.T @ residual / (tr.sum() - 8)
                inv = np.linalg.inv(0.75 * cov + 0.25 * np.diag(np.diag(cov)))
                delta = X[j] - m
                pred = np.argmin(np.einsum("ij,jk,ik->i", delta, inv, delta))
                assert p.loc[j, f"cap20_r{r}_seed0"] == pred
            if r == 20:
                break
    stats, Z, _edges, _ = seq_setup(q, ["context", "prefix"])
    perm = get("permutations")
    assert len(perm) == N + 1
    assert np.allclose(stats(), perm.loc[0, ["moran", "scan"]])
    assert np.isclose(
        perm.gap.iloc[0],
        get("buffer").query("cap==20 and radius==20").main_drop.iloc[0],
    )
    # Independent maximum-shift calculation by differences of sample means.
    for row in get("cuts").itertuples():
        g = Z[(q.context == row.context) & (q.prefix == row.prefix)]
        k = row.left
        val = k * (len(g) - k) / len(g) * np.mean((g[:k].mean(0) - g[k:].mean(0)) ** 2)
        assert np.isclose(val, row.scan)
    tests = get("tests")
    assert len(tests) == 3 and set(tests.statistic) == {"gap", "moran", "scan"}
    for row in tests.itertuples():
        x = perm[row.statistic]
        assert np.isclose(x.iloc[0], row.observed)
        assert (x.iloc[1:] >= x.iloc[0] - 1e-12).sum() == row.extreme
        assert np.isclose((1 + row.extreme) / (N + 1), row.p)
    assert np.allclose(
        tests.holm3,
        np.minimum(1, np.maximum.accumulate(tests.p.to_numpy() * [3, 2, 1])),
    )
    print(
        "Verified four designs, bounded contrasts, acoustic probes, 74 allocations, 16 direct discriminants, rank tests and Holm adjustment."
    )


def main():
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--plots", action="store_true")
    args = p.parse_args()
    T.mkdir(parents=True, exist_ok=True)
    P.mkdir(parents=True, exist_ok=True)
    d, q = load()
    if not (args.check or args.plots):
        graph_analysis(d, q)
        probes(q)
        rank_dependence(q, buffer(q))
    verify(d, q)
    if not args.check:
        plots()


if __name__ == "__main__":
    main()
