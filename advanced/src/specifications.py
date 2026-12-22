"""Source vs file splits across a fixed menu. All inputs are measured archive rows."""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
sys.path.insert(0, str(Path("extension/src").resolve()))
import numpy as np
import pandas as pd
from design import PANEL, R, T, labels, source
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

D = Path("advanced/tables")
D.mkdir(exist_ok=True, parents=True)


def save(d, name):
    d.to_csv(D / ("spec_" + name + ".csv"), index=False, float_format="%.11g")


def data(study):
    d = source(study).reset_index(drop=True)
    if study == "IT":
        a = pd.read_csv(T / "italy_design.csv")
        assert d.file.equals(a.file)
        strict = a.linked.to_numpy()
        matched = a.matched.to_numpy()
    else:
        a = pd.read_csv(T / "callers_predictions.csv").query(
            "cohort=='screened' and model=='LR' and train_weight=='class' and task=='3way' and seed==42"
        )

        def get(method):
            return (
                a[a.protocol == method]
                .set_index("file", verify_integrity=True)
                .loc[d.file, "fold"]
                .to_numpy()
            )

        strict = get("logo")
        matched = get("matched")
    peak = (
        pd.read_csv(R / (study + "_peak350.csv"))
        .set_index("file", verify_integrity=True)
        .loc[d.file]
        .reset_index()
    )
    assert d.file.equals(peak.file)
    return d, peak, strict, matched


def specifications(study):
    d, peak, strict, matched = data(study)
    y = labels(d)
    assert d.assign(f=strict).groupby("group").f.nunique().max() == 1
    for window, b in [("Full", d), ("350ms", peak)]:
        for qc, mask in [
            ("All", np.ones(len(d), bool)),
            ("Both", b.f0_hz.notna() & b.praat_hz.notna()),
            ("Strict", b.pitch_agree_qc.eq(1)),
        ]:
            rows = np.flatnonzero(mask)
            u = y[rows]
            f = strict[rows]
            g = matched.copy() if qc == "All" else f.copy()
            if qc != "All":
                rng = np.random.default_rng(17644)
                for s in np.unique(u):
                    g[u == s] = rng.permutation(f[u == s])
            for s in np.unique(u):
                assert np.array_equal(np.sort(g[u == s]), np.sort(f[u == s]))
            variants = [("Panel", PANEL)]
            if qc == "All":
                variants.append(("MFCC", PANEL[-6:]))
            else:
                variants.extend(
                    [("NSDF", PANEL + ["f0_hz"]), ("Praat", PANEL + ["praat_hz"])]
                )
            for feat, cols in variants:
                X = b.loc[rows, cols].to_numpy(float)
                assert np.isfinite(X).all()
                for model in ["Logistic", "Forest", "ExtraTrees"]:
                    spec = dict(
                        study=study, window=window, qc=qc, features=feat, model=model
                    )
                    yield spec, rows, u, f, g, X


def fit(task):
    spec, rows, y, f, g, X = task
    res = []
    for assignment in [g, f]:
        out = np.full(len(y), -1)
        for fold in np.unique(assignment):
            tr = assignment != fold
            assert len(np.unique(y[tr])) == len(np.unique(y))
            cls = spec["model"]
            w = compute_sample_weight("balanced", y[tr])
            if cls == "Logistic":
                scale = StandardScaler().fit(
                    X[tr], sample_weight=w if spec["study"] == "UK" else None
                )
                z = scale.transform(X)
                m = LogisticRegression(max_iter=2000, C=1)
            else:
                z = X
                alg = (
                    RandomForestClassifier if cls == "Forest" else ExtraTreesClassifier
                )
                m = alg(n_estimators=48, min_samples_leaf=2, random_state=42, n_jobs=1)
            m.fit(z[tr], y[tr], sample_weight=w)
            out[~tr] = m.predict(z[~tr])
        assert out.min() >= 0
        res.append(out)
    return res


def group_matrix(y, p, ids, n):
    k = y.max() + 1
    mat = np.bincount((ids * k + y) * k + p, minlength=n * k * k).reshape(n, k, k)
    return np.column_stack(
        (np.diagonal(mat, axis1=1, axis2=2), mat.sum(1) + mat.sum(2))
    )


def score(weights, mat):
    z = weights @ mat
    tp, den = np.split(z, 2, axis=-1)
    return (2 * tp / den).mean(axis=-1)


def infer(study, predictions):
    d = source(study).reset_index(drop=True)
    _, ids = np.unique(d.group, return_inverse=True)
    N = 1 + ids.max()
    W = np.random.default_rng(529103).exponential(size=(4000, N))
    point = []
    draws = []
    for j, (spec, rows, y, f, g, _) in enumerate(specifications(study)):
        sub = predictions[predictions.spec == j]
        for a, key in [(rows, "row"), (y, "truth"), (g, "file_fold"), (f, "held_fold")]:
            assert np.array_equal(a, sub[key])
        e = ids[rows]
        counts = np.bincount(e, minlength=N)
        left = group_matrix(y, sub.file_pred.to_numpy(), e, N)
        right = group_matrix(y, sub.held_pred.to_numpy(), e, N)
        for weight in ("Calls", "Groups"):
            wt = np.ones(N) if weight == "Calls" else 1 / counts.clip(min=1)
            a, b = score(wt, left), score(wt, right)
            for p, v in [(sub.file_pred, a), (sub.held_pred, b)]:
                assert np.isclose(
                    v, f1_score(y, p, average="macro", sample_weight=wt[e])
                )
            diff = score(W, left * wt[:, None]) - score(W, right * wt[:, None])
            draws.append(diff)
            point.append(
                dict(
                    spec=j,
                    **spec,
                    unit=weight,
                    n=len(rows),
                    groups=(counts > 0).sum(),
                    file_f1=a,
                    held_f1=b,
                    gap=a - b,
                )
            )
    out = pd.DataFrame(point)
    u = np.stack(draws, axis=1)
    sd = u.std(0, ddof=1)
    assert sd.min() > 0
    maxz = np.max(abs(u - out.gap.to_numpy()) / sd, axis=1)
    cutoff = np.quantile(maxz, 0.95)
    out["conditional_low"], out["conditional_high"] = np.quantile(
        u, [0.025, 0.975], axis=0
    )
    out["critical"] = cutoff
    out["sim_low"] = out.gap - cutoff * sd
    out["sim_high"] = out.gap + cutoff * sd
    return out


def secondary():
    summary = []
    for study in ["IT", "UK"]:
        q = pd.read_csv(T / f"{study}_neural_YAMNet.csv.gz").query("task=='context'")
        d = source(study)
        y = labels(d)
        w = 1 / d.groupby("group").file.transform("size").to_numpy()
        for seed in [42, 137]:
            for unit, wt in [("Calls", None), ("Groups", w)]:
                a = []
                for p in ["random", "linked" if study == "IT" else "caller"]:
                    z = q[(q.protocol == p) & (q.seed == seed)].sort_values("row")
                    assert np.array_equal(y, z.truth) and np.array_equal(
                        z.row, np.arange(len(d))
                    )
                    a.append(f1_score(y, z.pred, sample_weight=wt, average="macro"))
                summary.append(
                    dict(
                        study=study,
                        unit=unit,
                        seed=seed,
                        file_f1=a[0],
                        held_f1=a[1],
                        gap=a[0] - a[1],
                    )
                )
    t = pd.read_csv(T / "italy_removal_summary.csv")
    t = t[(t.control == "class") & t.removal.str.startswith("direct_")]
    assert len(t) == 9
    return pd.DataFrame(summary), t.reset_index(drop=True)


def check_or_save(df, name, check):
    if not check:
        save(df, name)
    old = pd.read_csv(D / ("spec_" + name + ".csv"))
    pd.testing.assert_frame_equal(old, df, check_dtype=False, rtol=1e-8, atol=1e-9)


def run(check):
    allscores = []
    for study in ["IT", "UK"]:
        path = D / f"spec_{study}_predictions.csv.gz"
        if not check:
            parts = []
            with ProcessPoolExecutor(max_workers=3) as pool:
                jobs = list(specifications(study))
                for j, ((spec, rows, y, f, g, X), (a, b)) in enumerate(
                    zip(jobs, pool.map(fit, jobs))
                ):
                    parts.append(
                        pd.DataFrame(
                            dict(
                                spec=j,
                                row=rows,
                                truth=y,
                                file_fold=g,
                                held_fold=f,
                                file_pred=a,
                                held_pred=b,
                            )
                        )
                    )
                    if j % 8 == 0:
                        print(study, j, flush=True)
            pd.concat(parts).to_csv(
                path, index=False, compression={"method": "gzip", "mtime": 0}
            )
        r = infer(study, pd.read_csv(path))
        original = (
            pd.read_csv("followup/tables/uncertainty_intervals.csv")
            .query("protocol=='matched' and method=='refit'")
            .set_index("task")
        )
        assert np.isclose(
            100 * r.iloc[0].gap,
            original.loc["IT8" if study == "IT" else "UK3", "observed"],
        )
        allscores.append(r)
    out = pd.concat(allscores, ignore_index=True)
    assert len(out) == 192
    a, b = secondary()
    for df, key in [(out, "scores"), (a, "yamnet"), (b, "removal")]:
        check_or_save(df, key, check)
    rows = []
    for study, v in out.groupby("study"):
        for col in ["all", "model", "unit", "qc", "window", "features"]:
            for level, q in [("all", v)] if col == "all" else v.groupby(col):
                rows.append(
                    dict(
                        study=study,
                        choice=col,
                        level=level,
                        n=len(q),
                        median=q.gap.median(),
                        minimum=q.gap.min(),
                        maximum=q.gap.max(),
                        positive=(q.gap > 0).sum(),
                        sim_positive=(q.sim_low > 0).sum(),
                        sim_negative=(q.sim_high < 0).sum(),
                    )
                )
    s = pd.DataFrame(rows)
    check_or_save(s, "summary", check)
    print(s.query("choice in ['all','model','unit']").round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    run(ap.parse_args().check)
