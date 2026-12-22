"""UK deletion diagnostics (22, 23) and paired acoustic variation (25).

Run from the repository root. Only measured features from the archived tables
enter any fit. The check mode reads the releases and verifies numerical claims.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
from functools import lru_cache
from itertools import combinations
from math import comb
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import binomtest
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

T = Path("audit/tables")
F = Path("followup/tables")
PANEL = ["active_s", "amp_iqr_db", "amp_change_db", "zcr", "centroid_hz",
         "rolloff85_hz", "entropy", "flatness"] + [f"mfcc{i:02}" for i in range(1, 7)]
FEATURES = ("active_s", "centroid_hz")
METRICS = ("ba", "auc", "brier")
FOCUS = 99030
UK = "UK isolation"
# Method, penalty C, sum of weights and per-observation weighting.
SETTINGS = {
    "published": ("logit", 1, "own", "balanced"),
    "matched_full": ("logit", 1, "full", "balanced"),
    "matched_reduced": ("logit", 1, "reduced", "balanced"),
    "fixed_C0.1": ("logit", 0.1, "100", "balanced"),
    "fixed_C1": ("logit", 1, "100", "balanced"),
    "fixed_C10": ("logit", 10, "100", "balanced"),
    "equal_calls": ("logit", 1, "100", "equal"),
    "forest": ("extra", None, "100", "balanced"),
    "forest_equal_calls": ("extra", None, "100", "equal"),
}


def save(name, rows):
    T.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(T / f"{name}.csv", index=False, float_format="%.12g")


def read(name):
    return pd.read_csv(T / f"{name}.csv")


def uk_data():
    d = pd.read_csv("results/UK_calls.csv")
    m = pd.read_csv("results/UK_near_duplicates.csv").query("contained_flag == 1")
    drop = set(m.file_a) | set(m.file_b)
    d = d.loc[~d.file.isin(drop)]
    assert len(drop) == 4 and len(d) == 357 and d.sha256.nunique() == 357
    d = d.loc[d.context.isin(["ShortIsolation", "FoodFrustration"])]
    assert len(d) == 264
    d = d.loc[d.groupby("animal_id").context.transform("nunique") == 2].copy()
    d["y"] = (d.context == "ShortIsolation").astype(int)
    d["mass"] = 1 / d.groupby(["animal_id", "y"]).file.transform("size")
    assert d.y.sum() == 166 and len(d) == 232 and d.animal_id.nunique() == 10
    assert np.isfinite(d[PANEL]).all().all()
    return d


def metric(y, p):
    a, b = p[y == 1], p[y == 0]
    diff = a[:, None] - b
    return np.array([((a > .5).mean() + (b <= .5).mean()) / 2,
                     (diff > 0).mean() + .5 * (diff == 0).mean(),
                     (((1 - a) ** 2).mean() + (b ** 2).mean()) / 2])


def deletion():
    d = uk_data()
    y, x, g = d.y.to_numpy(), d[PANEL].to_numpy(), d.animal_id.to_numpy()
    ids = tuple(sorted(map(int, np.unique(g))))
    weights = d.mass.to_numpy()
    warnings.simplefilter("error", ConvergenceWarning)

    @lru_cache(maxsize=512)
    def estimate(train_ids, total, method, c, weighting):
        # A subset of training goats defines a unique fit. Cache only results
        # for evaluation animals outside that subset, never their measurements in training.
        tr = np.isin(g, train_ids)
        w = weights[tr] if weighting == "balanced" else np.ones(tr.sum())
        w = w * (total / w.sum())
        assert np.isclose(w.sum(), total) and len(set(y[tr])) == 2
        scale = StandardScaler().fit(x[tr], sample_weight=w)
        if method == "logit":
            clf = LogisticRegression(C=c, max_iter=500, tol=1e-7, solver="lbfgs")
        else:
            clf = ExtraTreesClassifier(n_estimators=120, min_samples_leaf=2,
                                       random_state=42, n_jobs=1)
        clf.fit(scale.transform(x[tr]), y[tr], sample_weight=w)
        p = clf.predict_proba(scale.transform(x[~tr]))[:, 1]
        assert np.isfinite(p).all()
        return {int(i): metric(y[~tr][g[~tr] == i], p[g[~tr] == i])
                for i in np.unique(g[~tr])}

    def compare(omit, mode):
        method, c, scale, weighting = SETTINGS[mode]
        retained = tuple(i for i in ids if i not in omit)
        results = []
        for i in retained:
            full, reduced = tuple(j for j in ids if i != j), tuple(j for j in retained if i != j)
            n, m = int((g != i).sum()), int(np.isin(g, reduced).sum())
            s, u = {"own": (n, m), "full": (n, n), "reduced": (m, m), "100": (100, 100)}[scale]
            a = estimate(full, s, method, c, weighting)[i]
            b = estimate(reduced, u, method, c, weighting)[i]
            results.append({"test": i, "n_full": n, "n_reduced": m,
                            "weight_full": s, "weight_reduced": u,
                            **{f"full_{col}": v for col, v in zip(METRICS, a)},
                            **{f"refit_{col}": v for col, v in zip(METRICS, b)}})
        mean = {k: np.mean([row[k] for row in results]) for k in results[0]
                if k.startswith(("full_", "refit_"))}
        return results, dict(n_kept=len(retained), n_calls=np.isin(g, retained).sum(),
                             **mean, **{f"loss_{k}": (mean["full_" + k] - mean["refit_" + k])
                                        * (-1 if k == "brier" else 1) for k in METRICS})

    rows, folds = [], []
    for h in ids:
        for mode in SETTINGS:
            per_goat, row = compare((h,), mode)
            rows.append(dict(omit=h, setting=mode, **row))
            folds.extend(dict(omit=h, setting=mode, **r) for r in per_goat)
    save("22_influence", rows)
    save("22_folds", folds)

    rows, tests = [], []
    for k in range(6):
        for subset in combinations(ids, k):
            cells_out, row = compare(subset, "fixed_C1")
            omission = "|".join(map(str, subset)) or "none"
            for res in cells_out:
                tests.append(dict(omit=omission, test=res["test"],
                                  n_train=res["n_reduced"],
                                  **{k: res[f"refit_{k}"] for k in METRICS}))
            rows.append(dict(removed=k, omit=omission,
                             excludes_99030=int(FOCUS in subset), **row))
    out = pd.DataFrame(rows)
    save("23_subsets", out)
    save("23_tests", tests)
    summary = []
    for k, block in out.groupby("removed"):
        for s in ("all", "included", "excluded"):
            z = block if s == "all" else block.loc[block.excludes_99030 == int(s == "excluded")]
            if z.empty:
                continue
            values = z.refit_ba
            summary.append(dict(removed=k, donor=s, configurations=len(z),
                                ba_min=values.min(), ba_q25=values.quantile(.25),
                                ba_median=values.median(), ba_q75=values.quantile(.75),
                                ba_max=values.max(), at_or_below_half=(values <= .5 + 1e-12).sum(),
                                auc_median=z.refit_auc.median(), brier_median=z.refit_brier.median(),
                                loss_ba_median=z.loss_ba.median(),
                                worst_omit=z.loc[values.idxmin(), "omit"],
                                best_omit=z.loc[values.idxmax(), "omit"]))
    save("23_ranges", summary)


def paired_tasks():
    yield UK, uk_data()
    raw = pd.read_csv("extension/tables/species_features.csv")
    raw = raw.loc[raw.kept].copy()
    assert len(raw) == 2592 and set(raw.valence) == {"Positive", "Negative"}
    raw["y"] = (raw.valence == "Positive").astype(int)
    for sp, d in raw.groupby("species"):
        yield sp, d.loc[d.groupby("animal_id").y.transform("nunique") == 2].copy()


def cells(d, feature):
    assert d[feature].gt(0).all() and np.isfinite(d[feature]).all()
    d = d.assign(value=np.log(d[feature]))
    st = d.groupby(["animal_id", "y"]).value
    counts = st.size().unstack().to_numpy(dtype=float)
    means = st.mean().unstack().to_numpy()
    ss = ((d.value - st.transform("mean")) ** 2).sum()
    assert counts.min() >= 1 and counts.shape[1] == 2
    return counts, means, ss


Z = np.array([[1., -.5], [1., .5]])


def reml(counts, means, ss, correlated):
    """Exact Gaussian REML using residual contrasts and two means per ID.

    The log determinant of each within-cell mean scales by a constant n_j
    independent of the fitted parameters. Drop only parameter-free constants.
    """
    df_resid = counts.sum() - counts.size
    resid = ss / df_resid
    assert df_resid > 0 and resid > 0

    def evaluate(theta, output=False):
        var, i_sd, s_sd = np.exp(theta[0]), theta[1], theta[2]
        rho = theta[3] if correlated else 0.
        cov = rho * i_sd * s_sd
        G = np.array([[i_sd ** 2, cov], [cov, s_sd ** 2]])
        K = Z @ G @ Z.T
        v0 = K[0, 0] + var / counts[:, 0]
        v1 = K[1, 1] + var / counts[:, 1]
        det = v0 * v1 - K[0, 1] ** 2
        P = np.empty((len(counts), 2, 2))
        P[:, 0, 0] = v1 / det
        P[:, 1, 1] = v0 / det
        P[:, 0, 1] = P[:, 1, 0] = -K[0, 1] / det
        info = Z.T @ P.sum(axis=0) @ Z
        co = np.linalg.inv(info)
        beta = co @ Z.T @ np.einsum("nij,nj->i", P, means)
        err = means - Z @ beta
        obj = .5 * (df_resid * theta[0] + ss / var + np.log(det).sum()
                    + np.linalg.slogdet(info)[1] + np.einsum("ni,nij,nj", err, P, err))
        if not output:
            return obj
        # BLUPs, using all observed calls for descriptive shrinkage only.
        u = np.einsum("ij,njk,nk->ni", G @ Z.T, P, err)
        return dict(log_contrast=beta[1], ratio=np.exp(beta[1]), se_plugin=np.sqrt(co[1, 1]),
                    sd_intercept=i_sd, sd_slope=s_sd, residual_sd=np.sqrt(var),
                    rho_est=rho if correlated and min(i_sd, s_sd) > 1e-5 else np.nan,
                    boundary=int(min(i_sd, s_sd) < 1e-5 or abs(rho) > .999),
                    objective=obj, mean_log=beta[0]), beta[1] + u[:, 1]

    bounds = [(-22, 12), (0., None), (0., None)] + ([(-1., 1.)] if correlated else [])
    candidates = []
    for a, b, r in ((.1, .1, 0.), (.4, .01, -.5), (.02, .4, .5)):
        x0 = [np.log(resid), a, b] + ([r] if correlated else [])
        fit = minimize(evaluate, x0, method="L-BFGS-B", bounds=bounds,
                       options=dict(maxiter=600, ftol=1e-12, maxls=50))
        if fit.success and np.isfinite(fit.fun):
            candidates.append(fit)
    if not candidates:
        raise RuntimeError("REML did not converge")
    opt = min(candidates, key=lambda f: f.fun)
    row, slopes = evaluate(opt.x, output=True)
    row["converged_starts"] = len(candidates)
    row["start_spread"] = max(f.fun - opt.fun for f in candidates)
    return row, slopes


def holm(p):
    order = np.argsort(p)
    q = np.minimum(np.maximum.accumulate(np.asarray(p)[order] * np.arange(len(p), 0, -1)), 1.)
    return q[np.argsort(order)]


def hierarchy():
    rows, fitted, animals = [], [], []
    for task, d in paired_tasks():
        for feature in FEATURES:
            key = dict(task=task, feature=feature)
            n, m, ss = cells(d, feature)
            delta = m[:, 1] - m[:, 0]
            diff = np.average(m[:, 1], weights=n[:, 1]) - np.average(m[:, 0], weights=n[:, 0])
            pos = (delta > 0).sum()
            nonzero = (delta != 0).sum()
            p = binomtest(pos, nonzero, .5).pvalue if nonzero else 1.
            primary, shrink = reml(n, m, ss, False)
            correlated, _ = reml(n, m, ss, True)
            for spec, record in (("independent", primary), ("correlated", correlated)):
                fitted.append(dict(**key, spec=spec, ids=len(n), calls=len(d), **record))
            mask = n.min(axis=1) >= 3
            if mask.sum() >= 5:
                keep = np.sort(d.animal_id.unique())[mask]
                reduced, _ = reml(*cells(d.loc[d.animal_id.isin(keep)], feature), False)
                fitted.append(dict(**key, spec="min3", ids=len(keep),
                                   calls=int(n[mask].sum()), **reduced))
            rows.append(dict(**key, ids=len(n), calls=len(d), ids_min3=mask.sum(),
                             pooled_ratio=np.exp(diff), equal_ratio=np.exp(delta.mean()),
                             ratio_min3=np.exp(delta[mask].mean()) if mask.any() else np.nan,
                             reml_ratio=primary["ratio"], correlated_ratio=correlated["ratio"],
                             positive=pos, ties=len(n)-nonzero, sign_p=p))
            for i, h in enumerate(np.sort(d.animal_id.unique())):
                animals.append(dict(**key, animal_id=h, n0=int(n[i, 0]), n1=int(n[i, 1]),
                                    mean0_log=m[i, 0], mean1_log=m[i, 1],
                                    log_change=delta[i], shrunken_log_change=shrink[i]))
    frame = pd.DataFrame(rows)
    frame["holm16"] = holm(frame.sign_p)
    save("25_contrasts", frame)
    save("25_models", fitted)
    save("25_animals", animals)


def close(actual, expected, tol=2e-9):
    np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol)


def verify_deletions():
    d = uk_data()
    counts = d.animal_id.value_counts().to_dict()
    ids = sorted(counts)
    a, folds = read("22_influence"), read("22_folds")
    assert len(a) == 90 and len(folds) == 810
    assert set(a.setting) == set(SETTINGS)
    assert not folds.duplicated(["omit", "setting", "test"]).any()
    assert (folds.test != folds.omit).all()
    close(folds.n_full, len(d) - folds.test.map(counts))
    close(folds.n_reduced, folds.n_full - folds.omit.map(counts))
    balanced = folds.setting.ne("published")
    close(folds.loc[balanced, "weight_full"], folds.loc[balanced, "weight_reduced"])
    score_cols = [f"{arm}_{metric}" for arm in ("full", "refit") for metric in METRICS]
    grouped = folds.groupby(["omit", "setting"])[score_cols].mean()
    close(a.set_index(["omit", "setting"]).loc[grouped.index, score_cols], grouped)
    old = pd.read_csv(F / "individual_sensitivity.csv")
    old = old.loc[old.omit != "restrict_min_3"].copy()
    prior = pd.read_csv(F / "individual_by_goat.csv")
    prior = prior.query("cohort == 'paired' and model == 'fixed'").set_index("animal_id")
    for row in a.loc[a.setting == "published"].itertuples():
        historical = old.loc[old.omit == str(row.omit)].iloc[0]
        close([row.refit_ba, row.refit_auc], [historical.balanced_accuracy, historical.within_auc])
        close([row.full_ba, row.full_auc], prior.drop(index=row.omit)[["balanced_accuracy", "within_auc"]].mean())
    for frame in (a, read("23_subsets")):
        for k in METRICS:
            close(frame["loss_" + k], (frame["full_" + k] - frame["refit_" + k])
                  * (-1 if k == "brier" else 1))
    results, runs, ranges = read("23_subsets"), read("23_tests"), read("23_ranges")
    assert len(results) == 638 and len(runs) == 3820
    assert set(results.omit) == {"|".join(map(str, subset)) or "none"
                                 for k in range(6) for subset in combinations(ids, k)}
    assert not runs.duplicated(["omit", "test"]).any()
    assert all(str(r.test) not in r.omit.split("|") for r in runs.itertuples())
    close(runs.n_train, runs.omit.map(results.set_index("omit").n_calls) - runs.test.map(counts))
    z = runs.groupby("omit")[list(METRICS)].mean()
    close(results.set_index("omit").loc[z.index, score_cols[3:]], z)
    compare = results.query("removed == 1").sort_values("omit")
    close(compare[score_cols], a.query("setting == 'fixed_C1'").sort_values("omit")[score_cols])
    for row in ranges.itertuples():
        sel = results[results.removed == row.removed]
        assert len(sel) == comb(10, row.removed)
        if row.donor != "all":
            sel = sel[sel.excludes_99030 == int(row.donor == "excluded")]
        assert len(sel) == row.configurations
        close([row.ba_min, row.ba_q25, row.ba_median, row.ba_q75, row.ba_max],
              np.quantile(sel.refit_ba, [0., .25, .5, .75, 1.]))
        assert (sel.refit_ba <= .5 + 1e-12).sum() == row.at_or_below_half
    assert (results.refit_ba <= .5 + 1e-12).sum() == 31
    assert results.loc[results.refit_ba <= .5 + 1e-12, "excludes_99030"].all()


def check_dense(d, r):
    # Independent call-level check of the restricted likelihood, without
    # reducing observations to class means or sharing the fitted solver.
    if r.spec == "min3":
        n = d.groupby(["animal_id", "y"]).size().unstack()
        d = d.loc[d.animal_id.isin(n.index[n.min(axis=1) >= 3])]
    assert len(d) == r.calls and d.animal_id.nunique() == r.ids
    X = np.column_stack([np.ones(len(d)), d.y.to_numpy() - .5])
    same = np.equal.outer(d.animal_id.to_numpy(), d.animal_id.to_numpy())
    c = (r.rho_est if np.isfinite(r.rho_est) else 0.) * r.sd_slope * r.sd_intercept
    G = np.array([[r.sd_intercept ** 2, c], [c, r.sd_slope ** 2]])
    V = (X @ G @ X.T) * same + np.eye(len(d)) * r.residual_sd ** 2
    y = np.log(d[r.feature].to_numpy())
    Px = np.linalg.solve(V, X)
    info = X.T @ Px
    beta = np.linalg.solve(info, Px.T @ y)
    close(beta, [r.mean_log, r.log_contrast], tol=1e-6)
    close(r.ratio, np.exp(beta[1]), tol=1e-6)
    close(r.se_plugin, np.sqrt(np.linalg.inv(info)[1, 1]), tol=1e-6)
    residual = y - X @ beta
    correction = np.log(d.groupby(["animal_id", "y"]).size()).sum()
    obj = .5 * (np.linalg.slogdet(V)[1] - correction + np.linalg.slogdet(info)[1]
                + residual @ np.linalg.solve(V, residual))
    close(r.objective, obj, tol=1e-6)


def verify_acoustics():
    models, summary, animals = read("25_models"), read("25_contrasts"), read("25_animals")
    data = dict(paired_tasks())
    assert len(summary) == 16 and len(animals) == 228 and len(models) == 44
    assert summary.loc[(summary.task != UK) & (summary.feature == "active_s"), "ids"].sum() == 104
    assert models.converged_starts.min() >= 1
    for r in models.itertuples():
        check_dense(data[r.task], r)
    p = []
    for r in summary.itertuples():
        block = animals[(animals.task == r.task) & (animals.feature == r.feature)]
        change = block.mean1_log - block.mean0_log
        close(change, block.log_change)
        close(np.exp(change.mean()), r.equal_ratio)
        close(np.exp(np.average(block.mean1_log, weights=block.n1)
                     - np.average(block.mean0_log, weights=block.n0)), r.pooled_ratio)
        n = r.ids - r.ties
        tail = min(r.positive, n - r.positive)
        p.append(min(1., 2. * sum(comb(n, i) for i in range(tail + 1)) / 2 ** n))
        mod = models[(models.task == r.task) & (models.feature == r.feature)].set_index("spec")
        close([r.reml_ratio, r.correlated_ratio], mod.loc[["independent", "correlated"], "ratio"])
        assert mod.loc["correlated", "objective"] <= mod.loc["independent", "objective"] + 1e-6
    close(p, summary.sign_p)
    close(holm(p), summary.holm16)
    assert (summary.holm16 < .05).sum() == 3


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check the released tables without new fits.")
    if not parser.parse_args().check:
        deletion()
        hierarchy()
    verify_deletions()
    verify_acoustics()
    print("A22, A23, A25 passed. Audited 810 paired folds, 638 cohorts and 44 REML fits.")
