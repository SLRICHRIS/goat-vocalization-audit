"""Can a train-to-test caller graph predict the fall in macro F1?"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path("extension/src").resolve()))
from design import PANEL

R = Path("extension/tables")
T = Path("followup/tables")
T.mkdir(exist_ok=True, parents=True)
METHODS = [
    "Zero",
    "Exact hashes",
    "Mean",
    "Exposure",
    "Concentration",
    "Affinity",
    "Linear",
    "Ridge",
    "Graph",
]
PREDICTORS = ["exposure", "concentration", "affinity", "inverse_ids", "imbalance"]


def put(d, name):
    d.to_csv(T / f"estimator_{name}.csv", index=False, float_format="%.11g")


def graph(xtr, xte, ytr, gtr, gte, k=5):
    """No test labels, group-held folds, or model predictions enter this function."""
    n = len(ytr)
    p = np.mean(ytr)
    scale = StandardScaler().fit(xtr)
    dist = cdist(scale.transform(xte), scale.transform(xtr))
    idx = np.argsort(dist, axis=1, kind="stable")[:, :k]
    edges = gte[:, None] == gtr[None, :]
    count = edges.sum(axis=1)
    present = count > 0
    share = count / n
    same = np.take_along_axis(edges, idx, axis=1).mean(1)
    enrichment = same - share
    # Conditional on the group size and the observed number of positives,
    # the variance of a random group's positive fraction is hypergeometric.
    m = count.clip(min=1)
    frac = (edges @ ytr) / m
    purity = present * ((frac - p) ** 2 / (p * (1 - p)) - (n - m) / (m * (n - 1)))
    concentration = np.mean(purity)
    weights = np.unique(gtr, return_counts=True)[1] / n
    return dict(
        exposure=present.mean(),
        concentration=concentration,
        affinity=enrichment.mean(),
        inverse_ids=weights @ weights,
        imbalance=abs(2 * p - 1),
        graph=(purity * enrichment).mean(),
        id_neighbour_fraction=same.mean(),
        train=n,
        test=len(xte),
        train_groups=len(weights),
    )


def features():
    d = (
        pd.read_csv(R / "species_features.csv", dtype={"animal_id": str})
        .query("kept")
        .set_index("file")
    )
    meta = pd.read_csv("results/Ungulate_manifest.csv").set_index("file")
    assert len(d) == 2592 and meta.loc[d.index, "sha256"].is_unique
    p = pd.read_csv(R / "species_predictions.csv")
    folds = p[["species", "rep", "file", "file_fold"]].drop_duplicates()
    assert len(folds) == len(d) * 5
    rows = []
    for (species, rep), q in folds.groupby(["species", "rep"]):
        z = d.loc[q.file]
        assert (
            len(z) == d.species.eq(species).sum()
            and z.species.eq(species).all()
            and z.index.is_unique
        )
        x = z[PANEL].to_numpy()
        g = z.animal_id.to_numpy()
        y = z.valence.eq("Positive").astype(int).to_numpy()
        for fold in range(1, 6):
            te = q.file_fold.to_numpy() == fold
            for k in [1, 5, 10]:
                stats = graph(x[~te], x[te], y[~te], g[~te], g[te], k)
                rows.append(dict(species=species, rep=rep, fold=fold, k=k, **stats))
    a = pd.DataFrame(rows)
    put(a, "folds")
    summary = []
    for (species, k), b in a.groupby(["species", "k"]):
        vals = {
            name: np.average(b[name], weights=b.test)
            for name in PREDICTORS + ["graph", "id_neighbour_fraction"]
        }
        summary.append(dict(species=species, k=k, **vals))
    h = pd.DataFrame(summary)
    put(h, "features")
    # Evaluation targets first enter here.
    obs = []
    for (species, model, rep), q in p.groupby(["species", "model", "rep"]):
        obs.append(
            dict(
                species=species,
                model=model,
                rep=rep,
                file_f1=f1_score(q.y, q.file_p > 0.5, average="macro"),
                id_f1=f1_score(q.y, q.id_p > 0.5, average="macro"),
            )
        )
    outcomes = (
        pd.DataFrame(obs).groupby(["species", "model"])[["file_f1", "id_f1"]].mean().reset_index()
    )
    outcomes["gap"] = outcomes.file_f1 - outcomes.id_f1
    matched = outcomes.merge(
        pd.read_csv(R / "species_scores.csv"), on=["species", "model"], validate="1:1"
    )
    assert len(matched) == 14 and np.allclose(matched.gap_x, matched.gap_y, atol=1e-10, rtol=0)
    return h, outcomes


def predict(train, test, method):
    y = train.gap.to_numpy()
    if method in ["Zero", "Exact hashes"]:
        return 0.0
    if method == "Mean":
        return np.mean(y)
    if method == "Ridge":
        scale = StandardScaler().fit(train[PREDICTORS])
        m = Ridge(alpha=6).fit(scale.transform(train[PREDICTORS]), y)
        return m.predict(scale.transform(test[PREDICTORS]))[0]
    if method == "Linear":
        return LinearRegression().fit(train[["graph"]], y).predict(test[["graph"]])[0]
    key = method.lower()
    x = np.maximum(train[key].to_numpy(), 0)
    beta = max(0, np.dot(x, y) / np.dot(x, x)) if np.dot(x, x) > 0 else 0.0
    return beta * max(0, test[key].iloc[0])


def evaluate(h, outcomes):
    rows = []
    for (k, model), q in h.merge(outcomes, on="species").groupby(["k", "model"]):
        assert len(q) == 7
        for s in q.species:
            tr = q[q.species != s]
            te = q[q.species == s]
            for method in METHODS if k == 5 else ["Graph"]:
                v = te.iloc[0]
                pred = predict(tr, te.drop(columns=["id_f1", "gap", "file_f1"]), method)
                pred_raw = v.file_f1 - pred
                rows.append(
                    dict(
                        k=k,
                        model=model,
                        species=s,
                        method=method,
                        train_species=len(tr),
                        file_f1=v.file_f1,
                        id_f1=v.id_f1,
                        observed_gap=v.gap,
                        predicted_gap=pred,
                        corrected_f1=pred_raw,
                        error=pred_raw - v.id_f1,
                        abs_error=abs(pred_raw - v.id_f1),
                    )
                )
    out = pd.DataFrame(rows)
    put(out, "predictions")
    rows = []
    for (k, model, method), q in out.groupby(["k", "model", "method"]):
        base = (
            out[(out.model == model) & (out.method == "Mean")].set_index("species").loc[q.species]
        )
        slope = (
            LinearRegression().fit(q[["predicted_gap"]], q.observed_gap).coef_[0]
            if q.predicted_gap.nunique() > 1
            else np.nan
        )
        loo = [q[q.species != s].abs_error.mean() for s in q.species]
        rows.append(
            dict(
                k=k,
                model=model,
                method=method,
                mae=q.abs_error.mean(),
                rmse=np.sqrt((q.error**2).mean()),
                bias=q.error.mean(),
                worst=q.abs_error.max(),
                wins_vs_mean=(q.abs_error.to_numpy() < base.abs_error.to_numpy()).sum(),
                wins_vs_zero=(q.abs_error < q.observed_gap.abs()).sum(),
                gap_slope=slope,
                omit_min=min(loo),
                omit_max=max(loo),
            )
        )
    z = pd.DataFrame(rows)
    put(z, "scores")
    print(
        z[["k", "model", "method", "mae", "rmse", "bias", "worst", "wins_vs_mean"]]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    evaluate(*features())
