"""Post hoc split stress test, varying only fold assignments within the same labels."""

import argparse

import numpy as np
import pandas as pd
from design import PANEL, T, designs, labels, pairs, source
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def logistic():
    return make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")
    )


def stress():
    d = source()
    y = labels(d)
    x = d[PANEL].to_numpy()
    a, b, _ = pairs(d)
    g = pd.factorize(d.group)[0]
    scores = []
    nested = []
    allpred = {"row": np.arange(len(y)), "truth": y}
    for seed in [17, 31, 42, 67, 101]:
        base = np.full(len(y), -1)
        for i, (_, ix) in enumerate(
            StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(x, y, g)
        ):
            base[ix] = i
        assert base.min() == 0
        rng = np.random.default_rng(seed)
        units = [rng.permutation(np.flatnonzero(y == c)) for c in range(8)]
        for pct in [0, 10, 25, 50, 75, 100]:
            z = base.copy()
            for jj in units:
                pool = jj[: int(len(jj) * pct / 100)]
                z[pool] = rng.permutation(z[pool])
                assert (np.bincount(z[jj], minlength=5) == np.bincount(base[jj], minlength=5)).all()
            bad = pd.Series(z).groupby(g).transform("nunique").to_numpy() > 1
            overlap = z[a] != z[b]
            if pct == 0:
                assert not bad.any() and not overlap.any()
            allpred[f"fold_{seed}_{pct}"] = z
            for name in ["Logistic", "Forest40"]:
                pred = np.full(len(y), -1)
                tuned = pred.copy()
                for fold in range(5):
                    tr = np.flatnonzero(z != fold)
                    te = np.flatnonzero(z == fold)
                    m = (
                        logistic()
                        if name == "Logistic"
                        else RandomForestClassifier(
                            n_estimators=40,
                            n_jobs=1,
                            min_samples_leaf=2,
                            class_weight="balanced",
                            random_state=seed,
                        )
                    )
                    pred[te] = m.fit(x[tr], y[tr]).predict(x[te])
                    # Inner group partition always stays wholly inside the outer training set.
                    if name == "Logistic" and pct in (0, 100):
                        cv = StratifiedGroupKFold(3, shuffle=True, random_state=seed)
                        grid = GridSearchCV(
                            logistic(),
                            {"logisticregression__C": [0.01, 0.1, 1.0, 10.0]},
                            scoring="f1_macro",
                            cv=cv,
                            n_jobs=1,
                        )
                        grid.fit(x[tr], y[tr], groups=g[tr])
                        tuned[te] = grid.predict(x[te])
                        nested.append(
                            dict(
                                seed=seed,
                                pct=pct,
                                fold=fold,
                                best_C=grid.best_params_["logisticregression__C"],
                                inner=grid.best_score_,
                            )
                        )
                assert (pred >= 0).all()
                for model, p in [(name, pred), ("InnerCV", tuned)]:
                    if p.min() < 0:
                        continue
                    scores.append(
                        dict(
                            model=model,
                            seed=seed,
                            pct=pct,
                            exposed=bad.mean(),
                            cross_pairs=overlap.sum(),
                            f1=f1_score(y, p, average="macro"),
                        )
                    )
                    allpred[f"{model}_{seed}_{pct}"] = p
            print("Evaluated", seed, pct, flush=True)
    pd.DataFrame(scores).to_csv(T / "stress_scores.csv", index=False)
    pd.DataFrame(nested).to_csv(T / "stress_inner.csv", index=False)
    pd.DataFrame(allpred).to_csv(
        T / "stress_predictions.csv.gz", compression={"method": "gzip", "mtime": 0}, index=False
    )


def extensions(cache):
    # Matched-file sensitivity to pitch and archive prediction with a frozen encoder.
    rows = []
    latent = {}
    for c in ["IT", "UK"]:
        d = source(c)
        y = labels(d)
        arrays = np.load(cache / (c + ".npz"))
        assert np.array_equal(d.file, arrays["files"])
        latent[c] = (d, arrays["emb"])
        keep = d.f0_hz.notna().to_numpy() & d.praat_hz.notna().to_numpy()
        for name, z in designs(d, c):
            if name not in ["linked", "caller"]:
                continue
            for method in ["f0_hz", "praat_hz"]:
                for panel in ["solo", "added"]:
                    x = d[([method] if panel == "solo" else PANEL + [method])].to_numpy()
                    pred = np.full(len(y), -1)
                    for f in np.unique(z):
                        train = (z != f) & keep
                        test = (z == f) & keep
                        if test.any():
                            pred[test] = logistic().fit(x[train], y[train]).predict(x[test])
                    assert (pred[keep] >= 0).all()
                    rows.append(
                        dict(
                            study=c,
                            panel=panel,
                            n=keep.sum(),
                            method=method,
                            macro_f1=f1_score(y[keep], pred[keep], average="macro"),
                        )
                    )
    pd.DataFrame(rows).to_csv(T / "stress_pitch.csv", index=False)
    a = []
    xs = []
    for c, (d, x) in latent.items():
        sub = labels(d, True) == 1
        a.append(
            pd.DataFrame(dict(country=c, group=(c + d.group[sub]).values, row=np.flatnonzero(sub)))
        )
        xs.append(x[sub])
    meta = pd.concat(a, ignore_index=True)
    x = np.vstack(xs)
    y = (meta.country == "IT").to_numpy(int)
    g = meta.group
    # Fixed, population-weighted ridge logistic on pooled embeddings.
    weights = (1 / g.map(g.value_counts())).to_numpy()
    prob = np.full(len(y), np.nan)
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(x, y, g):
        assert not set(g[tr]).intersection(g[te])
        m = make_pipeline(
            StandardScaler(), LogisticRegression(C=0.01, max_iter=1000, class_weight="balanced")
        )
        prob[te] = m.fit(x[tr], y[tr]).predict_proba(x[te])[:, 1]
    assert np.isfinite(prob).all()
    meta["probability_Italy"] = prob
    meta["evaluation_weight"] = weights
    meta.to_csv(T / "stress_encoder_source.csv", index=False)
    print(
        "YAMNet, study of isolation source",
        f1_score(y, prob >= 0.5, average="macro", sample_weight=weights),
        roc_auc_score(y, prob, sample_weight=weights),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=str, default="data/derived")
    ap.add_argument("--part", default="all")
    args = ap.parse_args()
    from pathlib import Path

    if args.part in ("all", "pitch"):
        extensions(Path(args.cache))
    if args.part in ("all", "folds"):
        stress()
