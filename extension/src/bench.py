"""Italian file, group and fixed-test benchmarks. No parameters are selected on test data."""

import argparse

import numpy as np
import pandas as pd
from design import PANEL, T, designs, exclusions, labels, pairs, source
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import DMatrix, XGBClassifier


def classifier(name, seed=42):
    if name == "Majority":
        return DummyClassifier(strategy="most_frequent")
    if name in ("Logistic", "YAMNet"):
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=0.1 if name == "YAMNet" else 1,
                class_weight="balanced",
                max_iter=700,
                solver="lbfgs",
            ),
        )
    if name == "SVM":
        return make_pipeline(
            StandardScaler(),
            SVC(C=3, class_weight="balanced", kernel="rbf", probability=True, random_state=seed),
        )
    if name == "Forest":
        return RandomForestClassifier(
            n_estimators=120,
            min_samples_leaf=2,
            class_weight="balanced",
            n_jobs=1,
            random_state=seed,
        )
    if name == "XGBoost":
        return XGBClassifier(
            n_estimators=80,
            max_depth=4,
            learning_rate=0.1,
            n_jobs=1,
            tree_method="hist",
            random_state=seed,
        )
    raise KeyError(name)


def fit(name, x, y, tr, seed=42):
    m = classifier(name, seed)
    kw = {"sample_weight": compute_sample_weight("balanced", y[tr])} if name == "XGBoost" else {}
    m.fit(x[tr], y[tr], **kw)
    return m


def scored(te, y, proba, task, protocol, fold, seed=42):
    b = pd.DataFrame(
        dict(
            row=te,
            task=task,
            protocol=protocol,
            fold=fold,
            seed=seed,
            truth=y[te],
            pred=proba.argmax(1),
        )
    )
    for j in range(proba.shape[1]):
        b["p" + str(j)] = proba[:, j]
    return b


def fixed_design(d):
    out = d[
        [
            "file",
            "context",
            "group",
            "split",
            "test_overlap",
            "exact_train_copy",
            "same_stem_as_train",
        ]
    ].copy()
    a, b, r = pairs(d)
    longest = np.zeros(len(d))
    for i, j, t in zip(a, b, r):
        if d.split[i] != d.split[j]:
            longest[i] = max(longest[i], t)
            longest[j] = max(longest[j], t)
    out["longest_cross_s"] = longest
    for k, v in designs(d):
        out[k] = v
    for k, v in exclusions(d).items():
        out["remove_" + k] = v
    out.index.name = "row"
    out.to_csv(T / "italy_design.csv")


def benchmark(name):
    d = source()
    x = d[PANEL].to_numpy()
    allpred = []
    imp = []
    for k, z in designs(d):
        for j in np.unique(z[z >= 0]):
            tr, te = np.flatnonzero(z != j), np.flatnonzero(z == j)
            for task in ["context", "isolation"]:
                y = labels(d, task == "isolation")
                m = fit(name, x, y, tr)
                p = m.predict_proba(x[te])
                # SVM class uses the largest calibrated probability for consistency with the other models.
                allpred.append(scored(te, y, p, task, k, j))
                if name == "XGBoost" and task == "context" and k in ["random", "linked"]:
                    contrib = m.get_booster().predict(DMatrix(x[te], nthread=1), pred_contribs=True)
                    raw = m.predict(x[te], output_margin=True)
                    assert np.allclose(contrib.sum(-1), raw, atol=2e-5)
                    for i, f in enumerate(PANEL):
                        imp.append(
                            dict(
                                protocol=k,
                                fold=j,
                                feature=f,
                                mean_absolute_shap=abs(contrib[:, :, i]).mean(),
                            )
                        )
        print("Completed", name, k, flush=True)
    if imp:
        pd.DataFrame(imp).to_csv(T / "italy_treeshap.csv", index=False)
    pd.concat(allpred).to_csv(
        T / f"italy_predictions_{name}.csv.gz",
        compression={"method": "gzip", "mtime": 0},
        index=False,
        float_format="%.9g",
    )


def sameclass(y, removed, pool, rng, groups=None):
    blocks = []
    for c in np.unique(y):
        need = np.sum(removed & (y == c))
        choices = np.flatnonzero(pool & (y == c))
        assert need <= len(choices)
        if groups is not None:
            # Sample groups as blocks. Truncate only the final group in each class.
            gid = groups[choices]
            order = rng.permutation(np.unique(gid))
            keys = {v: i for i, v in enumerate(order)}
            ix = np.argsort([keys[u] for u in gid] + np.array(rng.random(len(gid))))
            blocks.append(choices[ix[:need]])
        else:
            blocks.append(rng.choice(choices, need, replace=False))
    out = np.concatenate(blocks)
    assert np.array_equal(np.bincount(y[out]), np.bincount(y[removed]))
    return out


def remove(name):
    d = source()
    y = labels(d)
    x = d[PANEL].to_numpy()
    test = d.split.eq("testing").to_numpy()
    te = np.flatnonzero(test)
    conditions = exclusions(d)
    pred = pd.DataFrame({"row": te, "truth": y[te]})
    rows = {}

    def run(key, drop):
        tr = np.flatnonzero(~test & ~drop)
        assert not np.intersect1d(tr, te).size
        m = fit(name, x, y, tr)
        rows[key] = m.predict_proba(x[te]).argmax(1)

    run("original", np.zeros(len(y), bool))
    for k, rem in conditions.items():
        run(k, rem)
        # Model parameters and random_state held fixed across deletions.
        for rep in range(20 if name == "Logistic" else 5):
            for method in (
                ["class", "random", "block"] if k in ("direct_250", "source") else ["class"]
            ):
                rng = np.random.default_rng(8020 + rep)
                pool = ~test & ~conditions["direct_250"] if k != "source" else ~test
                drop = np.zeros(len(y), bool)
                if method == "random":
                    sel = rng.choice(np.flatnonzero(pool), int(rem.sum()), replace=False)
                else:
                    sel = sameclass(
                        y, rem, pool, rng, d.group.to_numpy() if method == "block" else None
                    )
                drop[sel] = True
                assert drop.sum() == rem.sum() and not (drop & test).any()
                run(f"{k}_{method}_{rep:02d}", drop)
        print("Removed", name, k, rem.sum(), flush=True)
    pd.concat([pred, pd.DataFrame(rows)], axis=1).to_csv(
        T / f"italy_removal_{name}.csv", index=False
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="all")
    ap.add_argument("--remove-only", action="store_true")
    args = ap.parse_args()
    if args.model in ("all", "Logistic"):
        fixed_design(source())
    for model in (
        ["Majority", "Logistic", "SVM", "Forest", "XGBoost"]
        if args.model == "all"
        else [args.model]
    ):
        if not args.remove_only:
            benchmark(model)
        if model in ["Forest", "Logistic", "XGBoost"]:
            remove(model)
