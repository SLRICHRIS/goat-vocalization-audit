"""Does holding contiguous ranges of filename numbers together matter for audio-only models?"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path("extension/src").resolve()))
from bench import classifier
from design import PANEL, labels, source

T = Path("followup/tables")
T.mkdir(exist_ok=True, parents=True)
R = 99


def make():
    d = source()
    d = d[d.groupby("group").context.transform("nunique").eq(1)].copy()
    d["token"] = d.file.map(lambda s: int(Path(s).name.split(".")[1], 36))
    assert (
        len(d) == 4142
        and d.groupby("group").token.nunique().max() == 1
        and d.groupby("token").context.nunique().max() == 1
    )
    z = d.groupby("token", sort=True).agg(
        context=("context", "first"), size=("file", "size"), groups=("group", "nunique")
    )
    z["observed"] = -1
    for _, a in z.groupby("context"):
        mid = a["size"].cumsum() - a["size"] / 2
        z.loc[a.index, "observed"] = (5 * mid / a["size"].sum()).astype(int)
    assert z.groupby("context")["observed"].nunique().min() == 5
    rng = np.random.default_rng(84176)
    draws = np.tile(z.observed.to_numpy()[:, None], (1, R))
    for ix in z.groupby(["context", "size", "groups"]).indices.values():
        draws[ix] = rng.permuted(draws[ix], axis=0)
    z = pd.concat(
        [z, pd.DataFrame(draws, index=z.index, columns=[f"shuffle{i + 1}" for i in range(R)])],
        axis=1,
    )
    fold = z.loc[d.token].iloc[:, 3:].to_numpy().T
    assert len(fold) == R + 1
    return d, z, fold


def fit(task):
    model, rep, X, y, fold, testtoken = task
    pred = np.zeros_like(y)
    nearest = np.zeros(len(y))
    for j in range(5):
        train = fold != j
        m = classifier(model, 42)
        m.fit(X[train], y[train])
        pred[~train] = m.predict(X[~train])
        tok = np.unique(testtoken[train])
        tx = testtoken[~train]
        k = np.searchsorted(tok, tx)
        nearest[~train] = np.minimum(
            abs(tx - tok[np.maximum(0, k - 1)]), abs(tx - tok[np.minimum(k, len(tok) - 1)])
        )
    assert nearest.min() > 0
    score = dict(
        model=model,
        rep=rep,
        macro_f1=f1_score(y, pred, average="macro"),
        accuracy=np.mean(y == pred),
        median_nearest_rank=np.median(nearest),
    )
    return score, pred


def run():
    d, z, fold = make()
    z.to_csv(T / "blocks_folds.csv")
    X = d[PANEL].to_numpy()
    y = labels(d)
    _, rank = np.unique(d.token, return_inverse=True)
    works = [
        (model, i, X, y, f, rank) for i, f in enumerate(fold) for model in ["Logistic", "Forest"]
    ]
    out = []
    pred = pd.DataFrame(dict(row=d.index, truth=y, token=d.token.to_numpy()))
    predictions = {}
    with ProcessPoolExecutor(max_workers=3) as ex:
        for item, p in ex.map(fit, works):
            out.append(item)
            predictions[item["model"] + "_" + str(item["rep"])] = p
            if len(out) % 20 == 0:
                print(len(out), "fits of five folds each", flush=True)
    pd.concat([pred, pd.DataFrame(predictions)], axis=1).to_csv(
        T / "blocks_predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    q = pd.DataFrame(out)
    q.to_csv(T / "blocks_scores.csv", index=False, float_format="%.12g")
    tab = []
    for model, b in q.groupby("model"):
        base = b.iloc[0]
        shuffled = b.iloc[1:]
        obs = base.macro_f1
        p = (1 + (shuffled.macro_f1 <= obs).sum()) / len(b)
        tab.append(
            dict(
                model=model,
                blocked=obs,
                permuted=shuffled.macro_f1.mean(),
                difference=shuffled.macro_f1.mean() - obs,
                shuffle_lo=shuffled.macro_f1.quantile(0.025),
                shuffle_hi=shuffled.macro_f1.quantile(0.975),
                p_lower=p,
                bonferroni=min(1, 2 * p),
                median_rank=base.median_nearest_rank,
                random_median_rank=shuffled.median_nearest_rank.median(),
                tokens=len(z),
                eligible_files=len(y),
                groups=z.groups.sum(),
                mean_reassigned=(fold[1:] != fold[:1]).mean(),
            )
        )
    ans = pd.DataFrame(tab)
    ans.to_csv(T / "blocks_summary.csv", index=False, float_format="%.12g")
    print(ans.T)


if __name__ == "__main__":
    run()
