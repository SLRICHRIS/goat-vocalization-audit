"""Sensitivity of the audio-only block experiment to cross-context fold alignment."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from blocks import PANEL, T, fit, labels, make


def run():
    d, z, fold = make()
    y = labels(d)
    X = d[PANEL].to_numpy()
    _, rank = np.unique(d.token, return_inverse=True)
    r = np.random.default_rng(6525)
    work = []
    designs = {}
    for trial in range(1, 21):
        perms = np.array([r.permutation(5) for _ in range(8)])
        for condition, base in enumerate((fold[0], fold[trial])):
            f = perms[y, base]
            designs[f"trial{trial}_{condition}"] = f
            for model in ["Logistic", "Forest"]:
                work.append((model, 2 * trial + condition, X, y, f, rank))
        assert np.array_equal(
            *[np.bincount(y * 5 + f, minlength=40) for f in list(designs.values())[-2:]]
        )
    inputs = pd.DataFrame({"row": d.index, "truth": y})
    preds = {}
    metrics = []
    with ProcessPoolExecutor(max_workers=4) as jobs:
        for s, p in jobs.map(fit, work):
            m = s["model"]
            t, c = divmod(s["rep"], 2)
            preds[f"{m}_{t}_{c}"] = p
            metrics.append(dict(model=m, trial=t, arm=["block", "shuffle"][c], f1=s["macro_f1"]))
    for kind, values in [("folds", designs), ("predictions", preds)]:
        pd.concat([inputs, pd.DataFrame(values)], axis=1).to_csv(
            T / f"alignment_{kind}.csv.gz", compression={"method": "gzip", "mtime": 0}, index=False
        )
    b = (
        pd.DataFrame(metrics)
        .pivot(index=["model", "trial"], columns="arm", values="f1")
        .reset_index()
    )
    b["loss"] = b.shuffle - b.block
    b.to_csv(T / "alignment_scores.csv", index=False, float_format="%.11g")
    print(b.groupby("model").loss.agg(["min", "mean", "max"]))
    original = pd.read_csv(T / "blocks_predictions.csv.gz")
    assert np.array_equal(original.row, d.index)
    rows = []
    for model in ["Logistic", "Forest"]:
        for ctx, q in d.groupby("context"):
            u = original[original.row.isin(q.index)]
            rec = np.array([np.mean(u.truth == u[model + "_" + str(j)]) for j in range(100)])
            rows.append(
                dict(
                    model=model,
                    context=ctx,
                    files=len(u),
                    groups=q.group.nunique(),
                    block_recall=rec[0],
                    shuffle_mean=rec[1:].mean(),
                    loss=rec[1:].mean() - rec[0],
                    shuffle_lo=np.quantile(rec[1:], 0.025),
                    shuffle_hi=np.quantile(rec[1:], 0.975),
                )
            )
    result = pd.DataFrame(rows)
    result.to_csv(T / "alignment_context.csv", index=False, float_format="%.11g")
    print(result[["model", "context", "block_recall", "shuffle_mean", "loss"]].round(3))


if __name__ == "__main__":
    run()
