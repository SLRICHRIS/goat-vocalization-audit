"""Generate classification metrics, group-conditional intervals and paired contrasts."""

import argparse

import numpy as np
import pandas as pd
from contrasts import adjust, cluster, contrast
from design import T, designs, labels, pairs, source
from sklearn.metrics import (
    average_precision_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)

COMMON = ["Majority", "Logistic", "SVM", "Forest", "XGBoost"]
AUDIO = ["WaveCNN", "ResNet18", "YAMNet"]


def read_model(c, name):
    return pd.read_csv(
        T / (f"italy_predictions_{name}.csv.gz" if name in COMMON else f"{c}_neural_{name}.csv.gz")
    )


def scores(y, p, z, groups):
    k = p.shape[1]
    hit = z == y
    a = p.max(1)
    ece = sum(
        abs((hit[x] - a[x]).sum())
        for i in range(10)
        if (x := (np.minimum(9, (a * 10).astype(int)) == i)).any()
    ) / len(y)
    yt = np.eye(k)[y]
    lo, hi = cluster(y, z, groups)
    pr, re, f1, support = precision_recall_fscore_support(y, z, labels=range(k), zero_division=0)
    auc = roc_auc_score(yt, p, average=None)
    ap = average_precision_score(yt, p, average=None)
    return (
        dict(
            n=len(y),
            groups=len(set(groups)),
            macro_f1=f1.mean(),
            low=lo,
            high=hi,
            accuracy=hit.mean(),
            precision=pr.mean(),
            balanced_accuracy=re.mean(),
            mcc=matthews_corrcoef(y, z),
            macro_auroc=auc.mean(),
            macro_ap=ap.mean(),
            brier_sum=np.square(yt - p).sum(1).mean(),
            ece_top10=ece,
        ),
        [
            dict(
                label=i, n=support[i], precision=pr[i], recall=re[i], f1=f1[i], auc=auc[i], ap=ap[i]
            )
            for i in range(k)
        ],
    )


def audit():
    d = source()
    n = pd.read_csv(T / "italy_design.csv")
    a, b, duration = pairs(d)
    out = []
    for protocol, z in designs(d):
        assert (z == n[protocol]).all()
        crossed = z[a] != z[b]
        exposed = np.zeros(len(z), bool)
        exposed[a[crossed]] = True
        exposed[b[crossed]] = True
        keep = z >= 0

        def leak(key):
            mixed = pd.Series(z).groupby(d[key]).transform("nunique") > 1
            return int((mixed & keep).sum())

        out.append(
            dict(
                protocol=protocol,
                n=keep.sum(),
                exact=leak("sha256"),
                excerpt=(exposed & keep).sum(),
                group=leak("group"),
                pairs=crossed.sum(),
            )
        )
    d = pd.DataFrame(out)
    assert d.query("protocol=='linked'").iloc[0][["pairs", "excerpt", "group", "exact"]].sum() == 0
    d.to_csv(T / "italy_exposure.csv", index=False)


def main(partial):
    scores_all = []
    per_class = []
    by_fold = []
    gaps = []
    audit()
    for c in ["IT", "UK"]:
        d = source(c).reset_index(drop=True)
        for name in (COMMON if c == "IT" else []) + AUDIO:
            try:
                pred = read_model(c, name)
            except FileNotFoundError:
                if partial:
                    continue
                raise
            f1cache = {}
            for (task, protocol, seed), df in pred.groupby(["task", "protocol", "seed"]):
                df = df.sort_values("row")
                k = 2 if task == "isolation" else d.context.nunique()
                ii = df.row.to_numpy()
                y = df.truth.to_numpy()
                z = df.pred.to_numpy()
                p = df[[f"p{j}" for j in range(k)]].to_numpy()
                g = pd.factorize(d.group[ii])[0]
                assert len(np.unique(ii)) == len(ii)
                assert (
                    np.allclose(p.sum(1), 1, atol=1e-6)
                    and (labels(d, task == "isolation")[ii] == y).all()
                )
                assert (p.max(1) - p[np.arange(len(p)), z]).max() < 1e-7
                info = dict(study=c, model=name, task=task, protocol=protocol, seed=seed)
                s, cs = scores(y, p, z, g)
                scores_all.append({**info, **s})
                per_class.extend([{**info, **q} for q in cs])
                for fold, part in df.groupby("fold"):
                    pr, re, f, _ = precision_recall_fscore_support(
                        part.truth, part.pred, labels=range(k), zero_division=0
                    )
                    by_fold.append(
                        dict(
                            **info,
                            fold=fold,
                            n=len(part),
                            macro_f1_fixed_labels=f.mean(),
                            accuracy=(part.truth == part.pred).mean(),
                        )
                    )
                if protocol != "supplied":
                    f1cache[task, protocol, seed] = (y, z, g)
            strict = "linked" if c == "IT" else "caller"
            for (task, protocol, seed), (y, z, g) in f1cache.items():
                if seed != 42 or protocol not in ("random", "matched"):
                    continue
                a, b, h = f1cache[task, strict, seed]
                assert np.array_equal(y, a) and np.array_equal(g, h)
                s = contrast(
                    y,
                    z,
                    b,
                    g,
                    swap=(
                        c == "IT"
                        and task == "context"
                        and protocol == "random"
                        and name != "Majority"
                    ),
                )
                gaps.append(
                    dict(
                        study=c,
                        task=task,
                        model=name,
                        protocol=protocol,
                        strict=strict,
                        seed=seed,
                        retention=s["right_f1"] / s["left_f1"] if s["left_f1"] else np.nan,
                        **s,
                    )
                )
            print("Computed", name, c, flush=True)
    for fn, rows in [
        ("benchmark", scores_all),
        ("by_label", per_class),
        ("folds", by_fold),
        ("gaps", gaps),
    ]:
        p = pd.DataFrame(rows)
        if fn == "gaps":
            p = adjust(p)
        p.to_csv(T / ("scores_" + fn + ".csv"), index=False, float_format="%.10g")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--partial", action="store_true")
    main(ap.parse_args().partial)
