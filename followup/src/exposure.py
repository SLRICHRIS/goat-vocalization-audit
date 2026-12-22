"""Reciprocal swaps of Italian source groups using the fixed original testing split."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path("extension/src").resolve()))
from bench import classifier
from design import PANEL, components, exclusions, labels, source

T = Path("followup/tables")
T.mkdir(exist_ok=True, parents=True)
K = 8125
STEPS = [0, 10, 20, 40, 50, 60, 80, 90, 100]
MODELS = ["Logistic", "Forest"]


def put(df, name):
    csv = name.endswith(".gz")
    df.to_csv(
        T / ("exposure_" + name + ("" if csv else ".csv")),
        index=False,
        float_format="%.10g",
        compression={"method": "gzip", "mtime": 0} if csv else None,
    )


def design(d):
    rng = np.random.default_rng(K)
    test = d.split.eq("testing").to_numpy()
    ok = (d.groupby("group").context.transform("nunique") == 1).to_numpy()
    clean = ok & ~exclusions(d)["connected"] & ~test
    cc = components(d)
    assert not np.intersect1d(cc[test], cc[clean]).size
    tr = d[clean].groupby("group").indices
    train = {k: np.flatnonzero(clean)[v] for k, v in tr.items()}
    te = {k: np.flatnonzero(test)[v] for k, v in d[test].groupby("group").indices.items()}
    used = set(train) & set(te)
    assert len(used) == 436
    plan = d[["file", "context", "group", "split"]].copy()
    plan.insert(0, "row", d.index)
    plan["role"] = np.where(test, "other_test", "unused")
    plan.loc[clean & ~d.group.isin(used), "role"] = "backbone"
    plan["pair"] = -1
    plan["side"] = "-"
    n = 0
    for ctx, v in d[d.group.isin(used)].groupby("context", sort=True):
        ids = rng.permutation(sorted(v.group.unique())).tolist()
        if len(ids) % 2:
            ids.pop()
        ids.sort(key=lambda h: len(train[h]))
        for a, b in zip(ids[::2], ids[1::2]):
            if rng.integers(2):
                a, b = b, a
            count = min(len(train[a]), len(train[b]))
            for side, key in zip("AB", (a, b)):
                plan.loc[d.group.eq(key), ["pair", "side"]] = [n, side]
                plan.loc[rng.choice(train[key], count, replace=False), "role"] = "candidate"
                plan.loc[te[key], "role"] = "panel"
            n += 1
    assert n == 216
    assert plan.role.value_counts().backbone == 589
    return plan


def run(model):
    d = source()
    X = d[PANEL].to_numpy()
    y = labels(d)
    plan = design(d)
    if model == MODELS[0]:
        put(plan, "plan")
    pair = plan.pair.to_numpy()
    N = pair.max() + 1
    inds = np.arange(N)
    test = plan.index[plan.role == "panel"].to_numpy()
    g = pair[test]
    sideA = plan.side.eq("A").to_numpy()
    A = sideA[test]
    U = plan.role.eq("candidate").to_numpy()
    backbone = plan.role.eq("backbone").to_numpy()
    weights = 1 / plan.loc[test].groupby("group").group.transform("size").to_numpy()
    yi = y[test]
    assert np.isclose(weights.sum(), 2 * N)
    base_counts = None

    def predict(sel, seed, idx=test):
        nonlocal base_counts
        take = backbone | (U & (sel[pair] == sideA))
        now = np.bincount(y[take])
        if base_counts is None:
            base_counts = now
        assert np.array_equal(base_counts, now)
        assert plan.group[take].nunique() == 340 + N
        assert not d.split[take].eq("testing").any()
        assert np.array_equal(d.group[idx].isin(d.group[take]), sel[pair[idx]] == sideA[idx])
        m = classifier(model, seed)
        m.fit(X[take], y[take])
        return m.predict_proba(X[idx])

    def score(p):
        return p.argmax(1), p[np.arange(len(test)), yi]

    def avg(ps, ii):
        return np.average(ps[ii], weights=weights[ii])

    metrics = []
    preds = []
    # Sample paths through allocations. Include the two fixed endpoints only once.
    for r in range(12):
        seq = np.random.default_rng(9090 + r).permutation(inds)
        for pct in STEPS:
            if r and pct in [0, 100]:
                continue
            sel = np.zeros(N, bool)
            sel[seq[: round(N * pct / 100)]] = True
            p = predict(sel, 42)
            yp, z = score(p)
            preds.append(
                pd.DataFrame(
                    dict(
                        path=r,
                        target_pct=pct,
                        row=test,
                        seen=(sel[g] == A).astype(int),
                        pred=yp,
                        p_true=z,
                    )
                )
            )
            for panel, mask in zip("AB", [A, ~A]):
                dose = pct if panel == "A" else 100 - pct
                metrics.append(
                    dict(
                        model=model,
                        path=r,
                        panel=panel,
                        dose=dose,
                        realized=np.mean(sel if panel == "A" else ~sel),
                        n_train=base_counts.sum(),
                        test_files=mask.sum(),
                        groups=N,
                        macro_f1=f1_score(
                            yi[mask], yp[mask], average="macro", sample_weight=weights[mask]
                        ),
                        accuracy=avg(yp == yi, mask),
                        p_true=avg(z, mask),
                        file_f1=f1_score(yi[mask], yp[mask], average="macro"),
                    )
                )
    put(pd.concat(preds), f"{model}_predictions.csv.gz")
    put(pd.DataFrame(metrics), f"{model}_paths")
    # Single fair-coin assignment for a Fisher test; flip one pair at a time
    # against that background for the local paired contrast.
    sel = np.random.default_rng(15868).integers(0, 2, N).astype(bool)
    p = predict(sel, 42)
    other = np.zeros_like(p)
    for j in inds:
        change = sel.copy()
        change[j] = ~sel[j]
        other[g == j] = predict(change, 42, test[g == j])
    seen = sel[g] == A
    y0, z0 = score(p)
    y1, z1 = score(other)
    put(
        pd.DataFrame(
            dict(
                row=test,
                pair=g,
                seen=seen.astype(int),
                truth=yi,
                pred=y0,
                p_true=z0,
                swapped_pred=y1,
                swapped_p_true=z1,
            )
        ),
        f"{model}_swaps",
    )
    print(model, len(test), N, base_counts, sel.sum(), flush=True)


def endpoint_interval(e):
    """Resample paired sources by context, retaining reciprocal predictions."""
    groups = e[["pair", "truth"]].drop_duplicates().sort_values("pair")
    rng = np.random.default_rng(10716)
    draws = np.zeros((10000, len(groups)))
    for _, b in groups.groupby("truth"):
        draws[:, b.pair.to_numpy()] = rng.multinomial(
            len(b), np.full(len(b), 1 / len(b)), size=len(draws)
        )
    cm = np.zeros((len(groups), 2, 2, 8, 8))
    weight = 1 / e.groupby(["pair", "side", "seen"]).row.transform("size").to_numpy()
    np.add.at(cm, (e.pair, (e.side == "B").astype(int), e.seen, e.truth, e.pred), weight)

    def score(weights):
        counts = (weights @ cm.reshape(len(groups), -1)).reshape(-1, 2, 2, 8, 8)
        f1 = 2 * np.diagonal(counts, axis1=-2, axis2=-1) / (counts.sum(-2) + counts.sum(-1))
        x = f1.mean(axis=(1, 3))
        return x[:, 1] - x[:, 0]

    point = score(np.ones((1, len(groups))))[0]
    ci = np.quantile(score(draws), [0.025, 0.975])
    return point, ci


def combine():
    plan = pd.read_csv(T / "exposure_plan.csv").set_index("row")
    plan["truth"] = pd.Categorical(plan.context).codes
    panels = plan[plan.role == "panel"]
    out = []
    contrasts = []
    doses = []
    contexts = []
    for model in MODELS:

        def read(s):
            return pd.read_csv(T / f"exposure_{model}_{s}")

        paths = read("paths.csv")
        cols = ["realized", "macro_f1", "accuracy", "p_true", "file_f1"]
        curve = paths.groupby(["dose", "path"])[cols].mean().reset_index()
        curve.insert(0, "model", model)
        doses.append(curve)
        m = curve.groupby("dose")[cols].mean()
        E = (
            read("predictions.csv.gz")
            .query("target_pct==0 or target_pct==100")
            .join(panels[["pair", "truth", "side", "context"]], on="row")
        )
        S = read("swaps.csv").join(panels[["side", "context"]], on="row")
        S["correct"] = S.pred.eq(S.truth)
        S["local_p"] = (S.p_true - S.swapped_p_true) * (2 * S.seen - 1)
        S["local_acc"] = (S.correct.astype(int) - S.swapped_pred.eq(S.truth).astype(int)) * (
            2 * S.seen - 1
        )
        E["correct"] = E.pred.eq(E.truth)
        keys = ["pair", "context"]
        e = E.groupby(keys + ["seen"])[["correct", "p_true"]].mean()
        s = S.groupby(keys + ["seen"])[["correct", "p_true", "local_p", "local_acc"]].mean()

        def diff(a):
            return a.xs(1, level="seen") - a.xs(0, level="seen")

        B = (
            diff(e)
            .rename(columns={"correct": "endpoint_acc", "p_true": "endpoint_p"})
            .join(diff(s)[["p_true", "correct"]].add_prefix("random_"))
            .join(s.groupby(level=keys)[["local_p", "local_acc"]].mean())
            .reset_index()
        )
        B.insert(0, "model", model)
        assert len(B) == 216
        contrasts.append(B)
        rng = np.random.default_rng(2115)
        for ctx, q in [("All", B), *list(B.groupby("context"))]:
            stats = dict(model=model, context=ctx, pairs=len(q))
            for col in ["local_p", "local_acc", "endpoint_p", "endpoint_acc"]:
                u = q[col].to_numpy()
                draws = rng.integers(0, len(q), size=(10000, len(q)))
                low, high = np.quantile(u[draws].mean(1), [0.025, 0.975])
                stats.update({col: u.mean(), col + "_lo": low, col + "_hi": high})
            contexts.append(stats)
        z = B.random_p_true.to_numpy()
        # Conditional randomization reference under the sharp null of no
        # allocation effect on any test probability. Fixed training algorithm.
        ge = 0
        rng = np.random.default_rng(13090)
        for _ in range(100):
            ref = (rng.integers(0, 2, (1000, len(z))) * 2 - 1) @ z
            ge += np.sum(np.abs(ref) >= abs(z.sum()) - 1e-10)
        obs = (ge + 1) / 100001
        point, ci = endpoint_interval(E)
        assert np.isclose(point, m.macro_f1.iloc[-1] - m.macro_f1.iloc[0])
        out.append(
            dict(
                model=model,
                train=paths.n_train.iloc[0],
                files=len(S),
                pairs=len(B),
                f1_zero=m.macro_f1.iloc[0],
                f1_full=m.macro_f1.iloc[-1],
                f1_change=m.macro_f1.iloc[-1] - m.macro_f1.iloc[0],
                f1_lo=ci[0],
                f1_hi=ci[1],
                f1_rho=spearmanr(m.realized, m.macro_f1).statistic,
                ascending_steps=(np.diff(m.macro_f1) > 0).sum(),
                p_zero=m.p_true.iloc[0],
                p_full=m.p_true.iloc[-1],
                coin_diff=z.mean(),
                coin_a_groups=int(S.loc[S.side.eq("A") & S.seen.eq(1), "pair"].nunique()),
                randomization_exceedances=ge,
                p=obs,
                bonferroni=min(1, 2 * obs),
                local_gain=B.local_p.mean(),
                local_positive=(B.local_p > 0).sum(),
                local_acc=B.local_acc.mean(),
            )
        )
    put(pd.concat(contrasts), "contrasts")
    put(pd.DataFrame(contexts), "context")
    put(pd.concat(doses), "doses")
    put(pd.DataFrame(out), "summary")
    print(pd.DataFrame(out).T)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS + ["combine", "all"], default="all")
    mode = ap.parse_args().model
    for model in MODELS:
        if mode in ("all", model):
            run(model)
    if mode in ("all", "combine"):
        combine()
