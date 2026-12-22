"""Paired refit summaries and checks from per-ID sufficient statistics."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

T = Path("refits/tables")
A = Path("audit/tables")
KEY = ["task", "draw", "rep"]
GROUP = KEY[:2]
CM = ["tn", "fp", "fn", "tp"]
ARMS = ["file", "strict"]
HOW = ["unit", "call"]
METRICS = ["f1", "brier"]
BOTH = "Seven species"
N = 256


def read(name):
    return pd.read_csv(T / ("31_" + name + ".csv.gz"), float_precision="round_trip")


def score(cells, w):
    data = cells.merge(w, on=GROUP + ["unit"], validate="many_to_one")
    assert (data.multiplicity > 0).all() and len(cells) == len(data)
    n = data[["file_" + k for k in CM]].sum(axis=1)
    assert (n > 0).all()
    for group in [("tn", "fp"), ("fn", "tp")]:
        x, y = group
        assert (data.file_tn >= 0).all()
        assert np.all(
            data["file_" + x] + data["file_" + y]
            == data["strict_" + x] + data["strict_" + y]
        )
    res = {}
    for h in HOW:
        wt = data.multiplicity / (n if h == "unit" else 1)
        keys = [data[q] for q in KEY]
        for arm in ARMS:
            cols = [arm + "_" + v for v in CM + ["loss"]]
            a = data[cols].multiply(wt, axis=0).groupby(keys).sum()
            tn, fp, fn, tp, loss = (a[c] for c in cols)
            N = tn + tp + fp + fn
            assert ((tn + fp > 0) & (tp + fn > 0)).all()
            res[f"{h}_{arm}_f1"] = tn / (2 * tn + fp + fn) + tp / (2 * tp + fp + fn)
            res[f"{h}_{arm}_brier"] = loss / N
    return pd.DataFrame(res)


def validate(r, w, c):
    assert len(r) == N * 21 + 21 and not r.duplicated(KEY).any()
    assert len(w) == (N + 1) * 167 and not w.duplicated(GROUP + ["unit"]).any()
    assert not c.duplicated(KEY + ["unit"]).any()
    assert w.groupby(GROUP).multiplicity.sum().equals(w.groupby(GROUP).size())
    assert set(r.draw) == set(range(-1, N))
    assert r.groupby(GROUP).rep.nunique().eq(3).all()
    assert len(w[w.draw == -1]) == 167 and (w[w.draw == -1].multiplicity == 1).all()
    assert r[r.draw == -1].status.eq("ok").all()
    assert (
        c.groupby(KEY)
        .size()
        .equals(r[r.status == "ok"].set_index(KEY).sort_index().units)
    )
    observed = score(c, w)
    expected = r.query("status=='ok'").set_index(KEY).sort_index()
    pd.testing.assert_frame_equal(
        observed, expected[observed.columns], atol=1e-11, rtol=1e-11
    )
    # Original score tables retain more precision than rounded predictions for 0.5 ties.
    orig = pd.read_csv(A / "19_outer.csv")
    orig = orig[orig.task.isin(r.task)].set_index(["task", "rep", "weight", "policy"])
    for row in r[r.draw == -1].itertuples():
        for h in HOW:
            for arm in ARMS:
                old = orig.loc[(row.task, row.rep, h, arm)]
                for metric in METRICS:
                    assert np.isclose(
                        old[metric],
                        getattr(row, f"{h}_{arm}_{metric}"),
                        atol=1e-9,
                        rtol=0,
                    )
    goat = (
        r[(r.task == "Goat") & (r.rep == 0) & (r.draw >= 0)]
        .set_index("draw")
        .sort_index()
    )
    known = (
        pd.read_csv(A / "27_draws.csv")
        .query("task=='Goat' and source=='cluster'")
        .set_index("draw")
        .sort_index()
    )
    assert (goat.status == known.status).all() and (goat.units == known.units).all()
    for arm in ARMS:
        for metric in METRICS:
            col = arm + "_" + metric
            np.testing.assert_allclose(
                goat["unit_" + col], known[col], atol=1e-9, rtol=0, equal_nan=True
            )
    print(
        "Verified every successful refit score from per-animal counts and losses, all 84 original rows and 256 prior goat-valence attempts."
    )


def frozen(w, c):
    # Original, full-precision per-animal results repeated only for active IDs.
    b = c[c.draw == -1].drop(columns="draw")
    keep = w[w.multiplicity > 0][GROUP + ["unit"]].merge(b, on=["task", "unit"])
    a = score(keep, w)
    return a


def ratios(x):
    z = {}
    for name, t in x.items():
        for metric in METRICS:
            u = t["unit_strict_" + metric] - t["unit_file_" + metric]
            v = t["call_strict_" + metric] - t["call_file_" + metric]
            for h, e in [("unit", u), ("call", v), ("unit_minus_call", u - v)]:
                z[f"{name}_{h}_{metric}"] = e
    return pd.DataFrame(z)


def stats(a):
    values = np.asarray(a, float)
    assert np.isfinite(values).all()
    lo, q10, md, q90, hi = np.quantile(values, [0.025, 0.1, 0.5, 0.9, 0.975])
    return dict(
        n=len(values),
        mean=values.mean(),
        median=md,
        lo=lo,
        q10=q10,
        q90=q90,
        hi=hi,
        sd=values.std(ddof=1),
        mcse_mean=values.std(ddof=1) / np.sqrt(len(values)),
        positive=(values > 0).sum(),
        negative=(values < 0).sum(),
        exact_zero=(values == 0).sum(),
    )


def calculate():
    r, w, c = [read(k) for k in ["fits", "weights", "held"]]
    validate(r, w, c)
    f = frozen(w, c)
    q = r.set_index(KEY).sort_index()
    z = ratios({"refit": q, "frozen": f})
    ok = q.status.eq("ok")
    z.loc[~ok, :] = np.nan
    assert z.notna().all(axis=1).equals(ok)
    status = ok.groupby(level=GROUP).sum()
    species = z.groupby(level=GROUP).mean().loc[status == 3]
    counts = species.groupby(level="draw").size()
    joint = species.groupby(level="draw").mean().loc[counts == 7]
    assert -1 in joint.index
    both = joint.assign(task=BOTH).reset_index().set_index(GROUP)
    raw = pd.concat([species, both]).sort_index()
    rows = []
    for task, sub in raw.groupby(level="task"):
        d = sub.droplevel("task")
        for how in HOW + ["unit_minus_call"]:
            for met in METRICS:
                col = how + "_" + met
                x = d["refit_" + col]
                y = d["frozen_" + col]
                assert abs(x.loc[-1] - y.loc[-1]) < 1e-10
                for name, vector in [
                    ("refit", x),
                    ("frozen", y),
                    ("refit_minus_frozen", x - y),
                ]:
                    rows.append(
                        dict(
                            task=task,
                            weight=how,
                            metric=met,
                            method=name,
                            observed=vector.loc[-1],
                            **stats(vector.drop(-1)),
                        )
                    )
    summary = pd.DataFrame(rows)
    attempt = r[r.draw >= 0].copy()
    support = []
    for t, d in list(attempt.groupby("task")) + [(BOTH, attempt)]:
        valid = d.status.eq("ok")
        full = valid.groupby(d.draw).all()
        support.append(
            dict(
                task=t,
                attempts=len(d),
                valid=valid.sum(),
                failed=len(d) - valid.sum(),
                draws=len(full),
                supported=full.sum(),
                incomplete=(~full).sum(),
                reduced_test_folds=(d.test_folds < 4).sum(),
                missing_class=d.status.eq("missing_training_class").sum(),
                few_folds=d.status.eq("insufficient_inner_folds").sum(),
            )
        )
    # Unobserved score contributions are bounded by the range of the metric.
    bound = []
    for how in HOW:
        for metric, limit in zip(METRICS, [1.0, 2.0]):
            key = "refit_" + how + "_" + metric
            g = z[key].groupby(level="draw")
            h = g.sum()
            n = 21 - g.count()
            assert np.allclose(joint[key].values, (h[n == 0] / 21).values)
            b = pd.DataFrame(
                dict(
                    weight=how,
                    metric=metric,
                    missing=n,
                    observed_sum=h,
                    lower=(h - limit * n) / 21,
                    upper=(h + limit * n) / 21,
                )
            )
            bound.append(b.drop(index=-1).reset_index())
    envelopes = pd.concat(bound, ignore_index=True)
    agg = []
    for (h, m), sub in envelopes.groupby(["weight", "metric"]):
        d = summary[
            (summary.task != BOTH)
            & (summary.weight == h)
            & (summary.metric == m)
            & (summary.method == "refit")
        ]
        assert len(d) == 7
        agg.append(
            dict(
                weight=h,
                metric=m,
                observed=d.observed.mean(),
                supported_means=d["mean"].mean(),
                mcse_independent=np.sqrt(np.sum(d.mcse_mean**2)) / 7,
                mean_lower=sub.lower.mean(),
                mean_upper=sub.upper.mean(),
                cells_missing=sub.missing.sum(),
            )
        )
    # Hold the same complete joint draw set fixed throughout this influence check.
    sensitivity = []
    for omit in sorted(species.index.get_level_values("task").unique()):
        b = (
            species.drop(index=omit, level="task")
            .groupby(level="draw")
            .mean()
            .loc[joint.index]
        )
        for h in HOW:
            col = "refit_" + h + "_f1"
            sensitivity.append(
                dict(
                    omitted=omit,
                    weight=h,
                    observed=b.at[-1, col],
                    **stats(b.drop(index=-1)[col]),
                )
            )
    extras = raw.reset_index()
    assert len(joint) > 2
    plan = r[["task", "draw", "rep", "status", "test_folds", "choices"]].copy()
    decisions = []
    for row in plan[plan.status == "ok"].itertuples():
        for item in row.choices.split():
            fold, pair = item.split(":")
            a, b = pair.split(",")
            decisions.append(
                (
                    row.task,
                    row.draw,
                    row.rep,
                    int(fold),
                    a,
                    b,
                    a != b,
                    a.split("@")[0] != b.split("@")[0],
                )
            )
    de = pd.DataFrame(
        decisions,
        columns=KEY
        + ["fold", "file_choice", "strict_choice", "change", "model_change"],
    )
    tab = []
    for key, df in de.groupby(["task", de.draw.eq(-1)]):
        tab.append(
            dict(
                task=key[0],
                original=key[1],
                decisions=len(df),
                model_changes=df.model_change.sum(),
                threshold_or_model=df.change.sum(),
            )
        )
    assert de[de.draw == -1].model_change.sum() == 58
    return {
        "31_ranges.csv": summary,
        "31_support.csv": pd.DataFrame(support),
        "31_paired.csv.gz": extras,
        "31_envelopes.csv.gz": envelopes,
        "31_aggregate.csv": pd.DataFrame(agg),
        "31_omit_species.csv": pd.DataFrame(sensitivity),
        "31_choices.csv": pd.DataFrame(tab),
    }


def main(check):
    for name, frame in calculate().items():
        if not check:
            frame.to_csv(
                T / name,
                index=False,
                float_format="%.14g",
                compression={"method": "gzip", "mtime": 0}
                if name.endswith(".gz")
                else None,
            )
        pd.testing.assert_frame_equal(
            frame.reset_index(drop=True),
            pd.read_csv(T / name),
            rtol=1e-10,
            atol=1e-11,
            check_dtype=False,
        )
    print(
        "Verified conditional summaries, matched draws, leave-one-species comparisons and arithmetic envelopes."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    main(parser.parse_args().check)
