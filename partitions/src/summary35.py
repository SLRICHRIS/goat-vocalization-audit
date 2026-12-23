"""Pair the seven species without treating folds as independent. No new calls."""

import argparse

import numpy as np
import pandas as pd
from phase35 import FIXED, RULES, TASKS, T, s

AGG = "Seven species"
B = 2048
KEY = ["task", "rep", "outer"]


def read(name):
    return pd.read_csv(T / ("35_" + name), float_precision="round_trip")


def structure():
    p = read("panels.csv")
    n = read("nested.csv")
    assert p.supported.all() and len(p) == 9 * 12 * 8
    keys = [
        "probability",
        "per_partition",
        "worst_absent",
        "minimum_carriers",
        "critical_ids",
        "imbalance",
        "required_fits",
        "mixed_validation",
    ]
    groups = (
        p.groupby(["task", "rule"])[keys]
        .mean()
        .join(n.groupby(["task", "rule"]).probability.mean().rename("nested"))
    )
    total = (
        groups.reset_index()
        .query("task in @s.SPECIES")
        .drop(columns="task")
        .groupby("rule")
        .mean()
        .assign(task=AGG)
    )
    full = pd.concat([groups.reset_index(), total.reset_index()], ignore_index=True)
    z = []
    for metric in ["probability", "worst_absent", "imbalance", "minimum_carriers"]:
        d = p.pivot(index=KEY, columns="rule", values=metric)
        for taskset, scope in [
            (s.SPECIES, AGG),
            ([s.UK], s.UK),
            ([TASKS[-1]], TASKS[-1]),
        ]:
            u = d.loc[d.index.get_level_values(0).isin(taskset)]
            for rule in RULES[:-1]:
                gap = (u.Optimized - u[rule]) * (-1 if metric == "imbalance" else 1)
                z.append(
                    dict(
                        task=scope,
                        metric=metric,
                        comparator=rule,
                        n=len(gap),
                        better=(gap > 1e-13).sum(),
                        worse=(gap < -1e-13).sum(),
                        tied=(gap.abs() <= 1e-13).sum(),
                        mean_advantage=gap.mean(),
                        min_advantage=gap.min(),
                        max_advantage=gap.max(),
                    )
                )
    return full, pd.DataFrame(z)


def reweight():
    p = read("predictions.csv.gz")
    df = read("scores.csv")
    assert not p.duplicated(["task", "rep", "rule", "row"]).any()
    assert (
        p.groupby(["task", "rep", "row"])[["unit", "label", "outer"]]
        .nunique()
        .eq(1)
        .all()
        .all()
    )
    assert (
        np.array_equal(p.hard, (p.prob > p.cutoff).astype(int))
        or (
            np.abs(
                p.prob[p.hard != (p.prob > p.cutoff).astype(int)]
                - p.cutoff[p.hard != (p.prob > p.cutoff).astype(int)]
            )
            < 1e-14
        ).all()
    )
    name = RULES + [FIXED]
    scores = {}
    for i, t in enumerate(TASKS):
        a = p[p.task == t]
        units = a.unit.max() + 1
        d = np.random.default_rng([350811, i]).integers(units, size=(B, units))
        freq = np.zeros((B + 1, units), int)
        freq[0] = 1
        np.add.at(freq, (np.arange(1, B + 1)[:, None], d), 1)
        payload = {}
        for (rule, rep), v in a.groupby(["rule", "rep"]):
            g = v.unit.to_numpy()
            c = np.bincount(g, minlength=units)
            assert np.min(c) > 0
            cm = np.bincount(4 * g + 2 * v.label + v.hard, minlength=4 * units).reshape(
                units, 4
            )
            loss = np.bincount(g, weights=2 * (v.label - v.prob) ** 2, minlength=units)
            for tag, w in [("unit", freq / c), ("call", freq)]:
                tn, fp, fn, tp = (w @ cm).T
                ok = (tn + fp > 0) & (fn + tp > 0)
                with np.errstate(invalid="ignore", divide="ignore"):
                    f1 = tn / (2 * tn + fp + fn) + tp / (2 * tp + fp + fn)
                bl = (w @ loss) / (w @ c)
                rec = np.column_stack([f1, bl])
                rec[~ok] = np.nan
                old = df.query(
                    "task==@t and rule==@rule and rep==@rep and weight==@tag"
                )
                np.testing.assert_allclose(
                    rec[0], old[["f1", "brier"]].to_numpy()[0], atol=1e-12, rtol=0
                )
                payload.setdefault((tag, rule), []).append(rec)
        assert all(len(x) == 3 for x in payload.values()) and len(payload) == 18
        for key, v in payload.items():
            scores[t, *key] = np.mean(v, axis=0)
    for tag in ["unit", "call"]:
        for rule in name:
            scores[AGG, tag, rule] = np.mean(
                [scores[t, tag, rule] for t in s.SPECIES], axis=0
            )
    z = []
    paired = []
    for (task, weight, rule), value in scores.items():
        change = scores[task, weight, "Optimized"] - value
        for k, metric in enumerate(["f1", "brier"]):
            delta = change[:, k]
            keep = delta[1:][np.isfinite(delta[1:])]
            lo, med, hi = np.quantile(keep, [0.025, 0.5, 0.975])
            z.append(
                dict(
                    task=task,
                    weight=weight,
                    rule=rule,
                    metric=metric,
                    observed=value[0, k],
                    optimized_minus_rule=delta[0],
                    n=len(keep),
                    failed=B - len(keep),
                    lo=lo,
                    median=med,
                    hi=hi,
                )
            )
        if task == AGG and weight == "unit":
            paired.append(
                pd.DataFrame(
                    dict(
                        rule=rule,
                        draw=np.arange(-1, B),
                        f1=value[:, 0],
                        brier=value[:, 1],
                        delta_f1=change[:, 0],
                        delta_brier=change[:, 1],
                    )
                )
            )
    return pd.DataFrame(z), pd.concat(paired, ignore_index=True)


def main(check):
    st, gap = structure()
    sc, seq = reweight()
    for d, n in zip(
        [st, gap, sc, seq],
        ["benchmark.csv", "advantages.csv", "performance.csv", "paired.csv.gz"],
    ):
        if not check:
            d.to_csv(
                T / ("35_" + n),
                index=False,
                float_format="%.15g",
                compression={"method": "gzip", "mtime": 0}
                if n.endswith("gz")
                else None,
            )
        pd.testing.assert_frame_equal(
            read(n), d, atol=1e-12, rtol=1e-10, check_dtype=False
        )
    print(st[st.task == AGG].round(6).to_string(index=False))
    print(
        sc[(sc.task == AGG) & (sc.weight == "unit") & (sc.metric == "f1")]
        .round(6)
        .to_string(index=False)
    )
    print(
        "Reproduced held-out scores, support comparisons and paired animal reweighting."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    main(parser.parse_args().check)
