"""Matched contrasts on the same whole-animal draws, with no training in this step."""

import argparse

import numpy as np
import pandas as pd
from refit38 import METHODS, MODES, ROOT, TASKS, B, T, s

AGG = "Seven species"
OPT = "Optimized"
REF = "GroupKFold"
METRICS = ["unit_f1", "unit_brier", "call_f1", "call_brier"]
SEVEN = s.SPECIES


def read38(name):
    return pd.read_csv(T / f"38_{name}.csv.gz", float_precision="round_trip")


def frozen(w):
    """Compute archive-prediction scores on exactly the same counts."""
    d = pd.read_csv(
        ROOT / "partitions/tables/35_predictions.csv.gz", float_precision="round_trip"
    )
    rows = []
    for (task, rep, rule), v in d.groupby(["task", "rep", "rule"]):
        b = w[(w.task == task) & (w.rep == rep)].pivot(
            index="draw", columns="unit", values="multiplicity"
        )
        freq = b.to_numpy()
        unit = v.unit.to_numpy()
        n = np.bincount(unit)
        cm = np.bincount(4 * unit + 2 * v.label + v.hard, minlength=len(n) * 4).reshape(
            -1, 4
        )
        ll = np.bincount(unit, weights=2 * (v.label - v.prob) ** 2)
        pieces = []
        for wt in (freq / n, freq):
            tn, fp, fn, tp = (wt @ cm).T
            ok = (tn + fp > 0) & (fn + tp > 0)
            with np.errstate(invalid="ignore", divide="ignore"):
                f = tn / (2 * tn + fp + fn) + tp / (2 * tp + fp + fn)
            pieces.extend(
                [np.where(ok, f, np.nan), np.where(ok, (wt @ ll) / (wt @ n), np.nan)]
            )
        rows.extend((task, j, rep, rule, *a) for j, a in zip(b.index, zip(*pieces)))
    return pd.DataFrame(rows, columns=["task", "draw", "rep", "rule"] + METRICS)


def describe(x, tag=""):
    q = np.asarray(x)
    ok = len(q)
    vals = [np.mean(q), np.min(q), np.median(q), np.max(q)] if ok else [np.nan] * 4
    lim = np.quantile(q, [0.025, 0.975]) if ok >= 100 else [np.nan] * 2
    return {
        tag + k: v
        for k, v in zip(
            ["mean", "minimum", "median", "maximum", "lo", "hi"], [*vals, *lim]
        )
    }


def cases(f):
    """Ordinal differences are always optimized minus named comparator."""
    donor = (
        f[(f.task == s.UK) & (f.rule == OPT) & (f["mode"] == "rebuild")]
        .sort_values("draw")
        .has99030.to_numpy()
    )
    assert len(donor) == B
    ids = np.arange(B)
    yield AGG, SEVEN, ids
    for t in TASKS:
        yield t, [t], ids
    for tag, ix in [("UK present", 1), ("UK absent", 0)]:
        yield tag, [s.UK], ids[donor == ix]
    for r in range(3):
        yield f"Seven layout {r}", SEVEN, ids[ids % 3 == r]


def results():
    data = read38("fits")
    weights = read38("weights")
    ft = frozen(weights)
    obs = data.query("draw<0").set_index(["task", "rep", "rule", "mode"])
    fr0 = ft.query("draw<0").set_index(["task", "rep", "rule"])
    for mode in MODES:
        x = obs.xs(mode, level="mode")
        np.testing.assert_allclose(
            x.loc[fr0.index, METRICS], fr0[METRICS], rtol=0, atol=1e-12
        )
    f = data.query("draw>=0").copy()
    reasons = (
        f.groupby(["task", "mode", "rule", "status"])
        .size()
        .reset_index(name="attempts")
    )
    f0 = ft.query("draw>=0").copy()
    f0["mode"] = "frozen"
    allm = pd.concat([f, f0], ignore_index=True)
    allm = allm.set_index(["mode", "task", "draw", "rule"])[METRICS]
    cube = (
        allm.reindex(
            pd.MultiIndex.from_product([MODES + ["frozen"], TASKS, range(B), METHODS])
        )
        .to_numpy()
        .reshape(3, len(TASKS), B, len(METHODS), 4)
    )
    assert np.array_equal(
        np.isfinite(cube),
        np.broadcast_to(np.isfinite(cube[:, :, :, :, :1]), cube.shape),
    )
    before = obs.groupby(["task", "rule"])[METRICS].mean()
    assert np.allclose(cube[0, :, :, -1], cube[1, :, :, -1], equal_nan=True, atol=1e-13)
    outcomes = []
    summary = []
    complete = []
    modes = []
    pairs = []
    for scope, tasks, ids in cases(f):
        a = cube[:, [TASKS.index(t) for t in tasks]].mean(axis=1)[:, ids]
        # A failed component propagates through the task average.
        assert a.shape == (3, len(ids), len(METHODS), 4)
        observed = np.mean(
            [before.loc[t].loc[METHODS].to_numpy() for t in tasks], axis=0
        )
        best = METHODS.index(OPT)
        both_modes = np.isfinite(a[:2, :, :, 0]).all(axis=0)
        for k, rule in enumerate(METHODS):
            valid = both_modes[:, k]
            rb = np.isfinite(a[0, :, k, 0])
            pr = np.isfinite(a[1, :, k, 0])
            modes.append(
                dict(
                    task=scope,
                    rule=rule,
                    attempts=len(ids),
                    both=valid.sum(),
                    only_rebuild=(rb & ~pr).sum(),
                    only_preserve=(pr & ~rb).sum(),
                    neither=(~pr & ~rb).sum(),
                    **describe(a[0, valid, k, 0] - a[1, valid, k, 0]),
                )
            )
        for z, mode in enumerate(MODES):
            ok = np.isfinite(a[z, :, :, 0])
            shared = ok.all(axis=1)
            for k, rule in enumerate(METHODS):
                valid = ok[:, k]
                o = ok[:, best]
                match = valid & o
                info = dict(task=scope, mode=mode, rule=rule)
                outcomes.append(
                    dict(
                        **info,
                        attempts=len(ids),
                        successful=valid.sum(),
                        failed=(~valid).sum(),
                        rate=valid.mean(),
                        both=match.sum(),
                        only_optimized=(o & ~valid).sum(),
                        only_rule=(~o & valid).sum(),
                        neither=(~o & ~valid).sum(),
                        all_rules=shared.sum(),
                    )
                )
                if scope == AGG:
                    for j, i in enumerate(ids):
                        pairs.append(
                            dict(
                                **info,
                                draw=i,
                                rep=i % 3,
                                success=int(valid[j]),
                                paired=int(match[j]),
                                all_rules=int(shared[j]),
                                **{k0: v for k0, v in zip(METRICS, a[z, j, k])},
                                **{
                                    "frozen_" + k0: v
                                    for k0, v in zip(METRICS, a[-1, j, k])
                                },
                            )
                        )
                for m, metric in enumerate(METRICS):
                    ref = a[z, match, best, m] - a[z, match, k, m]
                    fr = a[-1, match, best, m] - a[-1, match, k, m]
                    assert np.isfinite(fr).all()
                    summary.append(
                        dict(
                            **info,
                            metric=metric,
                            matched=match.sum(),
                            original=observed[k, m],
                            observed_gap=observed[best, m] - observed[k, m],
                            positive=(ref > 1e-12).sum(),
                            negative=(ref < -1e-12).sum(),
                            tied=(np.abs(ref) <= 1e-12).sum(),
                            **describe(ref),
                            **describe(fr, "frozen_"),
                        )
                    )
                    complete.append(
                        dict(
                            **info,
                            metric=metric,
                            n=shared.sum(),
                            **describe(a[z, shared, k, m]),
                            **describe(
                                a[z, shared, best, m] - a[z, shared, k, m], "delta_"
                            ),
                        )
                    )
    original = {}
    for v in data.query("draw<0").itertuples():
        original[v.task, v.rep, v.mode, v.rule] = dict(
            w.split(":") for w in v.choices.split()
        )
    churn = []
    for v in f.query("status=='ok'").itertuples():
        choices = dict(w.split(":") for w in v.choices.split())
        early = original[v.task, v.rep, v.mode, v.rule]
        changed = sum(early[h] != w for h, w in choices.items())
        churn.append(
            [v.task, v.mode, v.rule, len(choices), changed, int(changed > 0), 1]
        )
    st = (
        pd.DataFrame(
            churn,
            columns=[
                "task",
                "mode",
                "rule",
                "decisions",
                "changed",
                "any_changed",
                "successful",
            ],
        )
        .groupby(["task", "mode", "rule"], as_index=False)
        .sum()
    )
    st["fraction_changed"] = st.changed / st.decisions
    return {
        "outcomes.csv": pd.DataFrame(outcomes),
        "reasons.csv": reasons,
        "paired.csv.gz": pd.DataFrame(pairs),
        "contrasts.csv": pd.DataFrame(summary),
        "common.csv": pd.DataFrame(complete),
        "modes.csv": pd.DataFrame(modes),
        "selection.csv": st,
        "frozen.csv.gz": ft,
    }


def main(check):
    out = results()
    for name, z in out.items():
        path = T / ("38_" + name)
        if not check:
            z.to_csv(
                path,
                index=False,
                float_format="%.15g",
                compression={"method": "gzip", "mtime": 0}
                if name.endswith(".gz")
                else None,
            )
        pd.testing.assert_frame_equal(
            pd.read_csv(path), z, check_dtype=False, rtol=1e-12, atol=1e-13
        )
    print(out["outcomes.csv"].query("task==@AGG").to_string(index=False))
    print(
        out["contrasts.csv"]
        .query("task==@AGG and metric=='unit_f1'")[
            [
                "mode",
                "rule",
                "matched",
                "mean",
                "median",
                "lo",
                "hi",
                "frozen_lo",
                "frozen_hi",
            ]
        ]
        .to_string(index=False)
    )
    print(
        "Reconstructed all fixed-prediction reweightings, paired comparisons and failure denominators."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    main(parser.parse_args().check)
