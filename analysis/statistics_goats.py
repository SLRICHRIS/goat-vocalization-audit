"""Exploratory goat-level analyses. All permutations reassign recorded references only."""

from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom, binomtest, f

out = Path("results")
I, F, A = "ShortIsolation", "FoodFrustration", "FoodAnticipation"
D = pd.read_csv(out / "UK_calls.csv")
G = D.groupby(["animal_id", "context"])
counts = G.size().unstack(fill_value=0)[[I, F, A]]
counts.to_csv(out / "UK_counts.csv")
full = counts[(counts > 0).all(axis=1)].index
xs = [
    "f0_hz",
    "f0_iqr_hz",
    "active_s",
    "amp_iqr_db",
    "centroid_hz",
    "entropy",
    "rolloff85_hz",
    "praat_hnr_db",
]
extra = [
    "praat_hz",
    "praat_iqr_hz",
    "rms_dbfs",
    "active_dbfs",
    "f0_change_st",
    "f0_span_st",
    "amp_change_db",
    "flatness",
    "mfcc01",
    "mfcc02",
    "mfcc03",
    "mfcc04",
    "mfcc05",
    "mfcc06",
] + ["burg_f%d_hz" % j for j in range(1, 5)]
G[xs + extra].agg(["median", "count"]).rename(columns=lambda x: x).pipe(
    lambda x: x.set_axis(["_".join(c) for c in x.columns], axis=1)
).to_csv(out / "UK_goat_context.csv")
D.groupby("context")[xs + extra].agg(
    ["count", "median", lambda x: x.quantile(0.25), lambda x: x.quantile(0.75)]
).rename(columns={"<lambda_0>": "q25", "<lambda_1>": "q75"}).pipe(
    lambda x: x.set_axis(["_".join(c) for c in x.columns], axis=1)
).to_csv(out / "UK_pooled.csv")


def holm(ps):
    ps = np.asarray(ps)
    n = len(ps)
    o = ps.argsort()
    adj = np.zeros(n)
    adj[o] = np.minimum(1, np.maximum.accumulate(ps[o] * np.arange(n, 0, -1)))
    return adj


def interval(x):
    # distribution-free two-sided interval for a continuous population median
    n = len(x)
    x = np.sort(x)
    q = [j for j in range(n // 2) if 2 * binom.cdf(j, n, 0.5) <= 0.05]
    if not q:
        return np.nan, np.nan, 1.0
    j = max(q)
    return x[j], x[-j - 1], 1 - 2 * binom.cdf(j, n, 0.5)


overlap = pd.read_csv(out / "UK_near_duplicates.csv").query("contained_flag==1")
ambiguous = set(overlap.file_a) | set(overlap.file_b)
clean = D[~D.file.isin(ambiguous)]
rows = []
individual = []
for setname, ds in [
    ("all_paired", D),
    ("three_contexts", D[D.animal_id.isin(full)]),
    ("without_99030", D[D.animal_id != 99030]),
    ("pitch_strict", D[D.pitch_agree_qc == 1]),
    ("omit_overlaps", clean),
]:
    for L, R in [(I, F), (I, A), (F, A)]:
        for v in xs + ["praat_hz"]:
            m = ds.groupby(["animal_id", "context"])[v].median().unstack()[[L, R]].dropna()
            d = (m[L] - m[R]).to_numpy()
            n = len(d)
            nhi = (d > 0).sum()
            nlo = (d < 0).sum()
            lo, hi, cover = interval(d)
            p = binomtest(int(nhi), n=int(nhi + nlo)).pvalue if nhi + nlo else 1
            rows.append(
                dict(
                    sample=setname,
                    contrast=L + "-" + R,
                    feature=v,
                    n=n,
                    negative=nlo,
                    positive=nhi,
                    tied=n - nhi - nlo,
                    median_diff=np.median(d),
                    low=lo,
                    high=hi,
                    coverage=cover,
                    sign_p=p,
                    mean_diff=np.mean(d),
                )
            )
            for g, left, right in m.itertuples():
                individual.append((setname, L, R, v, g, left, right, left - right))
T = pd.DataFrame(rows)
for (s, contrast), dat in T[T.feature.isin(xs)].groupby(["sample", "contrast"]):
    T.loc[dat.index, "holm8"] = holm(dat.sign_p)
for s, dat in T[T.feature.isin(xs)].groupby("sample"):
    T.loc[dat.index, "holm24"] = holm(dat.sign_p)
T.to_csv(out / "UK_paired_tests.csv", index=False)
pd.DataFrame(
    individual,
    columns=[
        "sample",
        "left",
        "right",
        "feature",
        "goat",
        "median_left",
        "median_right",
        "difference",
    ],
).to_csv(out / "UK_differences.csv", index=False)
print(
    T[(T["sample"] == "all_paired") & (T.contrast == I + "-" + F)].round(5).to_string(index=False)
)
print(
    T[(T["sample"] == "all_paired") & (T.feature.isin(xs))]
    .nsmallest(3, "sign_p")
    .round(4)
    .to_string(index=False)
)
# Balanced two-way additive random-intercept analysis on goat-by-context medians.
# Estimates target a single context median, not one call. Consistency ICC, unclamped.
iccs = []
for name, data in [
    ("all", D[D.animal_id.isin(full)]),
    ("without_99030", D[D.animal_id.isin(full) & (D.animal_id != 99030)]),
]:
    for v in xs + extra:
        m = data.groupby(["animal_id", "context"])[v].median().unstack()[[I, F, A]].dropna()
        x = m.to_numpy()
        n, k = x.shape
        r = x.mean(axis=1, keepdims=True)
        c = x.mean(axis=0)
        mu = x.mean()
        df1 = n - 1
        df2 = (n - 1) * (k - 1)
        ssb = k * np.sum((r - mu) ** 2)
        ssc = n * np.sum((c - mu) ** 2)
        sse = np.sum((x - r - c + mu) ** 2)
        msr = ssb / df1
        mse = sse / df2
        ratio = msr / mse

        def icc(a):
            return (a - 1) / (a + k - 1)

        iccs.append(
            dict(
                feature=v,
                sample=name,
                n=n,
                caller_pct=100 * ssb / (ssb + ssc + sse),
                context_pct=100 * ssc / (ssb + ssc + sse),
                resid_pct=100 * sse / (ssb + ssc + sse),
                icc_c1=icc(ratio),
                icc_l95=icc(ratio / f.ppf(0.975, df1, df2)),
                icc_u95=icc(ratio / f.ppf(0.025, df1, df2)),
                between_var_unclamped=(msr - mse) / k,
                residual_var=mse,
            )
        )
iccs = pd.DataFrame(iccs)
iccs.to_csv(out / "UK_consistency.csv", index=False)
print(iccs.iloc[:10, :9].round(3).to_string(index=False))


def wprob(d, t):
    return 1 - (np.searchsorted(d, t, side="left") + np.searchsorted(d, t, side="right")) / (
        2 * len(d)
    )


def ranking(data, v, tag, skip=None, save=False):
    # Score: lower pitch points toward isolation. Compare across distinct callers only.
    z = data[["animal_id", "context", v]].dropna().copy()
    z["score"] = -12 * np.log2(z[v])
    eligible = z.groupby(["animal_id", "context"]).size().unstack().dropna().index
    ids = [i for i in eligible if i != skip]
    n = len(ids)
    groups = {(i, c): q.score.to_numpy() for (i, c), q in z.groupby(["animal_id", "context"])}
    iso = [groups[i, I] for i in ids]
    fru = [groups[i, F] for i in ids]
    ant = [groups[i, A] for i in ids]
    refs = np.array([np.median(a) for a in ant])
    thresholds = refs[:, None] - refs
    P = np.array(list(permutations(range(n))), int)
    swapped = (P != np.arange(n)).all(1)
    scores = np.zeros(len(P))
    raw = []
    within = []
    paired = []
    singleref = []
    for i, a in enumerate(iso):
        for j, b in enumerate(fru):
            d = np.sort((a[:, None] - b).ravel())
            base = wprob(d, 0)
            if i == j:
                within.append(base)
                continue
            look = wprob(d, thresholds)
            scores += look[P[:, i], P[:, j]] / (n * (n - 1))
            raw.append(base)
            s = wprob(d, (ant[i][:, None] - ant[j])).mean()
            singleref.append(s)
            paired.append((ids[i], ids[j], len(a), len(b), base, look[i, j], s))
    obs = scores[0]
    no = np.mean(raw)
    if save:
        pd.DataFrame(
            paired,
            columns=[
                "isolation_goat",
                "frustration_goat",
                "n_iso",
                "n_frust",
                "raw",
                "own",
                "own_one_reference_expected",
            ],
        ).to_csv(
            out / ("UK_ranking_pairs" + ("_praat" if v == "praat_hz" else "") + ".csv"), index=False
        )
        pd.DataFrame(
            dict(
                donors=[" ".join(str(ids[j]) for j in row) for row in P],
                fully_swapped=swapped.astype(int),
                ranking=scores,
            )
        ).to_csv(
            out / ("UK_reference_permutations" + ("_praat" if v == "praat_hz" else "") + ".csv"),
            index=False,
        )
    return dict(
        sample=tag,
        feature=v,
        excluded=skip or 0,
        goats=" ".join(map(str, ids)),
        n=n,
        isolation_calls=sum(map(len, iso)),
        frustration_calls=sum(map(len, fru)),
        reference_calls=sum(map(len, ant)),
        pairs=n * (n - 1),
        raw=no,
        population=no,
        own=obs,
        gain=obs - no,
        own_one_ref_expected=np.mean(singleref),
        same_animal_raw_and_own=np.mean(within),
        mismatch_median=np.median(scores[swapped]),
        mismatch_q025=np.quantile(scores[swapped], 0.025),
        mismatch_q975=np.quantile(scores[swapped], 0.975),
        all_assignments=len(P),
        all_wrong=swapped.sum(),
        as_good=(scores >= obs - 1e-12).sum(),
        p_upper=(scores >= obs - 1e-12).mean(),
    )


ranks = []
for tag, ds, v in [
    ("main", D, "f0_hz"),
    ("praat", D, "praat_hz"),
    ("strict", D[D.pitch_agree_qc == 1], "f0_hz"),
]:
    first = ranking(ds, v, tag, save=tag in ("main", "praat"))
    ranks.append(first)
    for i in first["goats"].split():
        ranks.append(ranking(ds, v, tag, int(i)))
s = pd.DataFrame(ranks)
s.to_csv(out / "UK_reference_tests.csv", index=False)
print(s.loc[(s.excluded == 0) | (s.excluded == 99030)].round(5).to_string(index=False))
print(s.iloc[:9][["excluded", "raw", "own", "gain", "p_upper"]].round(5))

# Is tracker disagreement due to missing calls? Compare the same calls, plus a
# hybrid replacing reference measurements alone. Hybrids diagnose sensitivity.
more = []
joint = D.dropna(subset=["praat_hz", "f0_hz"]).copy()
for tag, data in [
    ("both_report", joint),
    ("exclude_overlaps", clean),
    ("within_one_semitone", joint[joint.pitch_gap_st <= 1]),
    ("exclude_large_gaps", joint[joint.pitch_gap_st < 10]),
    ("strict_agreement", joint[joint.pitch_agree_qc == 1]),
]:
    for v in ("f0_hz", "praat_hz"):
        more.append(ranking(data, v, tag))
for h, tgt, ref in [
    ("ac_targets_praat_refs", "f0_hz", "praat_hz"),
    ("praat_targets_ac_refs", "praat_hz", "f0_hz"),
]:
    joint["hybrid"] = np.where(joint.context == A, joint[ref], joint[tgt])
    more.append(ranking(joint, "hybrid", h))
m = pd.DataFrame(more)
m.to_csv(out / "UK_tracker_checks.csv", index=False)
print(
    m[["sample", "feature", "n", "raw", "own", "gain", "p_upper"]].round(5).to_string(index=False)
)
