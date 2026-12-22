"""Cross-study descriptions, always maintaining the original context names."""

from pathlib import Path

import numpy as np
import pandas as pd

out = Path("results")
cols = [
    "f0_hz",
    "praat_hz",
    "f0_iqr_hz",
    "praat_iqr_hz",
    "f0_span_st",
    "f0_change_st",
    "active_s",
    "centroid_hz",
    "entropy",
    "rolloff85_hz",
    "amp_iqr_db",
    "amp_change_db",
    "rms_dbfs",
    "praat_hnr_db",
    "voiced_frac",
    "clip_s",
    "mfcc01",
    "mfcc02",
    "mfcc03",
    "burg_f1_hz",
    "burg_f2_hz",
    "burg_f3_hz",
    "burg_f4_hz",
    "flatness",
]
I = "Social isolation"
U = "ShortIsolation"


def stem(d):
    d = d.copy()
    d["stem"] = d.file.str.split("/").str[-1].str.replace(r"\.s[0-9]+\.wav$", "", regex=True)
    return d


def delta(x, y):
    a = x.dropna().to_numpy()
    b = np.sort(y.dropna().to_numpy())
    if len(a) * len(b) == 0:
        return np.nan
    return ((np.searchsorted(b, a, "left") + np.searchsorted(b, a, "right")) / len(b)).mean() - 1


def stats(x, y):
    return dict(
        n_a=x.count(),
        n_b=y.count(),
        median_a=x.median(),
        median_b=y.median(),
        q1_a=x.quantile(0.25),
        q3_a=x.quantile(0.75),
        q1_b=y.quantile(0.25),
        q3_b=y.quantile(0.75),
        diff=x.median() - y.median(),
        cliffs_delta=delta(x, y),
    )


def summarize(d, db, window):
    for c, q in d.groupby("context"):
        for v in cols:
            x = q[v]
            sums.append(
                dict(
                    study=db,
                    window=window,
                    context=c,
                    feature=v,
                    files=len(q),
                    groups=q.stem.nunique() if db == "IT" else q.animal_id.nunique(),
                    n=x.count(),
                    Q1=x.quantile(0.25),
                    median=x.median(),
                    Q3=x.quantile(0.75),
                )
            )
    for c, q in [("ALL", d), *list(d.groupby("context"))]:
        qc.append(
            dict(
                study=db,
                window=window,
                context=c,
                files=len(q),
                unique=q.sha256.nunique(),
                valid_ac=q.f0_hz.count(),
                valid_praat=q.praat_hz.count(),
                valid_both=q.pitch_gap_st.count(),
                agree=(q.pitch_gap_st <= 1).sum(),
                gap_ge10=(q.pitch_gap_st >= 10).sum(),
                clean=q.pitch_qc_pass.sum(),
                strict=q.pitch_agree_qc.sum(),
                edge_zeros_gt1pct=(q.edge_zero_frac > 0.01).sum(),
                **q.filter(like="flag_").sum().to_dict(),
            )
        )


sums = []
qc = []
cross = []
comparisons = []
within = []
for window in ["calls", "peak350"]:
    t = stem(pd.read_csv(out / f"IT_{window}.csv"))
    u = pd.read_csv(out / f"UK_{window}.csv")
    assert t.stem.nunique() == 850 and (t.groupby("stem").context.nunique() == 1).all()
    summarize(t, "IT", window)
    summarize(u, "UK", window)
    t1 = t.drop_duplicates("sha256")

    def stems(d):
        return d.groupby(["context", "stem"])[cols].median().reset_index()

    def goats(d):
        return d.groupby(["context", "animal_id"])[cols].median().reset_index()

    if window == "calls":
        stems(t1).to_csv(out / "IT_stem_medians.csv", index=False)
    for method, dt, du in [
        ("all_files", t, u),
        ("stem_vs_goat", stems(t1), goats(u)),
        ("high_quality_files", t[t.pitch_agree_qc == 1], u[u.pitch_agree_qc == 1]),
        (
            "high_quality_grouped",
            stems(t1[t1.pitch_agree_qc == 1]),
            goats(u[u.pitch_agree_qc == 1]),
        ),
    ]:
        for v in cols:
            x = dt.loc[dt.context == I, v]
            y = du.loc[du.context == U, v]
            cross.append(dict(window=window, unit=method, feature=v, **stats(x, y)))
    for method, dt in [
        ("all_files", t),
        ("unique", t1),
        ("per_stem", stems(t1)),
        ("train_stem", stems(t[t.split == "training"].drop_duplicates("sha256"))),
        ("test_stem", stems(t[t.split == "testing"].drop_duplicates("sha256"))),
        ("strict_stem", stems(t1[t1.pitch_agree_qc == 1])),
    ]:
        for v in cols:
            x = dt.loc[dt.context == I, v]
            averages = []
            for c, g in dt[dt.context != I].groupby("context"):
                z = stats(x, g[v])
                averages.append(z["cliffs_delta"])
                comparisons.append(dict(window=window, unit=method, feature=v, contrast_b=c, **z))
            comparisons.append(
                dict(
                    window=window,
                    unit=method,
                    feature=v,
                    contrast_b="MACRO_7",
                    n_a=x.count(),
                    median_a=x.median(),
                    cliffs_delta=np.mean(averages),
                )
            )
    for other in ["FoodFrustration", "FoodAnticipation"]:
        for v in cols:
            sub = []
            for animal, group in u.groupby("animal_id"):
                x = group.loc[group.context == U, v].dropna()
                y = group.loc[group.context == other, v].dropna()
                if len(x) and len(y):
                    sub.append(delta(x, y))
                    within.append(
                        dict(
                            window=window,
                            feature=v,
                            contrast_b=other,
                            animal_id=animal,
                            **stats(x, y),
                        )
                    )
            within.append(
                dict(
                    window=window,
                    feature=v,
                    contrast_b=other,
                    animal_id="MEAN",
                    cliffs_delta=np.mean(sub),
                )
            )
for name, rows in [
    ("context_summary", sums),
    ("quality_audit", qc),
    ("isolation_between_studies", cross),
    ("IT_isolation_contrasts", comparisons),
    ("UK_within_goat_ranks", within),
]:
    df = pd.DataFrame(rows)
    df.to_csv(out / (name + ".csv"), index=False)
print(
    pd.DataFrame(cross)
    .query(
        "unit in ['all_files','stem_vs_goat','high_quality_grouped'] and feature in ['f0_hz','praat_hz','centroid_hz','entropy','clip_s']"
    )
    .loc[:, ["window", "unit", "feature", "n_a", "n_b", "median_a", "median_b", "cliffs_delta"]]
    .round(3)
    .to_string(index=False)
)
print(
    pd.DataFrame(comparisons)
    .query(
        "contrast_b=='MACRO_7' and feature in ['f0_hz','praat_hz','centroid_hz','entropy','active_s','praat_hnr_db','rolloff85_hz']"
    )
    .pivot(index=["window", "unit"], columns="feature", values="cliffs_delta")
    .round(3)
)
