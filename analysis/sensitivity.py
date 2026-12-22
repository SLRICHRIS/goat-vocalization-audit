"""Supplemental analyses of grouping and caller effects, using measured calls only."""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from patterns import PANEL
from scipy.spatial.distance import cdist
from statsmodels.regression.mixed_linear_model import MixedLM

out = Path("results")
I, F, A = "ShortIsolation", "FoodFrustration", "FoodAnticipation"


def fit(ds, kind):
    # REML random caller intercept, fixed effects for each of the three contexts.
    # Coefficients in the original feature units. Model-based CIs unreliable
    # here, leave inference to the paired animal analyses.
    results = []
    for feature in [
        "active_s",
        "f0_hz",
        "praat_hz",
        "amp_iqr_db",
        "centroid_hz",
        "entropy",
        "rolloff85_hz",
        "praat_hnr_db",
        "f0_iqr_hz",
    ]:
        data = ds[["animal_id", "context", feature]].dropna()
        X = np.c_[np.ones(len(data)), data.context == I, data.context == A]
        y = data[feature].to_numpy()
        scale = y.std()
        with warnings.catch_warnings(record=True) as w:
            model = MixedLM((y - y.mean()) / scale, X, groups=data.animal_id.to_numpy()).fit(
                reml=True, method="powell", disp=False
            )
        between = model.cov_re[0, 0] * scale**2
        within = model.scale * scale**2
        results.append(
            dict(
                feature=feature,
                sample=kind,
                goats=data.animal_id.nunique(),
                rows=len(data),
                isolation_minus_frustration=model.fe_params[1] * scale,
                anticipation_minus_frustration=model.fe_params[2] * scale,
                caller_variance=between,
                residual_variance=within,
                icc=between / (between + within),
                converged=model.converged,
                warnings=" | ".join(str(a.message) for a in w),
            )
        )
    return results


uk = pd.read_csv(out / "UK_calls.csv")
m = []
for sample, data in [
    ("all", uk),
    ("drop99030", uk[uk.animal_id != 99030]),
    ("cell_medians", uk.groupby(["animal_id", "context"]).median(numeric_only=True).reset_index()),
]:
    m.extend(fit(data, sample))
m = pd.DataFrame(m)
m.to_csv(out / "UK_mixed.csv", index=False)
print(m.pivot(index="feature", columns="sample", values="icc").round(3))
assert m.converged.all()
# File-stem audit. Compare test to train *within the same labeled context*.
# Exclude exact test copies. References standardized with train data only.
all_rows = []
for window in ["calls", "peak350"]:
    it = pd.read_csv(out / f"IT_{window}.csv")
    it["stem"] = it.file.str.split("/").str[-1].str.replace(r"\.s[0-9]+\.wav$", "", regex=True)
    train = it[it.split == "training"].copy()
    test = it[(it.split == "testing") & (~it.sha256.isin(train.sha256))].copy()
    assert len(test) == 822
    assert train[PANEL].notna().all().all() and test[PANEL].notna().all().all()
    for name, panel in [("nonpitch14", PANEL), ("mfcc6", PANEL[-6:])]:
        mu = train[panel].mean()
        sd = train[panel].std(ddof=0)
        for label, tt in test.groupby("context"):
            tr = train[train.context == label]
            x = (tr[panel] - mu) / sd
            y = (tt[panel] - mu) / sd
            d = cdist(y, x)
            for i, row in enumerate(tt.itertuples()):
                same = tr.stem.to_numpy() == row.stem
                if not same.any():
                    continue
                near = d[i] == d[i].min()
                unrelated = np.sort(d[i, ~same])
                related = d[i, same]
                prob = (
                    1
                    - (
                        (
                            np.searchsorted(unrelated, related, "left")
                            + np.searchsorted(unrelated, related, "right")
                        )
                        / (2 * len(unrelated))
                    ).mean()
                )
                all_rows.append(
                    dict(
                        window=window,
                        panel=name,
                        file=row.file,
                        stem=row.stem,
                        context=label,
                        train_siblings=same.sum(),
                        train_context=len(tr),
                        nearest_same=same[near].mean(),
                        baseline=same.mean(),
                        p_sibling_closer=prob,
                    )
                )
t = pd.DataFrame(all_rows)
t.to_csv(out / "IT_filename_similarity.csv", index=False)
summ = []
for (window, panel), s in t.groupby(["window", "panel"]):
    for context, sub in [("ALL", s), *s.groupby("context")]:
        g = sub.groupby("stem")[["nearest_same", "baseline", "p_sibling_closer"]].mean()
        summ.append(
            dict(
                window=window,
                panel=panel,
                context=context,
                files=len(sub),
                stems=len(g),
                hits=sub.nearest_same.sum(),
                expected=sub.baseline.sum(),
                file_rate=sub.nearest_same.mean(),
                random_rate=sub.baseline.mean(),
                stem_rate=g.nearest_same.mean(),
                stem_random=g.baseline.mean(),
                stem_prob_closer=g.p_sibling_closer.mean(),
            )
        )
h = pd.DataFrame(summ)
h.to_csv(out / "IT_similarity_summary.csv", index=False)
print(h[h.context.isin(["ALL", "Social isolation"])].round(4).to_string(index=False))
