"""Conditional label matching among observed median feature vectors.

Exact null distribution. Each row has one fixed nearest candidate. Let c_j count
rows choosing column j. The number of compatible k-subsets of those hits is the
k-th coefficient r_k of product_j (1+c_j x). Each such subset can be completed
in (n-k)! ways. Thus r_k (n-k)! counts permutations weighted by binom(hits,k).
Triangular inversion gives the exact histogram of hits. Convolve independent
context histograms. All arithmetic for assignment counts uses integers.
"""

import itertools
import math
from pathlib import Path

import numpy as np
import pandas as pd
from patterns import PANEL
from scipy.spatial.distance import cdist

out = Path("results")


def exact(idx):
    n = len(idx)
    c = np.bincount(idx, minlength=n)
    r = [1]
    for a in c:
        r = [x + int(a) * y for x, y in zip(r + [0], [0] + r)]
    freq = [0] * (n + 1)
    for k in reversed(range(n + 1)):
        freq[k] = r[k] * math.factorial(n - k) - sum(
            math.comb(j, k) * freq[j] for j in range(k + 1, n + 1)
        )
    assert (
        min(freq) >= 0
        and sum(freq) == math.factorial(n)
        and sum(j * v for j, v in enumerate(freq)) == math.factorial(n)
    )
    if n <= 8:
        tally = [0] * (n + 1)
        for p in itertools.permutations(range(n)):
            tally[sum(a == b for a, b in zip(p, idx))] += 1
        assert tally == freq
    return freq


def test(x, y, sd, study, window, context):
    keep = x.index.intersection(y.index).sort_values()
    x = x.loc[keep]
    y = y.loc[keep]
    assert len(x) >= 2 and np.isfinite(x).all().all() and np.isfinite(y).all().all()
    dist = cdist(y / sd, x / sd)
    assert ((dist == dist.min(axis=1, keepdims=True)).sum(axis=1) == 1).all()
    idx = np.argmin(dist, axis=1)
    for j, i in enumerate(idx):
        preds.append(
            dict(
                study=study,
                window=window,
                context=context,
                query=keep[j],
                nearest=keep[i],
                nearest_distance=dist[j, i],
                correct_distance=dist[j, j],
                true_rank=1 + (dist[j] < dist[j, j]).sum(),
                candidates=len(x),
            )
        )
    return len(x), int((idx == np.arange(len(x))).sum()), exact(idx)


def save(study, window, label, n, hits, hist, expected):
    p = sum(hist[hits:]) / sum(hist)
    res.append(
        dict(
            study=study,
            window=window,
            context=label,
            n=n,
            hits=hits,
            rate=hits / n,
            expected=expected,
            expected_rate=expected / n,
            tail_probability=p,
        )
    )
    for k, c in enumerate(hist):
        if c:
            histograms.append(
                dict(
                    study=study,
                    window=window,
                    context=label,
                    hits=k,
                    permutations=str(c),
                    probability=c / sum(hist),
                )
            )


res = []
histograms = []
preds = []
pairs = pd.read_csv(out / "IT_integrity_pairs.csv")
ex = pairs[(pairs.identical_run_s >= 0.25) | (pairs.abs_whole_corr >= 0.95)]
both = ex[ex.cross_split == 1]
affected = {x for x in set(both.file_a) | set(both.file_b) if x.startswith("testing/")}
conflict = ex[ex.same_context == 0]


def stem(x):
    return x.split("/")[-1].rsplit(".s", 1)[0]


amb = {stem(x) for x in set(conflict.file_a) | set(conflict.file_b)}
assert len(affected) == 158 and len(amb) == 2
for win in ["calls", "peak350"]:
    it = pd.read_csv(out / f"IT_{win}.csv")
    it["stem"] = it.file.map(stem)
    it = it[~it.file.isin(affected) & ~it.stem.isin(amb)]
    sd = it[it.split == "training"][PANEL].std(ddof=0)
    joint = [1]
    total_n = total_hits = e = 0
    for ctx, subset in it.groupby("context"):
        tr = subset[subset.split == "training"].groupby("stem")[PANEL].median()
        te = subset[subset.split == "testing"].groupby("stem")[PANEL].median()
        n, hits, hist = test(tr, te, sd, "IT", win, ctx)
        save("IT", win, ctx, n, hits, hist, 1)
        total_n += n
        total_hits += hits
        e += 1
        joint = np.convolve(np.asarray(joint, object), np.asarray(hist, object)).tolist()
    save("IT", win, "ALL", total_n, total_hits, joint, e)
    # Use only the 8 goats represented across all three conditions.
    uk = pd.read_csv(out / f"UK_{win}.csv")
    overlaps = pd.read_csv(out / "UK_near_duplicates.csv").query("contained_flag==1")
    uk = uk[~uk.file.isin(set(overlaps.file_a) | set(overlaps.file_b))]
    counts = uk.groupby("animal_id").context.nunique()
    uk = uk[uk.animal_id.isin(counts[counts == 3].index)]
    a = uk[uk.context == "FoodAnticipation"]
    for label in ["ShortIsolation", "FoodFrustration"]:
        b = uk[uk.context == label]
        n, hits, hist = test(
            a.groupby("animal_id")[PANEL].median(),
            b.groupby("animal_id")[PANEL].median(),
            a[PANEL].std(ddof=0),
            "UK",
            win,
            label,
        )
        save("UK", win, label, n, hits, hist, 1)
pd.DataFrame(preds).to_csv(out / "linkage_neighbours.csv", index=False)
pd.DataFrame(histograms).to_csv(out / "linkage_exact_null.csv", index=False)
r = pd.DataFrame(res)
r.to_csv(out / "linkage_results.csv", index=False)
print(r.to_string(index=False))
