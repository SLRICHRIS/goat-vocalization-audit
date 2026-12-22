"""Input tables, fixed feature panel and evaluation designs for the extension."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

T = Path("extension/tables")
P = Path("extension/figures")
R = Path("results")
T.mkdir(parents=True, exist_ok=True)
P.mkdir(parents=True, exist_ok=True)
PANEL = [
    "active_s",
    "amp_iqr_db",
    "amp_change_db",
    "zcr",
    "centroid_hz",
    "rolloff85_hz",
    "entropy",
    "flatness",
] + [f"mfcc{i:02d}" for i in range(1, 7)]


def source(country="IT"):
    d = pd.read_csv(R / f"{country}_calls.csv")
    if country == "IT":
        g = pd.read_csv(R / "IT_groups.csv")
        d = d.merge(g, on=["file", "context", "sha256", "split"], how="left", validate="1:1")
        assert len(d) == 4147 and not d.group_fold.isna().any()
        d["group"] = d.linked_group
    else:
        p = pd.read_csv(R / "UK_near_duplicates.csv").query("contained_flag==1")
        d = d[~d.file.isin(set(p.file_a) | set(p.file_b))].copy()
        assert len(d) == 357
        d["group"] = d.animal_id.astype(str)
    return d


def labels(d, binary=False):
    if binary:
        return d.context.isin(["Social isolation", "ShortIsolation"]).to_numpy(dtype=int)
    return pd.Categorical(d.context).codes.astype(int)


def pairs(d):
    idx = dict(zip(d.file, range(len(d))))
    p = pd.read_csv(R / "IT_integrity_pairs.csv")
    return p.file_a.map(idx).to_numpy(), p.file_b.map(idx).to_numpy(), p.identical_run_s.to_numpy()


def components(d, minimum=0.25):
    a, b, dur = pairs(d)
    parent = np.arange(len(d))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for x, y in zip(a[dur >= minimum], b[dur >= minimum]):
        parent[root(x)] = root(y)
    return np.array([root(i) for i in range(len(d))])


def designs(d, country="IT", seed=42):
    y = labels(d)

    def folds(source):
        out = np.full(len(y), -1)
        for j, (_, ix) in enumerate(source):
            out[ix] = j
        assert out.min() == 0
        return out

    orig = (d.split.isin(["testing", "test_raw"])).to_numpy()
    yield "supplied", np.where(orig, 0, -1)
    yield "random", folds(StratifiedKFold(5, shuffle=True, random_state=seed).split(d, y))
    if country == "IT":
        for name, groups in [("exact", d.sha256), ("excerpt", components(d))]:
            z = folds(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(d, y, groups))
            assert pd.Series(z).groupby(np.array(groups)).nunique().max() == 1
            yield name, z
        z = d.group_fold.to_numpy(int) - 1
        yield "linked", z
        matched = z.copy()
        rng = np.random.default_rng(seed)
        for c in np.unique(y):
            matched[y == c] = rng.permutation(z[y == c])
            assert np.array_equal(np.bincount(matched[y == c]), np.bincount(z[y == c]))
        yield "matched", matched
    else:
        yield "caller", pd.Categorical(d.animal_id).codes.astype(int)


def exclusions(d):
    test = d.split.eq("testing").to_numpy()
    tr = ~test
    a, b, r = pairs(d)
    covered = np.zeros(len(d))
    np.maximum.at(covered, a[test[b]], r[test[b]])
    np.maximum.at(covered, b[test[a]], r[test[a]])
    cc = components(d)
    conditions = dict(
        identical=tr & d.sha256.isin(d.sha256[test]).to_numpy(),
        direct_1000=tr & (covered >= 1),
        direct_500=tr & (covered >= 0.5),
        direct_250=tr & (covered >= 0.25),
        connected=tr & np.isin(cc, cc[test]),
        source=tr & d.group.isin(d.group[test]).to_numpy(),
    )
    assert [conditions[x].sum() for x in ("identical", "direct_250", "connected", "source")] == [
        15,
        177,
        215,
        2721,
    ]
    return conditions


if __name__ == "__main__":
    d = source()
    for name, k in exclusions(d).items():
        print(name, k.sum())
    for c in ["IT", "UK"]:
        a = source(c)
        print(c, [(n, len(np.unique(z))) for n, z in designs(a, c)])
