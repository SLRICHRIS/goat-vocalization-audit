"""Verify detected sample overlaps against the archive. Build conservative folds for future use."""

import hashlib
import io
import sys
import wave
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

out = Path("results")
zpath = Path(sys.argv[1])
assert hashlib.md5(zpath.read_bytes()).hexdigest() == "781f02500d82ed8a0d90fdb97dc46cdf"
d = pd.read_csv(out / "IT_calls.csv")
assert len(d) == 4147
d["stem"] = d.file.str.split("/").str[-1].str.replace(r"\.s[0-9]+\.wav$", "", regex=True)
p = pd.read_csv(out / "IT_integrity_pairs.csv")
same = p[p.identical_run_s >= 0.25]
with zipfile.ZipFile(zpath) as z:

    def load(f):
        with wave.open(io.BytesIO(z.read(f))) as w:
            assert w.getsampwidth() == 2 and w.getframerate() == 16000 and w.getnchannels() == 1
            return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")

    for row in same.itertuples():
        a = load(row.file_a)
        b = load(row.file_b)
        left = int(row.run_start_a)
        right = int(row.run_start_b)
        k = int(row.identical_run_samples)
        assert (
            k >= 4000
            and np.array_equal(a[left : left + k], b[right : right + k])
            and len(np.unique(a[left : left + k])) > 2
        )
cross = same[same.cross_split == 1]
matched = set(cross.file_a) | set(cross.file_b)
affected = {x for x in matched if x.startswith("testing/")}
assert len(affected) == 158
d["test_overlap"] = d.file.isin(affected)
d["same_stem_as_train"] = (d.split == "testing") & d.stem.isin(d[d.split == "training"].stem)
d["exact_train_copy"] = (d.split == "testing") & d.sha256.isin(d[d.split == "training"].sha256)
assert d.same_stem_as_train.sum() == 779 and d.exact_train_copy.sum() == 15
# Merge all stems directly or transitively linked by a detected waveform match.
smap = d.set_index("file").stem.to_dict()
groups = {s: s for s in d.stem.unique()}


def root(s):
    while groups[s] != s:
        s = groups[s]
    return s


for row in p.itertuples():
    if row.identical_run_s >= 0.25 or row.abs_whole_corr >= 0.95:
        a, b = root(smap[row.file_a]), root(smap[row.file_b])
        groups[max(a, b)] = min(a, b)
d["linked_group"] = d.stem.map(root)
d["group_fold"] = -1
splitter = StratifiedGroupKFold(5, shuffle=True, random_state=2026)
for fold, (_, test) in enumerate(splitter.split(d, d.context, groups=d.linked_group), 1):
    d.loc[test, "group_fold"] = fold
assert d.group_fold.min() == 1 and d.groupby("stem").group_fold.nunique().max() == 1
assert d.groupby("sha256").group_fold.nunique().max() == 1
folds = d.set_index("file").group_fold
for row in p.itertuples():
    if row.identical_run_s >= 0.25 or row.abs_whole_corr >= 0.95:
        assert folds[row.file_a] == folds[row.file_b]
d[
    [
        "file",
        "sha256",
        "context",
        "split",
        "stem",
        "test_overlap",
        "same_stem_as_train",
        "exact_train_copy",
        "linked_group",
        "group_fold",
    ]
].to_csv(out / "IT_groups.csv", index=False)
print(
    "Verified pairs", len(same), "and test clips", len(affected), "groups", d.linked_group.nunique()
)
print(pd.crosstab(d.context, d.group_fold))
print(
    "test with no overlapping stem or match",
    ((d.split == "testing") & ~d.test_overlap & ~d.same_stem_as_train).sum(),
)
print(
    "isolation with no overlapping stem or match",
    (
        (d.context == "Social isolation")
        & (d.split == "testing")
        & ~d.test_overlap
        & ~d.same_stem_as_train
    ).sum(),
)
uk = pd.read_csv(out / "UK_calls.csv")
assert uk.sha256.nunique() == 361 and uk.groupby("animal_id").split.nunique().max() == 1
assert d.clip_s.min() > uk.clip_s.max()
print("All UK clips shorter than the shortest Italian clip.")
