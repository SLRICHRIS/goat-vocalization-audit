"""Validate tables against the measurements and the frozen reporting targets."""

import math
from pathlib import Path

import numpy as np
import pandas as pd


def read(s):
    return pd.read_csv(Path("results") / (s + ".csv"))


it = read("IT_calls")
uk = read("UK_calls")
assert len(it) == 4147 and len(uk) == 361 and uk.animal_id.nunique() == 19
assert it.animal_id.isna().all() and len(it[abs(it.clip_s - 2) > 1e-9]) == 10
assert (
    it.clip_s.min() > uk.clip_s.max() and it.sha256.nunique() == 4132 and uk.sha256.nunique() == 361
)
assert len(read("Ungulate_manifest")) == 3181
assert ((it.context == "Social isolation").sum(), (uk.context == "ShortIsolation").sum()) == (
    146,
    188,
)
assert it.sha256.isin(uk.sha256).sum() == 0
g = read("IT_groups")
assert (
    g.linked_group.nunique() == 849
    and g.test_overlap.sum() == 158
    and g.exact_train_copy.sum() == 15
)
assert (
    g.groupby("linked_group").group_fold.nunique().max() == 1
    and g.groupby("sha256").group_fold.nunique().max() == 1
)
p = read("IT_integrity_pairs")
for t, n in [(0.25, 158), (0.5, 95), (1.0, 42)]:
    q = p[(p.cross_split == 1) & (p.identical_run_s >= t)]
    assert len([x for x in (set(q.file_a) | set(q.file_b)) if x.startswith("testing/")]) == n
for db, d in [("IT", it), ("UK", uk)]:
    assert (read(db + "_embedding").file == d.file).all()
    y = read(db + "_peak350")
    assert (y.file == d.file).all() and (y.clip_s == 0.35).all()
    assert (d.sr * d.clip_s).round().sum() == read(db + "_headers").decoded_samples.sum()
    z = read("quality_audit").query("study==@db and window=='calls' and context=='ALL'").iloc[0]
    assert z.valid_both == d.pitch_gap_st.count() and z.strict == d.pitch_agree_qc.sum()
comp = read("isolation_between_studies")
for window in ["calls", "peak350"]:
    a = read("IT_" + window)
    a = a[a.context == "Social isolation"]
    b = read("UK_" + window)
    b = b[b.context == "ShortIsolation"]
    for r in comp[(comp.window == window) & (comp.unit == "all_files")].itertuples():
        x = a[r.feature].dropna().to_numpy()
        y = b[r.feature].dropna().to_numpy()
        np.testing.assert_allclose(np.sign(x[:, None] - y).mean(), r.cliffs_delta, atol=1e-10)
        np.testing.assert_allclose([np.median(x), np.median(y)], [r.median_a, r.median_b])
l = read("linkage_results")
null = read("linkage_exact_null")
matches = read("linkage_neighbours")
for row in l.itertuples():
    h = null[
        (null.study == row.study) & (null.window == row.window) & (null.context == row.context)
    ]
    z = matches[(matches.study == row.study) & (matches.window == row.window)]
    if row.context != "ALL":
        z = z[z.context == row.context]
    assert len(z) == row.n and (z["query"] == z.nearest).sum() == row.hits
    assert math.isclose(h.probability.sum(), 1) and math.isclose(
        (h.hits * h.probability).sum(), row.expected
    )
    assert math.isclose(h[h.hits >= row.hits].probability.sum(), row.tail_probability, rel_tol=1e-8)
assert l.query("window=='calls' and context=='ALL'").iloc[0].hits == 149
for v, ext in [("f0_hz", 242), ("praat_hz", 44)]:
    d = read("UK_context_swaps_" + v)
    assert len(d) == 256
    assert (d.gain.abs() >= abs(d.gain.iloc[0]) - 1e-12).sum() == ext
m = read("UK_consistency").query("sample=='all'").set_index("feature")
v = read("UK_variance").query("subset=='all'").set_index("feature")
intersect = m.index.intersection(v.index)
for col in ["caller_pct", "context_pct"]:
    np.testing.assert_allclose(m.loc[intersect, col], v.loc[intersect, col], atol=1e-8)
assert len(read("envelope_350ms")) == 4508 and len(read("UK_paired_tests")) == 135
print(
    "Validation passed for source counts, overlap, folds, isolation contrasts, matching, label swaps, ICC inputs and figure cohorts."
)
