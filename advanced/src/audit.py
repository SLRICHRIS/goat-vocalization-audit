"""Audit support and dependence in a recording manifest. No raw audio is read."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

D = Path("advanced/tables")


def contrasts(d):
    adj = {}
    for outcome, marker in (
        d[["outcome", "marker"]].drop_duplicates().itertuples(index=False, name=None)
    ):
        left = ("o", outcome)
        right = ("m", marker)
        adj.setdefault(left, set()).add(right)
        adj.setdefault(right, set()).add(left)
    clusters = {}
    for key in adj:
        if key in clusters:
            continue
        todo = [key]
        while todo:
            v = todo.pop()
            if v in clusters:
                continue
            clusters[v] = key
            todo.extend(adj[v])
    rows = []
    for a, b in combinations(sorted(d.outcome.unique()), 2):
        x, y = ("o", a), ("o", b)
        k = len(adj[x] & adj[y])
        rows.append(
            dict(
                left=a,
                right=b,
                shared_markers=k,
                estimable=int(clusters[x] == clusters[y]),
            )
        )
    return rows, len(set(clusters.values()))


def inspect(d, name, pairs=None):
    d = d.copy()
    need = {"file", "outcome", "marker"}
    if not need.issubset(d) or d.empty or d.file.duplicated().any():
        raise ValueError("Require file, outcome and marker with unique recordings.")
    for key in need | ({"sha256", "unit", "split", "context"} & set(d)):
        if d[key].isna().any() or d[key].astype(str).str.strip().eq("").any():
            raise ValueError(f"Incomplete {key} field. Omit an unknown optional field.")
        d[key] = d[key].astype(str)
    if "sha256" in d and not d.sha256.str.fullmatch("[a-fA-F0-9]{64}").all():
        raise ValueError("Expected full SHA-256 digests.")
    if "sha256" in d:
        d.sha256 = d.sha256.str.lower()
    if d.outcome.nunique() < 2:
        raise ValueError("At least two observed outcomes required.")
    if "split" in d and set(d.split) != {"train", "test"}:
        raise ValueError("Split must use train and test.")
    rows, k = contrasts(d)
    z = dict(
        study=name,
        files=len(d),
        outcomes=d.outcome.nunique(),
        markers=d.marker.nunique(),
        cells=len(d[["outcome", "marker"]].drop_duplicates()),
        components=k,
        pairs=len(rows),
        direct=sum(r["shared_markers"] > 0 for r in rows),
        estimable=sum(r["estimable"] for r in rows),
    )
    z["design_rank"] = z["markers"] + z["outcomes"] - k
    z["cycles"] = z["cells"] - z["design_rank"]
    if "unit" in d:
        counts = d.unit.value_counts()
        z.update(
            units=len(counts),
            max_unit_share=counts.max() / len(d),
            inverse_concentration=len(d) ** 2 / (counts @ counts),
            units_all_labels=int(
                (d.groupby("unit").outcome.nunique() == z["outcomes"]).sum()
            ),
        )
    if "context" in d:
        z.update(
            contexts=d.context.nunique(),
            deterministic_contexts=int(
                d.groupby("context").outcome.nunique().eq(1).sum()
            ),
        )
    if "sha256" in d:
        g = d.groupby("sha256")
        z.update(
            duplicate_rows=d.sha256.duplicated(keep=False).sum(),
            duplicate_hashes=(g.size() > 1).sum(),
            conflicting_hashes=(g.outcome.nunique() > 1).sum(),
        )
        if "unit" in d:
            z["multi_unit_hashes"] = (g.unit.nunique() > 1).sum()
    if pairs is not None:
        if not {"file_a", "file_b"}.issubset(pairs) or not (
            set(pairs.file_a) | set(pairs.file_b)
        ) <= set(d.file):
            raise ValueError("Pair identifiers must occur in this manifest.")
        if (pairs.file_a == pairs.file_b).any():
            raise ValueError("Self-pair.")
        z["linked_pairs"] = len(
            {tuple(sorted(x)) for x in pairs[["file_a", "file_b"]].to_numpy()}
        )
    if "split" in d:
        tr = d[d.split == "train"]
        te = d[d.split == "test"]
        z["test_files"] = len(te)
        for key in ["marker", "unit", "sha256"]:
            if key in d:
                z["test_seen_" + key] = int(te[key].isin(tr[key]).sum())
        z["unseen_test_labels"] = int((~te.outcome.isin(tr.outcome)).sum())
        if pairs is not None:
            train = set(tr.file)
            test = set(te.file)
            hit = {
                a
                for a, b in pairs[["file_a", "file_b"]].values
                if a in test and b in train
            }
            hit.update(
                {
                    b
                    for a, b in pairs[["file_a", "file_b"]].values
                    if a in train and b in test
                }
            )
            z["test_with_link"] = len(hit)
    warnings = []
    if z.get("max_unit_share", 0) > 0.5:
        warnings.append("One unit contributes more than half of the calls")
    if k > 1:
        warnings.append(
            "Some outcome contrasts are disconnected under additive marker effects"
        )
    if z.get("conflicting_hashes", 0):
        warnings.append("Identical digests have different outcomes")
    if z.get("multi_unit_hashes", 0):
        warnings.append("Identical digests occur under different units")
    if z.get("test_seen_sha256", 0) or z.get("test_with_link", 0):
        warnings.append("Shared audio detected across split")
    if z.get("test_seen_unit", 0):
        warnings.append("Test units represented in training")
    if z.get("unseen_test_labels", 0):
        warnings.append("Missing training labels")
    if "context" in d and z["contexts"] == z["deterministic_contexts"]:
        warnings.append("Context determines label")
    z["flags"] = " | ".join(warnings) or "No listed flag triggered on supplied fields"
    return z, [dict(study=name, **r) for r in rows]


def audit():
    studies = []
    edges = []

    def add(d, name, pairs=None):
        v, r = inspect(d, name, pairs)
        studies.append(v)
        edges.extend(r)

    it = pd.read_csv("results/IT_groups.csv")
    it["outcome"] = it.context
    it["unit"] = it.linked_group
    it["marker"] = it.stem.str.split("ingestion-").str[-1].str.rsplit("-", n=1).str[0]
    it["split"] = it.split.map({"training": "train", "testing": "test"})
    pairs = pd.read_csv("results/IT_integrity_pairs.csv").query("identical_run_s>=.25")
    add(
        it[["file", "outcome", "marker", "unit", "split", "sha256"]],
        "Italy supplied",
        pairs,
    )
    clean = it[it.groupby("unit").context.transform("nunique").eq(1)].copy()
    for key in ["prefix", "full", "linked"]:
        q = clean[["file", "outcome", "unit", "marker", "sha256"]].copy()
        if key == "full":
            q["marker"] = clean.stem.str.split("ingestion-").str[-1]
        if key == "linked":
            q["marker"] = q.unit
        add(q, "Italy " + key)
    uk = pd.read_csv("results/UK_calls.csv")
    uk["outcome"] = uk.context
    uk["unit"] = uk["marker"] = uk.animal_id
    uk["split"] = uk.split.map({"train_raw": "train", "test_raw": "test"})
    uk = uk[["file", "outcome", "unit", "marker", "sha256", "split"]]
    p = pd.read_csv("results/UK_near_duplicates.csv").query("contained_flag==1")
    add(uk, "UK supplied", p)
    add(
        uk[~uk.file.isin(set(p.file_a) | set(p.file_b))].drop(columns="split"),
        "UK caller",
    )
    m = pd.read_csv("results/Ungulate_manifest.csv", dtype={"animal_id": str})
    m["outcome"] = m.valence
    m["marker"] = m.context
    m["unit"] = m.species + "/" + m.animal_id
    v = m[["file", "outcome", "unit", "marker", "context", "sha256"]]
    # A missing animal ID remains unknown in the raw release.
    add(v.drop(columns="unit") if v.unit.isna().any() else v, "OpenFARM supplied")
    for sp, g in m[m.split.isin(["train_raw", "test_raw"])].groupby("species"):
        z = v.loc[g.index].copy()
        z["split"] = g.split.map({"train_raw": "train", "test_raw": "test"})
        add(z, "Supplied split " + sp)
    ids = pd.read_csv("extension/tables/species_features.csv").query("kept").file
    good = v[m.file.isin(ids)]
    add(good, "OpenFARM screened")
    for s, q in good.groupby(m.species):
        add(q, "Screened " + s)
    a = pd.DataFrame(studies)
    e = pd.DataFrame(edges)
    return a, e


def consistency(a):
    base = a.set_index("study")
    test = pd.read_csv(D / "order_graph.csv").set_index("study")
    for key in ["cells", "direct", "components", "estimable", "cycles"]:
        assert (base.loc[test.index, key] == test[key]).all()
    assert (base.loc[test.index, "design_rank"] == test["rank"]).all()
    it = base.loc["Italy supplied"]
    assert (it.test_seen_unit, it.test_seen_sha256, it.test_with_link) == (779, 15, 158)
    raw = base.loc["OpenFARM supplied"]
    assert (raw.duplicate_rows, raw.duplicate_hashes, raw.conflicting_hashes) == (
        575,
        219,
        11,
    )
    g = base.loc["OpenFARM screened"]
    assert (
        g.files,
        g.units,
        g.units_all_labels,
        g.contexts,
        g.deterministic_contexts,
    ) == (2592, 167, 104, 15, 15)
    spec = pd.read_csv(D / "spec_scores.csv")
    pri = (
        pd.read_csv("followup/tables/uncertainty_intervals.csv")
        .query("method=='refit' and protocol=='matched'")
        .set_index("task")
    )
    rows = []
    for country, task in [("IT", "IT8"), ("UK", "UK3")]:
        q = spec[(spec.study == country) & (spec.spec == 0)]
        x = pri.loc[task]
        assert np.isclose(q[q.unit == "Calls"].gap.item() * 100, x.observed)
        rows.append(
            dict(
                study=country,
                matched_file=100 * q.iloc[0].file_f1,
                held_group=100 * q.iloc[0].held_f1,
                gap=x.observed,
                refit_lo=x.lo,
                refit_hi=x.hi,
                basic_lo=x.basic_lo,
                basic_hi=x.basic_hi,
                group_weighted_gap=100 * q[q.unit == "Groups"].gap.item(),
            )
        )
    orig = pd.read_csv("extension/tables/species_audit.csv").set_index("species")
    for sp, row in orig[orig.test_raw > 0].iterrows():
        z = base.loc["Supplied split " + sp]
        assert (
            z.test_files == row.test_raw and z.test_seen_sha256 == row.test_raw_matches
        )
    src = pd.read_csv("followup/tables/estimator_predictions.csv").query("k==5")
    err = src.groupby(["model", "method"]).abs_error.mean().unstack()
    assert (err.Graph > err.Mean).all()
    return pd.DataFrame(rows), err.rename_axis(columns=None).reset_index()


def save(z, key, check):
    path = D / ("audit_" + key + ".csv")
    if not check:
        z.to_csv(path, index=False, float_format="%.12g")
    pd.testing.assert_frame_equal(
        z, pd.read_csv(path), atol=1e-9, rtol=1e-8, check_dtype=False
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path)
    p.add_argument("--pairs", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.manifest:
        if a.check or not a.out:
            p.error("Supply --out for an external manifest, without --check.")
        z, e = inspect(
            pd.read_csv(a.manifest, dtype=str),
            "custom",
            pd.read_csv(a.pairs, dtype=str) if a.pairs else None,
        )
        a.out.mkdir(parents=True, exist_ok=False)
        pd.DataFrame([z]).to_csv(a.out / "audit.csv", index=False)
        pd.DataFrame(e).to_csv(a.out / "contrasts.csv", index=False)
        print(z)
    else:
        if a.pairs or a.out:
            p.error("Use --manifest with --pairs and --out.")
        z, e = audit()
        scores, errors = consistency(z)
        for key, tab in [
            ("studies", z),
            ("contrasts", e),
            ("gaps", scores),
            ("estimator", errors),
        ]:
            save(tab, key, a.check)
        print("Checked", len(z), "designs and", len(e), "contrast rows.")
