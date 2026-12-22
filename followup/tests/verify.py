"""Independent checks on public predictions, source membership, metrics and reports."""

import argparse
import hashlib
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

import fitz
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path("extension/src").resolve()))
from design import components, source

F = Path("followup")
T = F / "tables"


def close(a, b):
    np.testing.assert_allclose(a, b, atol=1e-8, rtol=0)


def verify_name(d):
    # Independent, direct nearest-number rule. No path, context order or token run information.
    val = np.array([int(Path(s).name.split(".")[1], 36) for s in d.file], dtype=np.int64)
    assert len(np.unique(val)) == 848
    y = d.context.to_numpy()
    for k in range(1, 6):
        tr = np.where(d.group_fold.to_numpy() != k)[0]
        te = np.where(d.group_fold.to_numpy() == k)[0]
        idx = np.abs(val[te, None] - val[tr]).argmin(axis=1)
        assert np.array_equal(y[te], y[tr[idx]])
    print("Path-free nearest number rule verified on 4,147 held-out recordings.")


def verify_blocks(d):
    b = pd.read_csv(T / "blocks_folds.csv").set_index("token")
    p = pd.read_csv(T / "blocks_predictions.csv.gz")
    scores = pd.read_csv(T / "blocks_scores.csv").set_index(["model", "rep"])
    s = pd.read_csv(T / "blocks_summary.csv").set_index("model")
    a = d.loc[p.row]
    assert len(a) == 4142 and p.row.is_unique and a.group.nunique() == 848
    assert np.array_equal(pd.Categorical(a.context).codes, p.truth)
    tokens = [int(Path(x).name.split(".")[1], 36) for x in a.file]
    assert np.array_equal(tokens, p.token)
    index = pd.MultiIndex.from_frame(b[["context", "size", "groups"]])
    folds = b.iloc[:, 3:]
    assert folds.shape == (846, 100)
    for ix in b.groupby(["context", "size", "groups"]).indices.values():
        z = np.sort(folds.to_numpy()[ix], axis=0)
        assert np.all(z == z[:, :1])
    assert len(index) == len(b)
    for model in s.index:
        for j in range(100):
            close(
                f1_score(p.truth, p[model + "_" + str(j)], average="macro"),
                scores.loc[(model, j), "macro_f1"],
            )
        z = scores.loc[model].macro_f1
        close(z[0], s.loc[model, "blocked"])
        close(z.iloc[1:].mean(), s.loc[model, "permuted"])
    print(
        "Block assignments match by context, size and source count. Recomputed 200 cross-validation scores."
    )


def verify_exposure(d):
    z = pd.read_csv(T / "exposure_plan.csv")
    assert d.file.equals(z.file) and d.group.equals(z.group)
    z["y"] = pd.Categorical(z.context).codes
    train = z.role.isin(["backbone", "candidate"])
    test = z.role == "panel"
    assert test.sum() == 754 and z.group[test].nunique() == 432
    assert z.split[test].eq("testing").all() and z.split[train].eq("training").all()
    assert not set(z[z.role == "backbone"].group) & set(z.group[test])
    cc = components(d)
    assert not set(cc[train]) & set(cc[z.split == "testing"])
    sizes = z[z.role == "candidate"].groupby(["pair", "side"]).size().unstack()
    assert sizes.shape == (216, 2) and np.array_equal(sizes.A, sizes.B)
    assert z[test].groupby("pair").context.nunique().eq(1).all()
    assert z[z.role == "backbone"].shape[0] + sizes.A.sum() == 1789
    s = pd.read_csv(T / "exposure_summary.csv").set_index("model")
    for model in s.index:
        q = pd.read_csv(T / f"exposure_{model}_predictions.csv.gz").join(
            z[["pair", "side", "group", "role", "y"]], on="row"
        )
        assert q.role.eq("panel").all() and len(q) == 754 * 86 and q.p_true.between(0, 1).all()
        m = pd.read_csv(T / f"exposure_{model}_paths.csv").set_index(["path", "panel", "dose"])
        assert len(m) == 172
        for (path, target), u in q.groupby(["path", "target_pct"]):
            assert u.row.is_unique and len(u) == 754
            exp = u.groupby(["pair", "side"]).seen.agg(["min", "max"])
            assert (exp["min"] == exp["max"]).all() and exp["min"].groupby(level=0).sum().eq(
                1
            ).all()
            assert exp.loc[(slice(None), "A"), "min"].sum() == round(target * 216 / 100)
            for side, v in u.groupby("side"):
                w = 1 / v.groupby("group").row.transform("size")
                r = m.loc[(path, side, target if side == "A" else 100 - target)]
                close(r.macro_f1, f1_score(v.y, v.pred, sample_weight=w, average="macro"))
                close(r.p_true, np.average(v.p_true, weights=w))
                close(r.accuracy, np.average(v.pred == v.y, weights=w))
        f = m.reset_index().groupby("dose").macro_f1.mean()
        close(f.loc[100] - f.loc[0], s.loc[model, "f1_change"])
        l = pd.read_csv(T / f"exposure_{model}_swaps.csv").join(z[["group", "y"]], on="row")
        assert (l.truth == l.y).all() and len(l) == 754
        diff = np.where(l.seen == 1, l.p_true - l.swapped_p_true, l.swapped_p_true - l.p_true)
        close(pd.Series(diff).groupby(l.group).mean().mean(), s.loc[model, "local_gain"])
    print("Reciprocal exposure verified across 344 panel scores and 432 one-pair switches.")


def verify_alignment():
    scores = pd.read_csv(T / "alignment_scores.csv").set_index(["model", "trial"])
    u = pd.read_csv(T / "alignment_folds.csv.gz")
    z = pd.read_csv(T / "alignment_predictions.csv.gz")
    d = pd.read_csv(T / "blocks_predictions.csv.gz")
    assert (
        np.array_equal(u.row, z.row)
        and np.array_equal(z.row, d.row)
        and np.array_equal(d.truth, u.truth)
    )
    for rep in range(1, 21):
        cells = []
        for c, arm in enumerate(["block", "shuffle"]):
            a = u[f"trial{rep}_{c}"]
            assert a.groupby(d.token).nunique().max() == 1
            cells.append(np.bincount(5 * d.truth + a, minlength=40))
            for model in ["Forest", "Logistic"]:
                close(
                    scores.loc[(model, rep), arm],
                    f1_score(d.truth, z[f"{model}_{rep}_{c}"], average="macro"),
                )
        assert np.array_equal(*cells)
    print("Cross-checked 80 aligned scores, token exclusion and per-fold class counts.")


def verify_species():
    pred = pd.read_csv(T / "estimator_predictions.csv")
    f = pd.read_csv(T / "estimator_features.csv")
    v = pd.read_csv("extension/tables/species_scores.csv").set_index(["model", "species"])
    for row in pred.itertuples():
        actual = v.loc[row.model, row.species]
        close(row.observed_gap, actual.gap)
        close(row.error, actual.gap - row.predicted_gap)
        if row.method in ["Mean", "Graph"]:
            tr = v.loc[row.model].drop(index=row.species)
            assert len(tr) == row.train_species == 6
            x = f[f.k == row.k].set_index("species").graph.clip(lower=0)
            b = x[tr.index]
            estimate = (
                tr.gap.mean()
                if row.method == "Mean"
                else max(0, (b * tr.gap).sum() / (b * b).sum()) * x[row.species]
            )
            close(row.predicted_gap, estimate)
    s = pd.read_csv(T / "estimator_scores.csv").set_index(["k", "model", "method"])
    for key, dd in pred.groupby(["k", "model", "method"]):
        assert dd.species.nunique() == len(dd) == 7
        close(dd.error.abs().mean(), s.loc[key, "mae"])
    print(
        "All held-species errors verified. Graph and mean forecasts reconstructed with six species each."
    )


def check_release():
    files = {
        p
        for p in F.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.name != "SHA256SUMS.txt"
    }
    seen = set()
    for line in (F / "SHA256SUMS.txt").read_text().splitlines():
        digest, name = line.split("  ", 1)
        p = Path(name)
        assert (
            p in files and p not in seen and hashlib.sha256(p.read_bytes()).hexdigest() == digest
        ), p
        seen.add(p)
    assert files == seen
    print("Release SHA-256 checks passed for", len(files), "files.")


def check_layout():
    for md in F.rglob("*.md"):
        for url in re.findall(r"\]\(([^)]+)\)", md.read_text()):
            u = urlsplit(url)
            if not u.scheme and u.path:
                assert (md.parent / u.path).exists(), (md, url)
    charts = sorted((F / "figures").glob("*.pdf"))
    assert [int(p.name[:2]) for p in charts] == list(range(1, 25))
    for p in charts:
        with fitz.open(p) as doc:
            assert len(doc) == 1 and len(doc[0].get_text()) > 60
        with Image.open(p.with_suffix(".png")) as im:
            assert im.width >= 1200 and im.width > im.height
            im.verify()
    with fitz.open(F / "Goat_Vocalization_Phases_14_18.pdf") as doc:
        assert len(doc) == len(doc.get_toc()) == 15
        assert all(len(p.get_text()) > 300 for p in doc)
        assert sum(len(p.get_xobjects()) > 0 for p in doc) >= 12
    print("Verified local document links, 24 PNG/PDF pairs and the 15-page report.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", action="store_true")
    ap.add_argument("--tables-only", action="store_true")
    args = ap.parse_args()
    if args.release:
        check_release()
    d = source()
    verify_name(d)
    verify_exposure(d)
    verify_species()
    verify_blocks(d)
    verify_alignment()
    if not args.tables_only:
        check_layout()
