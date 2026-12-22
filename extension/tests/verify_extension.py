"""Verify split stress, seven-species scores, figures, report and local references."""

import argparse
import hashlib
import re
from pathlib import Path
from urllib.parse import urlsplit

import fitz
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

root = Path("extension")
tables = root / "tables"


def read(n):
    return pd.read_csv(tables / (n + ".csv"))


def check_scores():
    q = read("species_predictions")
    x = read("species_features")
    x = x.loc[x.kept]
    manifest = pd.read_csv("results/Ungulate_manifest.csv")
    assert len(x) == 2592
    observed = manifest[manifest.file.isin(x.file)]
    assert len(observed) == observed.sha256.nunique() == len(x)
    assert not observed.sha256.isin(manifest.loc[manifest.sha256.duplicated(False), "sha256"]).any()
    assert observed.groupby("species").animal_id.nunique().sum() == 167
    assert observed.metadata_status.eq("matched_data_s1_group").all()
    z = q.merge(
        x[["file", "species", "animal_id", "valence"]],
        on=["file", "species"],
        validate="many_to_one",
    )
    assert len(z) == len(q) == 25920 and not q.duplicated(["file", "rep", "model"]).any()
    assert z.valence.eq("Positive").eq(z.y).all()
    assert z.groupby(["species", "model", "rep", "animal_id"]).id_fold.nunique().max() == 1
    rows = []
    for (s, m, r), v in z.groupby(["species", "model", "rep"]):
        np.testing.assert_array_equal(pd.crosstab(v.y, v.file_fold), pd.crosstab(v.y, v.id_fold))
        for weighting in ["file", "animal"]:
            w = None if weighting == "file" else 1 / v.groupby("animal_id").file.transform("size")
            rows.append(
                dict(
                    species=s,
                    model=m,
                    weighting=weighting,
                    **{
                        k + "_f1": f1_score(
                            v.y, v[k + "_p"] > 0.5, average="macro", sample_weight=w
                        )
                        for k in ["id", "file"]
                    },
                )
            )
    estimates = pd.DataFrame(rows)
    for k, name in [("file", "species_scores"), ("animal", "species_equal_id")]:
        v = (
            estimates[estimates.weighting == k]
            .groupby(["species", "model"])[["id_f1", "file_f1"]]
            .mean()
        )
        expected = read(name).set_index(["species", "model"]).loc[v.index]
        np.testing.assert_allclose(v, expected[["id_f1", "file_f1"]], atol=1e-8)
    z = read("stress_scores")
    r = pd.read_csv(tables / "stress_predictions.csv.gz")
    d = read("italy_design")
    assert len(z) == 70 and len(r) == 4147
    assert np.array_equal(pd.Categorical(d.context).codes, r.truth)
    for x in z.itertuples():
        a = r[f"fold_{x.seed}_{x.pct}"]
        b = r[f"fold_{x.seed}_0"]
        np.testing.assert_array_equal(pd.crosstab(a, r.truth), pd.crosstab(b, r.truth))
        obs = (a.groupby(d.group).transform("nunique") > 1).mean()
        assert np.isclose(obs, x.exposed) and (x.pct != 0 or obs == 0)
        assert np.isclose(
            f1_score(r.truth, r[f"{x.model}_{x.seed}_{x.pct}"], average="macro"), x.f1
        )
    print(
        "Checked 140 species protocol scores under two weighting rules and 70 split-stress scores."
    )


def check_files(rebuilt):
    items = [
        p
        for d in ["figures", "tables"]
        for p in (root / d).iterdir()
        if p.is_file() and p.suffix != ".md"
    ] + [root / "Goat_Vocalization_Phases_6_13.pdf"]
    assert len(items) == 137, len(items)
    if not rebuilt:
        checks = {
            line.split("  ", 1)[1]: line[:64]
            for line in (root / "SHA256SUMS.txt").read_text().splitlines()
        }
        assert set(checks) == {p.as_posix() for p in items}
        for p in items:
            assert hashlib.sha256(p.read_bytes()).hexdigest() == checks[p.as_posix()], p
    gallery = (root / "figures/README.md").read_text()
    pngs = sorted((root / "figures").glob("*.png"))
    assert len(pngs) == 36
    for i, p in enumerate(pngs, 1):
        assert (
            p.name.startswith(f"{i:02d}_")
            and p.name in gallery
            and p.with_suffix(".pdf").name in gallery
        )
        assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        with fitz.open(p.with_suffix(".pdf")) as doc:
            assert len(doc) == 1 and doc[0].get_text().strip()
    with fitz.open(items[-1]) as doc:
        assert len(doc) == len(doc.get_toc()) == 20
        assert sum(len(x.get_links()) for x in doc) == 60
        assert all(len(x.get_text()) > 150 for x in doc)
    links = 0
    for p in root.rglob("*.md"):
        for link in re.findall(r"\]\(([^)]+)\)", p.read_text()):
            if not urlsplit(link).scheme and urlsplit(link).path:
                assert (p.parent / urlsplit(link).path).exists(), (p, link)
                links += 1
    print("Verified 36 PNG/PDF graph pairs, 20 report pages and", links, "relative links.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuilt", action="store_true")
    a = ap.parse_args()
    check_scores()
    check_files(a.rebuilt)
