"""Independent report, cross-analysis and public manifest interface checks."""

import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import fitz
import numpy as np
import pandas as pd
from PIL import Image

A = Path("advanced")
T = A / "tables"


def read(name):
    return pd.read_csv(T / (name + ".csv"))


def numbers():
    group = read("order_buffer").query("cap == 20").set_index("radius")
    gap = group.at[0, "main_f1"] - group.at[20, "main_f1"]
    assert np.isclose(gap, 0.0703989417243)
    tests = read("order_tests").set_index("statistic")
    assert np.isclose(gap, tests.at["gap", "observed"])
    assert (tests.holm3 == 0.003).all()
    cohort = read("transfer_cohort")
    cells = read("hierarchy_cells")
    assert len(cells) == 271 and cells["count"].sum() == len(cohort) == 2592
    assert cohort.paired.sum() == 2147 and cohort.three.sum() == 1666
    for flag, n in [("paired", 104), ("three", 71)]:
        a = cohort.loc[cohort[flag], ["species", "animal_id"]].drop_duplicates()
        c = cells.groupby(["species", "animal_id"])["count"].agg(["size", "min"])
        b = c[(c["size"] == 2) & (c["min"] >= (3 if flag == "three" else 1))]
        assert len(a) == len(b) == n and set(
            a.itertuples(index=False, name=None)
        ) == set(b.index)
    tr = (
        read("transfer_intervals")
        .query("species=='Seven-species mean'")
        .set_index("metric")
    )
    pur = (
        read("transfer_purge_intervals")
        .query("targets=='all seven'")
        .set_index("metric")
    )
    assert np.isclose(tr.at["rank_auc", "point"], pur.at["rank_auc", "point"])
    assert np.isclose(tr.at["rank_auc", "point"], 0.609153004919513)
    assert tr.at["gain", "lo"] < 0 < tr.at["gain", "hi"]
    assert pur.at["matched_change", "lo"] < 0 < pur.at["matched_change", "hi"]
    d = read("donor_refits")
    assert len(d) == 500 and d.eligible.sum() == 408
    assert np.isclose(
        read("donor_uk_scores").query("quota==2").contrast.mean(), 0.0467, atol=0.00005
    )
    design = read("donor_factor_plan")
    assert design.test_files.sum() == 760
    assert len(design) * 16 + 8 * (design.shared >= 0).sum() == 7776
    panel = read("spec_scores")
    assert len(panel) == 192 and panel.groupby(["study", "unit"]).size().eq(48).all()
    assert panel[panel.gap > 0].groupby("study").size().to_dict() == {
        "IT": 94,
        "UK": 92,
    }
    uk = panel.query("unit=='Groups' and study=='UK'")
    assert (uk.sim_low <= 0).all() and round(100 * uk.gap.median(), 2) == 7.67
    dur = read("hierarchy_posterior").query("measure=='active_s'").set_index("design")
    assert dur.at["base", "hi"] < 0 < dur.at["wide", "hi"]
    np.testing.assert_allclose(
        2 ** dur.loc["base", ["mean", "lo", "hi"]].to_numpy(dtype=float),
        [0.788, 0.630, 0.987],
        atol=0.00051,
    )
    assert len(read("audit_studies")) == 20 and len(read("audit_contrasts")) == 132


def manifest_round_trip():
    # Use unmodified observations and independently construct a custom CSV.
    d = pd.read_csv("results/IT_groups.csv")
    m = d[["file", "context", "linked_group", "split", "sha256"]].rename(
        columns={"context": "outcome", "linked_group": "unit"}
    )
    m["split"] = m.split.str.replace("ing$", "", regex=True)
    m["marker"] = d.stem.str.extract(r"ingestion-(.+)-[^-]+$", expand=False)
    links = pd.read_csv("results/IT_integrity_pairs.csv").query(
        "identical_run_s >= 0.25"
    )
    with TemporaryDirectory() as folder:
        p = Path(folder)
        m.to_csv(p / "m.csv", index=False)
        links[["file_a", "file_b"]].to_csv(p / "l.csv", index=False)
        cmd = [
            sys.executable,
            str(A / "src/audit.py"),
            "--manifest",
            str(p / "m.csv"),
            "--pairs",
            str(p / "l.csv"),
            "--out",
            str(p / "out"),
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        z = pd.read_csv(p / "out/audit.csv").iloc[0]
        known = read("audit_studies").set_index("study").loc["Italy supplied"]
        for field in [
            "files",
            "markers",
            "test_seen_sha256",
            "test_with_link",
            "test_seen_unit",
            "linked_pairs",
            "test_files",
            "estimable",
            "design_rank",
        ]:
            assert z[field] == known[field], field
        assert (
            z.test_with_link == 158
            and z.test_seen_unit == 779
            and z.test_seen_sha256 == 15
        )
        assert len(pd.read_csv(p / "out/contrasts.csv")) == 28
        # Repeated input IDs must fail before creating an output folder.
        pd.concat([m, m.iloc[:1]]).to_csv(p / "m.csv", index=False)
        cmd[-1] = str(p / "failed")
        result = subprocess.run(cmd, capture_output=True, text=True)
        assert (
            result.returncode
            and "unique recordings" in result.stderr
            and not (p / "failed").exists()
        )


def outputs():
    assert len(list(T.glob("*.csv*"))) == 56
    charts = sorted((A / "figures").glob("*.pdf"))
    assert len(charts) == len(list((A / "figures").glob("*.png"))) == 24
    with fitz.open(A / "Goat_Vocalization_Phases_19_28.pdf") as report:
        assert len(report) == len(report.get_toc()) == 15
        assert sum(len(p.get_links()) for p in report) == 23
        for j, src in enumerate(charts):
            assert int(src.name[:2]) == j + 1
            with Image.open(src.with_suffix(".png")) as png:
                png.verify()
            with fitz.open(src) as chart:
                assert len(chart) == 1
                lines = [
                    line
                    for b in chart[0].get_text("dict")["blocks"]
                    for line in b.get("lines", [])
                ]
                top = min(lines, key=lambda line: line["bbox"][1])
                title = "".join(span["text"] for span in top["spans"]).strip()
                assert len(title) > 18 and title in (A / "figures/README.md").read_text(
                    encoding="utf8"
                )
                assert title.strip() in report[1 + j // 2].get_text(), src
            assert len([x for x in report[1 + j // 2].get_xobjects() if x[2] == 0]) == 2
        for page in report:
            assert "\ufffd" not in page.get_text()
    for doc in A.rglob("*.md"):
        for link in re.findall(r"\]\(([^)]+)\)", doc.read_text(encoding="utf8")):
            if link.startswith(("https://", "#")):
                continue
            assert (doc.parent / link.split("#")[0]).exists(), (doc, link)
    print(
        "Cohorts, primary results, CLI, 56 tables, 24 figure pairs, 15 report pages and Markdown links verified."
    )


if __name__ == "__main__":
    numbers()
    manifest_round_trip()
    outputs()
