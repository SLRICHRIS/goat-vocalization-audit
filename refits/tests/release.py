"""Independent checks of release claims, table relationships and figure placement."""

import re
from pathlib import Path

import fitz
import numpy as np
import pandas as pd
from PIL import Image

R = Path("refits")
P = R / "figures"
T = R / "tables"


def validate():
    prior = pd.read_csv("audit/tables/30_performance.csv")
    results = pd.read_csv(T / "31_ranges.csv")
    data = results[results.method == "refit"]
    for row in prior[~prior.task.isin(["Italy", "UK paired"])].itertuples():
        q = data[(data.task == row.task) & (data.weight == row.weight)].set_index(
            "metric"
        )
        np.testing.assert_allclose(
            q.loc[["f1", "brier"], "observed"],
            [row.delta_f1, row.delta_brier],
            atol=1e-10,
            rtol=0,
        )
    exact = pd.read_csv(T / "support_exact.csv")
    across = exact.query(
        "design=='fixed' and reps=='all' and task!='UK paired'"
    ).set_index("task")
    all7 = across.loc["Seven species"]
    assert np.isclose(all7.probability, across.drop("Seven species").probability.prod())
    assert all7.supported == 141
    pool = data.query("task=='Seven species' and weight=='unit' and metric=='f1'").iloc[
        0
    ]
    assert pool.n == 141
    fits = pd.read_csv(T / "31_fits.csv.gz").query("draw>=0")
    assert len(fits) == 5376 and (fits.status == "ok").sum() == 5178
    assert ((fits.status == "ok").groupby(fits.draw).all()).sum() == 141
    q = (
        pd.read_csv(T / "31_aggregate.csv")
        .query("weight=='unit' and metric=='f1'")
        .iloc[0]
    )
    assert np.isclose(q.mean_upper - q.mean_lower, 2 * 198 / 5376)
    uk = pd.read_csv(T / "32_draw_support.csv")
    assert (
        len(uk) == 256
        and uk.ten_status.eq("ok").all()
        and uk.nine_status.eq("ok").all()
    )
    assert (
        uk[uk.donor.eq(0)].old_status.ne("ok").sum() == 89
        and uk.old_status.ne("ok").sum() == 91
    )
    scores = (
        pd.read_csv(T / "32_scores.csv")
        .query("design=='without' and weight=='animal'")
        .set_index("policy")
    )
    assert (scores.calls == 69).all() and (scores.animals == 9).all()
    np.testing.assert_allclose(
        scores.loc[["strict", "file", "logistic"], "f1"],
        [0.57572722307, 0.60464506322, 0.62617935422],
        atol=1e-9,
        rtol=0,
    )
    c = pd.read_csv(T / "32_animals.csv").query(
        "design=='without' and policy=='strict'"
    )
    assert (
        c.isolation.sum() == 20
        and c.frustration.sum() == 49
        and (c.isolation == 1).sum() == 4
    )
    assert sum(c.recall_isolation == 0) == 4


def materials():
    figs = sorted(P.glob("*.pdf"))
    assert len(figs) == len(list(P.glob("*.png"))) == 14
    with fitz.open(R / "Goat_Vocalization_Phases_31_32.pdf") as report:
        assert len(report) == len(report.get_toc()) == 10
        for j, p in enumerate(figs):
            assert p.name.startswith(f"{j + 1:02}_")
            with Image.open(p.with_suffix(".png")) as png:
                png.verify()
            page = report[1 + j // 2]
            with fitz.open(p) as one:
                title = one.metadata["title"]
                assert len(title) > 20 and title in page.get_text(), p
                assert title in (P / "README.md").read_text(encoding="utf-8")
            assert len([x for x in page.get_xobjects() if x[2] == 0]) == 2
        for page in report:
            assert len(page.get_links()) >= 1 and "\ufffd" not in page.get_text()
    for doc in R.rglob("*.md"):
        for link in re.findall(r"\]\(([^)]+)\)", doc.read_text(encoding="utf8")):
            if link.startswith(("https://", "#")):
                continue
            assert (doc.parent / link.split("#")[0]).exists(), (doc, link)
    print(
        f"Matched both prior studies, the exact support counts, {len(list(T.glob('*.csv*')))} result tables, 14 figure pairs and 10 report pages."
    )


if __name__ == "__main__":
    validate()
    materials()
