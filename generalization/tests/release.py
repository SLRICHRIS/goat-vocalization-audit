"""Verify all figure pairs, downloadable tables, local links and PDF pages."""

import re
from pathlib import Path

import fitz
import numpy as np
import pandas as pd
from PIL import Image

base = Path(__file__).resolve().parents[1]
tab = base / "tables"
fig = base / "figures"
assert [len(list(tab.glob(f"{j}*.csv*"))) for j in ("38_", "40m_", "40i_", "40h_")] == [
    13,
    6,
    5,
    7,
]
assert len(list(fig.glob("*.pdf"))) == len(list(fig.glob("*.png"))) == 18
with fitz.open(base / "Goat_Vocalization_Phases_38_40.pdf") as doc:
    assert len(doc) == len(doc.get_toc()) == 13
    assert len(doc[-1].get_links()) >= 10
    for i, page in enumerate(doc):
        assert "EXPLORATORY ANALYSIS" in page.get_text() and len(page.get_text()) > 600
        if i in range(1, 10):
            for j in [2 * i - 1, 2 * i]:
                (chart,) = fig.glob(f"{j:02d}_*.pdf")
                with fitz.open(chart) as z:
                    assert len(z) == 1 and z.metadata["title"] in page.get_text()
                    assert len(z[0].get_drawings()) >= 4
                with Image.open(chart.with_suffix(".png")) as im:
                    assert im.width >= 1600 and im.height >= 800
                    im.verify()
for src in base.rglob("*.md"):
    for dst in re.findall(r"\]\(([^\)]+?)\)", src.read_text()):
        if not dst.startswith(("https://", "http://", "#")):
            assert (src.parent / dst.split("#")[0]).exists(), (src, dst)
out = pd.read_csv(tab / "38_outcomes.csv")
assert np.array_equal(out.attempts, out.successful + out.failed)
assert np.array_equal(
    out.attempts, out.both + out.only_optimized + out.only_rule + out.neither
)
assert (out.all_rules <= out.both).all()
d = pd.read_csv(tab / "38_contrasts.csv")
assert (d.matched == d.positive + d.negative + d.tied).all()
assert ((d.matched >= 100) == d.lo.notna()).all()
assert (d.loc[d.matched > 0, "matched"] > 0).all()
h = pd.read_csv(tab / "40h_within.csv").query("joint==0").set_index("rule")
s = pd.read_csv(tab / "40h_species.csv").query("joint==0")
for z in h.index:
    a = s[s.rule == z]
    assert np.isclose(a.copies_1.prod(), h.loc[z, "fixed"], rtol=1e-13)
    assert np.isclose(
        a[["rep0", "rep1", "rep2"]].mean().mean(), h.loc[z, "single_mean"], rtol=1e-13
    )
print(
    "Verified 31 data exports, all 18 chart pairs, internal links, denominators and 13 report pages."
)
