"""Verify the release graphics, report, exports and example allocator on UK calls."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import fitz
import pandas as pd
from PIL import Image

base = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(base / "src"), str(base.parent / "audit/src")]
import assignment
import selection


def main():
    tab = base / "tables"
    assert [len(list(tab.glob(f"{j}_*.csv*"))) for j in [33, 34, 35]] == [5, 6, 12]
    assert len(list((base / "figures").glob("*.pdf"))) == 14
    assert len(list((base / "figures").glob("*.png"))) == 14
    with fitz.open(base / "Goat_Vocalization_Phases_33_35.pdf") as doc:
        assert len(doc) == len(doc.get_toc()) == 10
        assert len(doc[-1].get_links()) >= 8
        for i, page in enumerate(doc):
            assert len(page.get_text()) > 600
            assert "EXPLORATORY ANALYSIS" in page.get_text()
            if i in range(1, 8):
                for j in [i * 2 - 1, i * 2]:
                    (path,) = (base / "figures").glob(f"{j:02d}_*.pdf")
                    with fitz.open(path) as f:
                        assert len(f) == 1 and len(f[0].get_drawings()) > 3
                        assert f.metadata["title"] in page.get_text()
                    with Image.open(path.with_suffix(".png")) as im:
                        assert im.width > 1500 and im.height > 800
                        im.verify()
    _, y, g, _, labels, ids, files = selection.data(selection.UK)
    manifest = pd.DataFrame({"file": files, "unit": ids[g], "label": labels[y]})
    with TemporaryDirectory() as tmp:
        a, b = Path(tmp) / "uk.csv", Path(tmp) / "folds.csv"
        manifest.to_csv(a, index=False)
        assignment.apply_csv(a, b, 350000)
        fold = pd.read_csv(b)
        assert fold.unit.nunique() == len(fold) == 10
        assert sorted(fold.fold.value_counts()) == [3, 3, 4]
        assert set(fold.unit) == set(ids)
    print(
        "Verified 23 exports, 14 pairs of charts, ten report pages and a UK manifest allocation."
    )


if __name__ == "__main__":
    main()
