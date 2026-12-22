"""Assemble the phases 31–32 report with all 14 vector figures. Run from the project root."""

from io import BytesIO
from pathlib import Path

import fitz
import pandas as pd
from matplotlib.font_manager import FontProperties, findfont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

P = Path("refits/figures")
T = Path("refits/tables")
root = "https://github.com/SLRICHRIS/goat-vocalization-audit"
dest = Path("refits/Goat_Vocalization_Phases_31_32.pdf")
W, H = 640, 912
navy = "#112F47"
teal = "#007565"
rust = "#A6411C"
muted = "#405d73"
grid = "#D6E5EA"
soft = "#EDF5F6"
for n, w in [("R", "normal"), ("B", "bold")]:
    pdfmetrics.registerFont(
        TTFont(n, findfont(FontProperties(family="DejaVu Sans", weight=w)))
    )
buf = BytesIO()
c = Canvas(buf, pagesize=(W, H), invariant=True)
c.setTitle("Goat vocalizations | Can animal-level validation survive full retraining?")


def text(x, y, value, size=10, colour=navy, font="R", align="left", maximum=600):
    value = str(value)
    size = min(
        size, size * maximum / max(0.01, pdfmetrics.stringWidth(value, font, size))
    )
    c.setFont(font, size)
    c.setFillColor(HexColor(colour))
    (c.drawString if align == "left" else c.drawRightString)(x, H - y, value)


def rect(x, y, w, h, col):
    c.setFillColor(HexColor(col))
    c.rect(x, H - y - h, w, h, fill=1, stroke=0)


def para(y, msg, x=36, width=568, size=10, leading=15, color=muted):
    lines = simpleSplit(msg, "R", size, width)
    for j, s in enumerate(lines):
        text(x, y + j * leading, s, size, color)
    return y + len(lines) * leading


def link(x, y, msg, url):
    text(x, y, msg, 9, teal, "B")
    c.linkURL(url, (x, H - y - 4, x + pdfmetrics.stringWidth(msg, "B", 9), H - y + 10))


toc = []
figures = []


def start(section, title):
    if toc:
        c.showPage()
    toc.append([1, title, len(toc) + 1])
    text(36, 31, "BIOACOUSTICS    /    " + section.upper(), 8.7, teal, "B")
    text(604, 31, "22 DEC 2026", 8.7, muted, "B", "right")
    rect(36, 43, 568, 1, grid)
    text(36, 77, title, 21, navy, "B", maximum=568)
    rect(36, 870, 568, 1, grid)
    link(36, 889, "SLRICHRIS   /   goat-vocalization-audit", root)
    text(
        604,
        889,
        f"EXPLORATORY ANALYSIS      {len(toc):02d}   /   10",
        8.2,
        muted,
        "B",
        "right",
    )


def callout(y, title, s, h=89):
    rect(36, y, 568, h, soft)
    rect(36, y, 3, h, teal)
    text(48, y + 20, title, 10.6, teal, "B")
    end = para(y + 39, s, 48, 544, 9.6, 13.9, navy)
    assert end - 6 < y + h, (title, end, y + h)


def table(y, labels, rows, widths):
    for i, row in enumerate([labels] + rows):
        yy = y + i * 23
        xx = 36
        rect(xx, yy, 568, 23, navy if i == 0 else ("#F2F7F9" if i % 2 else "#FFFFFF"))
        for j, (w, s) in enumerate(zip(widths, row)):
            text(
                xx + 6 if not j else xx + w - 6,
                yy + 15,
                s,
                9.2,
                "#FFFFFF" if not i else navy,
                "B" if not i or not j else "R",
                "left" if not j else "right",
                w - 10,
            )
            xx += w
    rect(36, y + (len(rows) + 1) * 23, 568, 0.8, grid)


def fig(num, y):
    (src,) = P.glob(f"{num:02d}_*.pdf")
    figures.append((len(toc) - 1, src, fitz.Rect(22, y, 618, y + 291.4)))


def double(phase, name, lead, top, bottom, headline, interpretation):
    start(phase, name)
    assert para(102, lead, size=10, leading=14) < 149, name
    fig(top, 144)
    rect(36, 442, 568, 0.8, grid)
    fig(bottom, 451)
    callout(759, headline, interpretation, 96)


def sub(y, title):
    text(36, y, title, 13, navy, "B", maximum=568)


r = pd.read_csv(T / "31_ranges.csv")
q = r.query("task=='Seven species'").set_index(["weight", "metric", "method"])
a = q.loc[("unit", "f1", "refit")]
b = q.loc[("unit", "f1", "frozen")]
h = q.loc[("call", "f1", "refit")]
m = pd.read_csv(T / "32_ranges.csv").set_index(["design", "subset", "policy", "metric"])
v = m.loc[("without", "full", "strict", "f1")]
u = m.loc[("without", "full", "strict-file", "f1")]
p = m.loc[("difference", "present", "strict", "f1")]
e = pd.read_csv(T / "31_aggregate.csv").query("metric=='f1' and weight=='unit'").iloc[0]


def span(z, k=100, sign=True):
    if sign:
        return f"{k * z.lo:+.2f} to {k * z.hi:+.2f}"
    return f"{k * z.lo:.2f} to {k * z.hi:.2f}"


start("Phases 31–32   /   Findings", "Can we evaluate isolation without one goat?")
para(
    110,
    "Yes, if the folds are rebuilt. Nine goats still provide both isolation and frustration calls. The resulting test reveals how often the classifier misses isolation and how strongly the answer depends on which animals enter training.",
    size=11.1,
    leading=17,
)
callout(
    181,
    "The former evaluation depended on goat 99030 by construction.",
    "In three training sets, every isolation call came from the same goat. Without that goat the former design could never finish. Rebuilding the folds recovered all 91 previously unusable samples. The redesign lets us measure performance on those animals.",
    101,
)
sub(320, "The same 69 calls from nine goats, without 99030 in training")
table(
    339,
    ["How the model was chosen", "Macro F1", "Isolation recall", "Brier loss"],
    [
        ["Validation by goat", "57.57%", "36.64%", "0.490"],
        ["Validation by file", "60.46%", "55.08%", "0.495"],
        ["Fixed logistic regression", "62.62%", "60.49%", "0.421"],
        ["Constant probability of 0.5", "40.74%", "0%", "0.500"],
    ],
    [229, 95, 135, 109],
)
para(
    481,
    "Each test goat had equal total weight. Isolation recall is the weighted fraction of isolation calls correctly identified. For Brier loss, a lower value means better probability predictions. The model selected by whole goats missed every isolation call from four animals.",
)
sub(555, "Do stricter model choices improve prediction across species?")
para(
    579,
    f"In a separate task, 2,592 measured calls from 167 animals in seven species have protocol-assigned valence labels. The original change in animal-weighted macro F1 was {a.observed * 100:+.2f} points. After full retraining the middle 95% of the 141 complete animal draws ran from {span(a)} points. The data do not establish a consistent advantage.",
)
callout(
    690,
    "How far these results travel",
    "Both experiments reuse the UK goats. They answer different questions and cannot replicate each other independently. The strongest conclusion concerns how to evaluate small, unevenly sampled recording archives. Performance on an independent farm has yet to be measured.",
    112,
)
text(
    36,
    836,
    "14 vector figures    /    Measured calls only    /    Inputs pinned to Git revision a7d8f576",
    9.3,
    teal,
    "B",
)

double(
    "31   /   Data and feasibility",
    "How many animals support the comparison?",
    "A full draw includes seven species and three existing partitions per species. We held the partitions fixed and varied which recorded animals contributed to training and evaluation. The same animals entered both model selection rules.",
    1,
    2,
    "The exact chance of a complete comparison was 56.06%.",
    "We counted which combinations of observed animal IDs satisfy the label and fold rules. Przewalski’s horse had the lowest support. Only four of its 15 animals had both labels. Over the 256 attempted draws, 141 supported all 21 comparisons. These counts measure feasibility alone.",
)

double(
    "31   /   Paired uncertainty",
    "What changes when we fit the models again?",
    "For each supported draw we first reweighted existing predictions. We then repeated scaling, feature selection, training, cutoff selection and final prediction. Each test animal stayed outside its own model’s training set.",
    3,
    4,
    "Both methods use the same 141 complete resamples.",
    f"Averaged equally across species, the frozen 95% range was {span(b)} macro F1 points. Full retraining gave {span(a)} points. The ranges describe sensitivity to resampling these animals. The seven species, fold assignments and recording conditions remain fixed.",
)

double(
    "31   /   Weighting and coverage",
    "How much do unequal call counts matter?",
    "Each animal can receive one total vote, or each call can receive one vote. Both calculations use exactly the same test predictions. We also removed one species at a time from the average to assess its influence.",
    5,
    6,
    "The direction of the observed gap depends on the evaluation weights.",
    f"The original change shifted from {a.observed * 100:+.2f} points with equal animals to {h.observed * 100:+.2f} with equal calls. Of 5,376 attempted comparisons, 198 lacked support. Across all attempts the arithmetic limits on a hypothetical completed mean were {e.mean_lower * 100:+.2f} to {e.mean_upper * 100:+.2f} points. No failed fit received a score.",
)

double(
    "32   /   The original failure",
    "One goat supplied an entire training class",
    "Ten UK goats had calls in both contexts. Goat 99030 supplied 146 of 166 isolation calls. In one fixed split, three inner training sets lost every isolation example when 99030 was unavailable.",
    7,
    8,
    "Every possible donor-absent draw fails in the old design.",
    "An exact count over the observed identities proves the dependency. Under the redesign, any three distinct paired goats are enough to run the nested procedure. After excluding all appearances of 99030, the exact feasibility probability is 99.9794% under the original sampling rule.",
)

double(
    "32   /   Observed test goats",
    "Training is possible. Isolation is often missed.",
    "We held one goat out at a time and repeated validation inside the remaining training set. For the file comparator, the inner splits preserved class counts. Both policies were tested on unfamiliar goats.",
    9,
    10,
    "Without 99030, the whole-goat selector found 9 of 20 isolation calls.",
    "The file selector found 11 and fixed logistic regression found 15. Those counts give every call equal weight. Giving every goat equal total weight changes the respective recall estimates to 36.64%, 55.08% and 60.49%. Four goats had only one isolation call each.",
)

double(
    "32   /   Paired comparisons",
    "What happened to the recovered draws?",
    "First compare both validation designs on the 165 draws the earlier design could evaluate. Display the 91 recovered draws separately. Then match recipients within the 167 draws containing goat 99030.",
    11,
    12,
    "The role of training composition remains uncertain.",
    f"On the nine original recipients, providing 99030 during training raised macro F1 by 4.66 points for the whole-goat selector. Across 167 matched refits the central 95% spanned {span(p)} points. Adding the donor changes call counts, weights and the inner folds together.",
)

double(
    "32   /   Sensitivity to individual animals",
    "How stable is the nine-goat estimate?",
    "We removed each of the nine recipients in turn and repeated model development. Separately, we replayed the original animal draws after deleting every appearance of 99030 and rebuilding all the folds.",
    13,
    14,
    "A feasible evaluation can still have low precision.",
    f"The whole-goat selector scored 57.57% macro F1 on the original nine animals. Its central 95% range was {span(v, sign=False)}%. The paired difference from file selection spanned {span(u)} points. These repeated fits do not increase the number of independent animals.",
)

start("Interpretation   /   Statistical evidence", "How to read the uncertainty")
para(
    108,
    "A positive F1 difference favours choosing a model on validation animals. A negative Brier difference favours that rule. A range is the middle 95% of eligible draws, using the original estimated score separately from the resampled median.",
)
sub(181, "Seven fixed species, matched resamples")
rows = []
for label, weight, met, method in [
    ("Animal F1 · frozen", "unit", "f1", "frozen"),
    ("Animal F1 · full refit", "unit", "f1", "refit"),
    ("Call F1 · full refit", "call", "f1", "refit"),
    ("Animal minus call F1", "unit_minus_call", "f1", "refit"),
    ("Animal Brier loss", "unit", "brier", "refit"),
    ("Call Brier loss", "call", "brier", "refit"),
]:
    z = q.loc[(weight, met, method)]
    digits = 2 if met == "f1" else 4
    scale = 100 if met == "f1" else 1
    rows.append(
        [
            label,
            *[
                f"{x * scale:+.{digits}f}"
                for x in [z.observed, z["median"], z.lo, z.hi]
            ],
        ]
    )
table(
    198,
    ["Strict minus file", "Observed", "Median", "2.5%", "97.5%"],
    rows,
    [203, 94, 91, 90, 90],
)
para(
    390,
    "F1 differences are in percentage points. Brier values sum both class errors. All rows except the first include full retraining. The primary pooled analysis retains exactly 141 draws. About four draws determine each 2.5% tail.",
)
sub(466, "Why the failed fits stay in the report")
para(
    492,
    f"Every species keeps its own complete draws for the species-level summaries. Equally averaging those seven refit means yielded {e.supported_means * 100:+.2f} points. This uses more information than requiring that the same draw index works across all seven. It still conditions on being able to fit.",
)
para(
    563,
    "For a conservative sensitivity check, each failed cell could contribute at most one macro F1 unit in either direction. The arithmetic limits on page 4 retain every available cell. A model with no training support has no observed score. The limits are neither imputed scores nor confidence limits.",
)
callout(
    667,
    "The analyses remain exploratory",
    "The resampling unit is the reported animal. Tests, folds, decisions and call pairs are dependent. The figures show descriptive instability. They cannot establish a universal ordering of the classifiers, equivalence, an independently measured emotion or performance on future farms.",
    115,
)
link(
    36,
    826,
    "Detailed scores, support calculations and draw records",
    root + "/tree/main/refits/tables",
)

start("Reproduction and limits", "How to check this release")
para(
    107,
    "The analysis starts from the screened measurements and recorded labels of the earlier study. We verified all seven inputs against the published files. No new recordings were downloaded, relabelled or synthesized. No observations were imputed.",
)
sub(178, "From a clean checkout with Python 3.12")
rect(36, 194, 568, 108, soft)
for j, s in enumerate(
    [
        "python -m pip install -r refits/requirements.txt",
        "python refits/run.py",
        "python refits/run.py --refit --jobs 4",
    ]
):
    text(49, 219 + j * 31, s, 10.3, navy, "B")
para(
    328,
    "The first analysis command checks the released files, model outputs and report. The last command regenerates the results in place. The optional --reference flag uses the original scikit-learn estimator wrappers throughout. Install dependencies once. The analyses then run offline.",
)
callout(
    402,
    "Before drawing a biological conclusion",
    "The UK study has ten paired goats at one source. Valence is assigned by recording context. A verified background-only control and an independent farm with matched labels and reliable caller IDs are still needed to evaluate robustness beyond these recordings.",
    104,
)
sub(545, "Methods and original sources")
for j, (lab, path) in enumerate(
    [
        (
            "Study guide, decisions and reproducibility instructions",
            root + "/tree/main/refits",
        ),
        (
            "Phase 31 · Full retraining in seven species",
            root + "/blob/main/refits/docs/phase31.md",
        ),
        (
            "Exact support under fixed and rebuilt folds",
            root + "/blob/main/refits/docs/support.md",
        ),
        (
            "Phase 32 · Reconstructed UK evaluation",
            root + "/blob/main/refits/docs/phase32.md",
        ),
        (
            "Inputs at revision a7d8f576",
            root + "/tree/a7d8f57675cb0e8ae9ba2b2dc03a74805a79e9d5",
        ),
        (
            "Lefèvre, Sypherd and Briefer · Ungulate vocalization data (2025)",
            "https://doi.org/10.5281/zenodo.14636641",
        ),
        (
            "Prepared OpenFARM release · recorded ungulate calls",
            "https://huggingface.co/datasets/oliveirabruno01/openfarm-ungulate-valence/tree/9fd70b71c9f2bfa5058b9480f587f365bfd82851",
        ),
        (
            "Briefer, Tettamanti and McElligott · Goat recording study (2015)",
            "https://doi.org/10.1016/j.anbehav.2014.11.002",
        ),
    ]
):
    link(36, 573 + 36 * j, lab, path)
    rect(36, 583 + 36 * j, 568, 0.6, grid)
c.save()
assert len(toc) == 10 and len(figures) == 14 and len({p for _, p, _ in figures}) == 14
doc = fitz.open(stream=buf.getvalue(), filetype="pdf")
for j, src, box in figures:
    with fitz.open(src) as layer:
        doc[j].show_pdf_page(box, layer, 0)
doc.set_toc(toc)
doc.save(dest, garbage=4, deflate=True, no_new_id=True)
doc.close()
print(dest)
