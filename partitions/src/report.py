"""Assemble the phases 33–35 report with all 14 vector figures. Run from the project root."""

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

P = Path("partitions/figures")
T = Path("partitions/tables")
root = "https://github.com/SLRICHRIS/goat-vocalization-audit"
dest = Path("partitions/Goat_Vocalization_Phases_33_35.pdf")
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
c.setTitle("Goat vocalizations | When does validation depend on one animal?")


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
    text(604, 31, "23 DEC 2026", 8.7, muted, "B", "right")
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


agg = "Seven species"
horse = "Przewalski's horse"
b = pd.read_csv(T / "35_benchmark.csv").set_index(["task", "rule"])
s = (
    pd.read_csv(T / "35_performance.csv")
    .query("metric=='f1' and weight=='unit'")
    .set_index(["task", "rule"])
)


def support(task, rule):
    return b.loc[(task, rule), "nested"]


def f1(task, rule):
    return s.loc[(task, rule), "observed"]


def gap(task, rule):
    return s.loc[(task, rule), "optimized_minus_rule"]


v = pd.read_csv(T / "33_summary.csv").set_index(["policy", "metric"])
assert round(v.loc[("paired", "zero_absent"), "analytic"] * 100, 2) == 48.19
assert round((support(agg, "Optimized") - support(agg, "GroupKFold")) * 100, 2) == 1.10
assert round(gap(horse, "GroupKFold") * 100, 2) == -5.00
start("Phases 33–35   /   Findings", "When does validation depend on one animal?")
para(
    110,
    "A comparison of two model-selection procedures on UK goat calls failed whenever one goat was missing from any of three earlier layouts. We asked how often the choice of folds creates this dependence, whether it recurs in other species and what an alternative design changes.",
    size=11,
    leading=17,
    color=navy,
)
rect(36, 183, 568, 100, soft)
for i, (val, k, q) in enumerate(
    [
        ("48.19%", "UK layouts", "depend on goat 99030"),
        ("7 / 512", "Przewalski’s horse layouts", "depend on one animal"),
        ("+1.10 pp", "Nested feasibility", "versus GroupKFold"),
    ]
):
    x = 49 + i * 188
    text(x, 222, val, 22, teal, "B")
    text(x, 246, k, 9.8, navy, "B")
    text(x, 263, q, 9.4, muted)
sub(318, "Does greater feasibility translate into better predictions?")
para(
    342,
    "The table compares the optimized three-fold rule with GroupKFold. Feasibility means every required training set retains both labels on a resample. Macro F1 measures prediction on held-out animals in the observed panel. Changes are in percentage points (pp).",
)
tasks = [agg, horse, "UK paired", "UK nine"]
table(
    407,
    ["Task", "Feasibility", "Change", "Macro F1", "Change"],
    [
        [
            title,
            f"{support(t, 'Optimized'):.2%}",
            f"{100 * (support(t, 'Optimized') - support(t, 'GroupKFold')):+.2f}",
            f"{f1(t, 'Optimized'):.2%}",
            f"{100 * gap(t, 'GroupKFold'):+.2f}",
        ]
        for t, title in zip(
            tasks,
            [
                "Seven species, mean",
                "Przewalski’s horse",
                "UK, ten goats",
                "UK, nine goats",
            ],
        )
    ],
    [171, 103, 88, 108, 98],
)
para(
    549,
    "The mean F1 difference was +0.25 points. The middle 95% of 2,048 paired animal reweightings ran from −1.65 to +1.94 points with predictions fixed. Against the balance-only rule, mean F1 fell by 1.38 points. There is no consistent predictive advantage.",
    size=10.2,
)
sub(627, "Scope of the evidence")
para(
    651,
    "We analyzed 2,592 screened calls from 167 animals in seven species. The two smaller UK panels overlap with the goat valence sample. The Italian archive lacks verified animal IDs and cannot support these tests. Reassigning real calls and resampling real IDs adds no animals, recordings or labels.",
)
callout(
    749,
    "How to read this report",
    "Pages 2–4 examine when the original comparison breaks down. Pages 5–6 measure feasibility under alternative whole-animal rules. Pages 7–8 compare prediction. The last two pages describe independent checks, reproducibility and prior work.",
    99,
)
double(
    "33   /   UK context",
    "The same calls can support different conclusions",
    "Goat 99030 supplied 163 of the 232 recordings. With the original folds fixed, no resample omitting that goat allowed both selectors to run on any of the three published layouts. We integrated over the original allocation rule to see how often this happens.",
    1,
    2,
    "What the 48.19% result means",
    "We averaged over 6,300 outer groupings and the allowed inner animal and file shuffles. In 48.19% of layouts every subset without goat 99030 fails. In 26.82% some smaller subset works, and in 24.99% all nine work together. These percentages describe layouts for the recorded goats.",
)
double(
    "33   /   Sampling conditions",
    "What changes when only whole goats are used?",
    "Keep each original outer assignment and grouped inner split. Dropping the additional file-based requirement can only increase feasibility. All nine remaining animals together support whole-goat selection in every layout. Draws with replacement can still remove other essential contributors.",
    3,
    4,
    "A check on the exact calculation",
    "Of 4,096 new layouts, 1,934 had no feasible sample without goat 99030. The 95% Wilson range of 45.69–48.75% describes the precision of sampling layouts. The exact value is primary. Separate direct checks covered every nonempty subset of the ten IDs for each new layout.",
)
double(
    "34   /   Seven valence tasks",
    "A missed animal can affect several procedures",
    "Each outer test holds out entire animals. Inside each development set, we compare an animal-level split with a file-based split that matches its class counts. All 21 original species layouts survived every single deletion. New layouts revealed failures.",
    5,
    6,
    "When each procedure is possible on a different sample",
    "On layout 3440110, each procedure had some feasible draws without horse 99044. No single draw worked for both. All 18 single-deletion failures were examined by direct enumeration. A count bound protects 130 of 167 IDs against a single deletion for every admissible original layout. The other 37 remain unresolved by that bound.",
)
double(
    "35   /   Matched validation",
    "How often can a complete analysis run?",
    "The outer animal tests are identical across rules within a task. Each inner rule selects among the same four classifiers and three cutoffs. We count whether all training sets retain both labels on a common animal draw. The seven-species mean gives each species the same weight.",
    7,
    8,
    "A stronger test than balancing counts alone",
    "With a matching three-fold budget, optimized inner feasibility exceeded balance alone in 57 of 84 panels and tied in 27. The mean nested gain over balance was 1.10 points. Przewalski’s horse accounted for 81.0% of the summed gain. Removing that species reduces the mean gain to 0.24 points.",
)
double(
    "35   /   Design limits",
    "What can three folds achieve?",
    "Each animal contributes the first label, the second or both. Enumerating those allocations gives an exact optimum for local feasibility under fixed constraints. Exchanging animals of the same type can improve call balance without altering that local probability.",
    9,
    10,
    "A useful upper bound with a different fit budget",
    "With unrestricted fold counts, each label needs at least three active contributors. Holding out one animal at both levels attains that bound. For Przewalski’s horses the resulting ceiling is 99.7356%. Holding out one animal only inside the fixed outer tests reaches 96.9702%. The ceiling is a post-plan diagnostic.",
)
double(
    "35   /   Prediction",
    "Does any rule consistently improve prediction?",
    "Animal-weighted scores pool calls across held-out folds, so each animal receives equal total weight. F1 rewards classification and the two-class Brier score measures probability error. We compare each method with the optimized allocation under the same animal reweightings.",
    11,
    12,
    "The simple fixed model remains competitive",
    "Fixed logistic regression at a cutoff of 0.50 scored 61.93% macro F1 versus 60.29% for optimized selection. Their difference ranged from −4.18 to +0.81 points under paired reweighting. The fixed model uses no inner selection, so it has no comparable inner feasibility score.",
)
double(
    "35   /   Variation by task",
    "Where does the average hide a loss?",
    "For Przewalski’s horse, nested feasibility rose by 5.46 points against GroupKFold, but macro F1 fell by 5.00 points. For the nine UK goats the corresponding changes were +1.55 and −5.30 points. The UK comparison rebuilds all folds after the exclusion.",
    13,
    14,
    "Why prediction can differ when feasibility ties",
    "Every animal in either UK panel contributes both labels. With balanced animal counts, every admissible three-fold allocation has the same local feasibility. The identity of the animals in each fold still changes model selection. The nine-goat analysis uses different outer tests from Phase 32, which held out one goat at a time.",
)
start("Methods   /   Verification", "What was counted and independently checked?")
sub(116, "01   Estimate the probability that training is possible")
para(
    140,
    "For n recorded animals, draw n IDs uniformly with replacement. Keep all copies of each animal in its assigned fold. Every label must appear in at least two occupied inner folds. Otherwise holding out its only occupied fold leaves no training example of that label. A single-class test can contribute to a pooled score. Empty outer tests are skipped.",
)
para(
    218,
    "We count successful ordered samples and divide by n raised to the nth power. The nested analysis uses a single draw across every outer fold. Multiplying local probabilities would incorrectly assume independence. An exact count describes class availability under this rule, with no guarantee of numerical convergence or reliable prediction.",
)
sub(309, "02   Compare equal budgets and document exceptions")
para(
    333,
    "Optimize three inner folds with animal counts differing by at most one and both labels in each original validation fold. Maximize success, then maximize the worst success conditional on one named animal being absent. The second objective broke none of the 12 ties. The last step, balancing call counts by swaps, is heuristic. Neither the outer allocation nor predictive accuracy is optimized.",
)
para(
    428,
    "GroupKFold and StratifiedGroupKFold can return unequal numbers of animals per fold. Each beat the local optimizer on three species panels outside its size constraints. Inner leave-one-out had higher local feasibility in all 84 species panels, at an average 17.9 validation fits per candidate versus three.",
)
sub(513, "03   Rebuild counts and prediction scores")
table(
    537,
    ["Independent calculation", "Coverage"],
    [
        ["UK split sensitivity", "4,096 layouts × 1,023 nonempty ID subsets"],
        ["Cross-species exclusions", "540,654 subsets across 18 flagged deletions"],
        ["Constrained allocation", "3,453 patterns across 108 development panels"],
        ["Full nested feasibility", "216 designs, including 72 enumerated directly"],
        ["Held-out predictions", "78,111 rows and 486 pooled score pairs"],
        ["Standard estimator rerun", "All seven core benchmark files byte-identical"],
    ],
    [259, 309],
)
callout(
    733,
    "How to interpret the uncertainty",
    "Animal reweighting keeps fitted predictions fixed and uses the same draws for each method within a panel. Partition variation, model fitting and archive selection are separate sources of uncertainty. The ranges on page 7 are exploratory, with no simultaneous coverage claim. Repeated folds do not add independent animals.",
    114,
)
start("Interpretation   /   Sources", "What the evidence supports")
sub(116, "Use feasibility as a check before model selection")
para(
    140,
    "Count the animals contributing each class. Specify the intended sampling rule, the number of folds and how failed draws will be handled. Quantify the chance of training every required model. Report that probability alongside the performance on unseen animals. If the cost permits, evaluate smaller holdouts as a separate design.",
)
sub(229, "Relation to existing work")
para(
    253,
    "Earlier bioacoustics work optimized sequence overlap and balance. Group-aware splitters already preserve subjects or balance labels, and DataSAIL minimizes similarity leakage. The narrower contribution tested here is an exact class-availability objective for whole-animal resampling with three constrained folds, together with its empirical limitations. Priority has not been established.",
)
callout(
    352,
    "What remains untested",
    "The same recordings cannot establish performance on a new farm. No verified background-only labels or independent third archive with aligned contexts and IDs were added. Protocol labels do not measure welfare directly. These analyses cannot demonstrate a universal isolation signal or identify the cause of an individual call.",
    105,
)
sub(496, "Reproduce the analysis and inspect the evidence")
para(
    520,
    "Use Python 3.12 and the pinned dependencies. Run python partitions/run.py to verify the release. Add --refit --reference to rebuild with public estimators. The links below open the project, source data and relevant prior work.",
    size=9.7,
)
for j, (lab, path) in enumerate(
    [
        (
            "Phases 33–35  /  Decision records, methods, 23 tables and scripts",
            root + "/tree/main/partitions",
        ),
        (
            "Independent numerical checks and reproducibility instructions",
            root + "/tree/main/partitions/tests",
        ),
        (
            "Lefèvre, Sypherd and Briefer  /  Seven-species data and study (2025)",
            "https://doi.org/10.1016/j.isci.2025.111834",
        ),
        (
            "OpenFARM  /  Prepared data revision used in this project",
            "https://huggingface.co/datasets/oliveirabruno01/openfarm-ungulate-valence/tree/9fd70b71c9f2bfa5058b9480f587f365bfd82851",
        ),
        (
            "Briefer, Tettamanti and McElligott  /  Goat recording study (2015)",
            "https://doi.org/10.1016/j.anbehav.2014.11.002",
        ),
        (
            "Arnaud et al.  /  Bonobo vocalization splits and sequence overlap (2023)",
            "https://doi.org/10.1371/journal.pcbi.1010325",
        ),
        (
            "Joeres et al.  /  DataSAIL (2025)",
            "https://doi.org/10.1038/s41467-025-58606-8",
        ),
        (
            "Grouped cross-validation, prior methods and novelty limits",
            root + "/blob/main/partitions/docs/prior_work.md",
        ),
    ]
):
    link(36, 590 + 34 * j, lab, path)
    rect(36, 600 + 34 * j, 568, 0.6, grid)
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
