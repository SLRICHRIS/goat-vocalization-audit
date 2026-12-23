"""Assemble the phases 38 and 40 report with all 18 vector figures. Run from the project root."""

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

P = Path("generalization/figures")
T = Path("generalization/tables")
root = "https://github.com/SLRICHRIS/goat-vocalization-audit"
dest = Path("generalization/Goat_Vocalization_Phases_38_40.pdf")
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
c.setTitle("Goat vocalizations | What survives full retraining?")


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
        f"EXPLORATORY ANALYSIS      {len(toc):02d}   /   13",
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


def read(key):
    return pd.read_csv(T / (key + ".csv"))


agg = "Seven species"
g = "GroupKFold"
opt = "Optimized"
ex = read("38_exact").set_index(["task", "mode", "rule"])
out = read("38_outcomes").set_index(["task", "mode", "rule"])
delta = read("38_contrasts").set_index(["task", "mode", "rule", "metric"])


def gap(mode, r=g, t=agg, m="unit_f1"):
    return delta.loc[t, mode, r, m]


def n(mode, r=opt, t=agg):
    return int(out.loc[(t, mode, r), "successful"])


def signed(x):
    return f"{x * 100:+.2f}".replace("-", "−")


def span(d, base=""):
    return signed(d[base + "lo"]) + " to " + signed(d[base + "hi"])


a = gap("rebuild")
b = gap("preserve")
assert a.lo < 0 < a.hi and b.lo < 0 < b.hi
assert round(ex.loc[agg, "rebuild", opt].rate * 100, 2) == 72.99
assert round(ex.loc[agg, "preserve", opt].rate * 100, 2) == 87.98
assert len(list(T.glob("*.csv*"))) == 31
start("Phases 38 and 40   /   Findings", "What survives full retraining?")
para(
    108,
    "A validation design can keep training classes available on the original folds and still be hard to rebuild when animals are missing. We tested both situations on recorded calls and extended the probability calculation to multiple contexts and a hierarchy of species and animals.",
    size=11,
    leading=17,
    color=navy,
)
rect(36, 180, 568, 100, soft)
for i, (val, k, q) in enumerate(
    [
        ("72.99%", "Fresh inner assignments", "All seven tasks feasible"),
        ("87.98%", "Preserved assignments", "All seven tasks feasible"),
        (f"{int(a.matched)} / 256", "Matched refits", "Fresh design vs GroupKFold"),
    ]
):
    x = 49 + i * 188
    text(x, 217, val, 21, teal, "B")
    text(x, 243, k, 9.6, navy, "B")
    text(x, 261, q, 9.0, muted)
sub(318, "Training can succeed without a clear improvement in prediction")
para(
    344,
    "The first two numbers are exact probabilities under one scheduled outer layout per animal draw. The table gives actual counts from 256 draws and paired differences in animal-weighted macro F1, in percentage points. Each of the seven species contributes equally.",
)
table(
    409,
    ["Inner design", "Optimized", "GroupKFold", "Both", "Median Δ", "Central 95%"],
    [
        [name, n(m), n(m, g), int(d.matched), signed(d["median"]), span(d)]
        for m, name, d in [("rebuild", "Rebuild", a), ("preserve", "Preserve", b)]
    ],
    [107, 78, 92, 55, 83, 153],
)
para(
    507,
    "A paired difference requires both methods to complete every species. Both ranges span zero. They describe sensitivity to the recorded animals and the chosen layouts. They do not measure the chance that a future farm will achieve a given score.",
)
sub(591, "More classes and a second grouping level")
para(
    616,
    "Three UK contexts gave 99.9922% training-class availability with the exact three-fold optimizer. The allocation still placed 153 of 184 isolation calls in one validation fold. For eight Italian contexts even the standard GroupKFold class-loss risk was about 2.07 × 10⁻¹⁴. In a separate analysis, coordinating inner species pairs raised feasibility from 95.93% to 98.14%.",
)
callout(
    740,
    "Scope and data",
    "The seven valence tasks contain 2,592 screened calls from 167 animals. The overlapping UK panels are kept separate. Italy contributes 4,147 recordings grouped by source proxies. No new recordings or labels were generated. All probabilities refer to stated resampling rules on these archives.",
    110,
)
double(
    "38   /   Class availability",
    "Rebuilding and preserving answer different questions",
    "Within a draw, every method receives the same held-out animals. Rebuilding a constrained assignment needs three distinct contributors per class in each development panel. Preserving an assignment only requires the training sets that are used to retain both labels.",
    1,
    2,
    "Why a design optimized for feasibility can fail to rebuild",
    "The optimizer protects a given assignment against future omissions. After an omission, constructing three new validation folds with every class present is a stronger demand. The exact check was added after observing early failures. Its percentages concern one scheduled layout per draw.",
)
double(
    "38   /   Matched comparisons",
    "Which draws contribute to each comparison?",
    "Failures are part of the result. The upper plot shows which resamples allow both rules to complete all seven tasks. The lower plot uses the successful individual fits to ask how often refitting changes either the selected classifier or its probability cutoff.",
    3,
    4,
    "Keep the common denominator visible",
    f"After rebuilding, {int(a.matched)} draws supported the optimized rule and GroupKFold together. Requiring all nine rules left {int(out.loc[(agg, 'rebuild', opt), 'all_rules'])}. Preserving the same mappings yielded {int(b.matched)} paired draws and {int(out.loc[(agg, 'preserve', opt), 'all_rules'])} complete comparisons. Each comparison describes the animals in its own surviving draws.",
)
double(
    "38   /   Prediction",
    "No consistent advantage over GroupKFold",
    "Each outer development set refits scaling, feature ranking, four candidate models and cutoff selection. The same test calls are used within a comparison. Higher F1 is better. Lower two-class Brier loss is better. A difference is always optimized minus comparator.",
    5,
    6,
    "The fixed reference still learns from the new training animals",
    "Fixed logistic uses a predetermined 14-feature model and 0.50 cutoff. We refit it on every eligible training panel. Its performance is a check on whether selecting among more models helps. A line spanning zero cannot establish that two methods are equivalent.",
)
double(
    "38   /   Uncertainty",
    "Changing the training animals changes the answer",
    "Fixed predictions are reweighted using exactly the same animals and multiplicities as the refitted comparison. This isolates the effect of fitting again and, in the rebuilt arm, also reassigning the validation animals. The second plot separates the seven species.",
    7,
    8,
    "The primary comparison",
    f"Against GroupKFold, the central 95% range was {span(a, 'frozen_')} points with the original predictions on the same eligible draws. Rebuilding and fully refitting gave {span(a)} points. Each draw uses one of three outer layouts. These ranges include layout variability and are conditional on feasibility.",
)
u = gap("rebuild", g, "UK paired")
v = gap("rebuild", g, "UK nine")
double(
    "38   /   UK context",
    "What happens without goat 99030?",
    "Goat 99030 contributed 146 of 166 isolation calls in the paired UK analysis. We separately examine ten draws from ten goats, the subset of those draws omitting this animal, and a panel of nine goats with all folds rebuilt after removing it.",
    9,
    10,
    "A question of composition",
    f"The rebuilt optimized-minus-GroupKFold F1 difference had a central range of {span(u)} points on the ten-goat panel and {span(v)} points on the nine-goat panel. The two panels share animals. The change combines donor removal, resampling and new test layouts.",
)
double(
    "40   /   Multiclass validation",
    "Three contexts in the UK recordings",
    "Adding food anticipation expands the screened panel to 357 calls from 19 goats. For this single validation design we count exactly how often all three training labels survive resampling. No acoustic model is fitted in Phase 40.",
    11,
    12,
    "A small gain at an already high baseline",
    "The search covered 46,551,648 eligible labeled assignments using 4,519 distinct incidence patterns. Only 420 assignments achieved the optimum. An eligible shuffle averages 99.9773% feasibility, versus 99.9922% for the optimum. Every admissible balanced design ties for the eight goats contributing all three contexts.",
)
double(
    "40   /   Italian source groups",
    "Eight contexts approach the feasibility ceiling",
    "The Italian archive has 849 linked recording groups. One group spans two labels. We keep it together and count successful ordered group draws using exact integers. A second calculation conditions on whether the mixed group appears.",
    13,
    14,
    "A mathematical optimum with almost no practical gain",
    "The certified three-fold allocation has 283 groups per fold. Its failure probability is about 5.71 × 10⁻¹⁵. The original five-fold design has even lower risk and uses a larger training fraction. The source groups do not establish independent animal or farm identities.",
)
double(
    "40   /   Species and animals",
    "Which species remain in a complete evaluation?",
    "Each species first has its own model. We require all three preserved layouts on the same sampled animals, then ask how the result changes if species themselves are resampled. Repeated IDs always remain together. Only represented species require a fit in the second experiment.",
    15,
    16,
    "Three denominators for an optimized assignment",
    "Mean feasibility is 98.24% per species and layout. Requiring all seven species on one scheduled layout gives 87.98%. Requiring every species and every layout gives 74.30%. Requiring GroupKFold as well on the same draws gives 53.12%. A mean can conceal many incomplete comparisons.",
)
double(
    "40   /   Whole-species holdouts",
    "Coordinating validation pairs across species",
    "Now consider one pooled valence analysis with a different whole species withheld at each outer test. For the remaining six species, three validation pairs must be chosen. Coordination reuses seven distinct excluded triples across all outer tests.",
    17,
    18,
    "The improvement is explained by the sampling structure",
    "The planned paired design gives 98.14% feasibility versus 95.93% with independent pairings. Almost the same gain occurs when every represented species retains every animal. Inner leave-one-species-out reaches 99.68% using twice as many fits. These values concern label availability, with no test of unseen-species accuracy.",
)
start("38   /   Numerical detail", "What do the matched differences show?")
para(
    108,
    "Each row compares the optimized selection rule with one comparator. Animal-weighted F1 differences are in percentage points. The observed difference uses the three original layouts. Each resampled difference uses one scheduled layout. The numbers of successful draws vary.",
    size=10.2,
)
rules = [
    g,
    "StratifiedGroupKFold",
    "Balance",
    "Types",
    "Shuffled",
    "Repeated",
    "LeaveOneOut",
    "Fixed logistic",
]
labels = [
    "GroupKFold",
    "StratifiedGroupKFold",
    "Balance only",
    "Types only",
    "Shuffled",
    "Five repeats",
    "Leave one out",
    "Fixed logistic",
]
for m, title, y in [
    ("rebuild", "Rebuilt validation folds", 193),
    ("preserve", "Preserved validation folds", 460),
]:
    sub(y, title)
    rows = []
    for rule, label in zip(rules, labels):
        r = gap(m, rule)
        rows.append(
            [
                label,
                int(r.matched),
                signed(r.observed_gap),
                signed(r["median"]),
                span(r),
            ]
        )
    table(
        y + 17,
        ["Comparator", "Draws", "Observed", "Median", "Central 95%"],
        rows,
        [175, 72, 85, 81, 155],
    )
callout(
    732,
    "Sensitivity checks remain available",
    "The numerical release includes equal-call weights, Brier loss, sign counts, fixed predictions, samples in common across all methods and the separate UK donor conditions. We show central ranges only with at least 100 matched draws. The study makes no simultaneous inference or equivalence claim.",
    107,
)
start("Methods   /   Mathematical checks", "How the counts were verified")
for y, title, msg in [
    (
        121,
        "01   Rebuilding from animal counts",
        "The post-plan count checks the minimum number of distinct carriers remaining after each possible outer holdout. It enumerates active-ID subsets by type and size, then counts the ordered draws covering each subset. It reproduces the original inner leave-one-out numerators across all 27 task-layout combinations and checks the observed statuses of all rules with a carrier criterion.",
    ),
    (
        259,
        "02   Multiple labels",
        "Each label must occur in at least two active folds. Inclusion–exclusion combines the events that all its carriers lie in one fold, including the possibility of no contributors. Shared IDs are kept intact. An independent enumeration checked all 5,941 UK patterns across three panels plus 6,293,480 design and subset combinations. Binary calculations agree with Phase 35.",
    ),
    (
        399,
        "03   Italian optimum",
        "When one Italian context has unbalanced carrier counts, even its smallest relative failure penalty exceeds 20%. In a competitive design, interactions with all other failure events can account for at most 4.30 × 10⁻¹³ of that class’s failure. This permits a proof by balancing one class at a time. All four mixed-group placements were compared with integer arithmetic.",
    ),
    (
        539,
        "04   Two sampling levels",
        "The hierarchy first samples species, then animals within represented species. Repeated occurrences either redraw within-species IDs or reuse the first draw in a sensitivity analysis. For pooled validation, 15 ways to pair six species for each of seven outer tests give 170,859,375 configurations. A counting bound and enumeration of 30 seven-triple systems certify the best paired feasibility.",
    ),
]:
    sub(y, title)
    assert para(y + 24, msg) < y + 131
callout(
    720,
    "Validation of the computational pipeline",
    "The release checks the original Phase 35 selections, all fit statuses, held-out scores and trial weights. Five complete task draws were also rerun with the public scikit-learn estimators. The exact hierarchy checks reproduce all 168 single-layout results for the seven species. Mathematical feasibility cannot establish interval coverage.",
    119,
)
start("Evidence   /   Reproduction", "What these findings support")
sub(118, "Choose the sampling rule before selecting the validation design")
para(
    145,
    "An analyst estimating performance on new animals should decide whether the partitions can be retained or must be rebuilt. For the latter, check that every development set can supply each required class to each new validation fold. Report the failures and the number of paired successes alongside the scores.",
)
sub(236, "Keep the claims within the data")
para(
    261,
    "These experiments use existing calls and protocol labels. They cannot establish a universal isolation signal, a biological mechanism, performance on an independent herd, bias reduction or confidence interval coverage. Grouped cross-validation and combinatorial designs have prior uses. No publication-priority claim is made.",
)
callout(
    347,
    "Reproduce from the repository root",
    "Use the pinned dependencies with Python 3.12. Run python generalization/run.py to verify the checked-in release. Add --refit --jobs 8 to rebuild the analyses and graphics in a fresh checkout. The input manifest identifies every earlier file used. The reports link the underlying source tables and sampling specifications.",
    107,
)
sub(494, "Methods, data and code")
for j, (name, path) in enumerate(
    [
        (
            "Complete release, 31 numerical tables and 18 figures",
            root + "/tree/main/generalization",
        ),
        (
            "Phase 38  /  Full refitting, assumptions and failure definitions",
            root + "/blob/main/generalization/docs/phase38.md",
        ),
        (
            "Phase 40  /  Three-context exact assignment",
            root + "/blob/main/generalization/docs/multiclass.md",
        ),
        (
            "Phase 40  /  Eight-context proof and numerical certificate",
            root + "/blob/main/generalization/docs/italy.md",
        ),
        (
            "Phase 40  /  Species hierarchy and coordinated designs",
            root + "/blob/main/generalization/docs/hierarchy.md",
        ),
        (
            "Baseline, validation protocol and related work",
            root + "/tree/main/partitions",
        ),
        (
            "Ntalampiras et al.  /  VOCAPRA goat recordings",
            "https://doi.org/10.5281/zenodo.7530401",
        ),
        (
            "Lefèvre, Sypherd and Briefer  /  Ungulate study",
            "https://doi.org/10.1016/j.isci.2025.111834",
        ),
        (
            "OpenFARM  /  Prepared archive used here",
            "https://huggingface.co/datasets/oliveirabruno01/openfarm-ungulate-valence/tree/9fd70b71c9f2bfa5058b9480f587f365bfd82851",
        ),
        (
            "Briefer, Tettamanti and McElligott  /  Goat recording protocol",
            "https://doi.org/10.1016/j.anbehav.2014.11.002",
        ),
    ]
):
    link(36, 533 + 33 * j, name, path)
    rect(36, 543 + 33 * j, 568, 0.6, grid)
c.save()
assert len(toc) == 13 and len(figures) == 18 and len({p for _, p, _ in figures}) == 18
doc = fitz.open(stream=buf.getvalue(), filetype="pdf")
for j, src, box in figures:
    with fitz.open(src) as layer:
        doc[j].show_pdf_page(box, layer, 0)
doc.set_toc(toc)
doc.save(dest, garbage=4, deflate=True, no_new_id=True)
doc.close()
print(dest)
