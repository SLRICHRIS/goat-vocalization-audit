"""Assemble the follow-up report with all 24 vector figures. Run from the project root."""

from io import BytesIO
from pathlib import Path

import fitz
from matplotlib.font_manager import FontProperties, findfont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

P = Path("followup/figures")
T = Path("followup/tables")
root = "https://github.com/SLRICHRIS/goat-vocalization-audit"
dest = Path("followup/Goat_Vocalization_Phases_14_18.pdf")
W, H = 640, 912
navy = "#112F47"
teal = "#007565"
rust = "#A6411C"
muted = "#405d73"
grid = "#D6E5EA"
soft = "#EDF5F6"
for n, w in [("R", "normal"), ("B", "bold")]:
    pdfmetrics.registerFont(TTFont(n, findfont(FontProperties(family="DejaVu Sans", weight=w))))
buf = BytesIO()
c = Canvas(buf, pagesize=(W, H), invariant=True)
c.setTitle("Goat vocalizations | Filename order, source exposure and caller dependence")


def text(x, y, value, size=10, colour=navy, font="R", align="left", maximum=600):
    value = str(value)
    size = min(size, size * maximum / max(0.01, pdfmetrics.stringWidth(value, font, size)))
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
    text(604, 889, f"EXPLORATORY ANALYSIS      {len(toc):02d}   /   15", 8.2, muted, "B", "right")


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


start("Phases 14–18", "What can a model learn from a goat archive?")
para(
    108,
    "Two archives contain 4,508 goat recordings. Their only common context is social isolation. We examined what the filenames, recording groups and callers reveal about the labels, and tested whether acoustic scores survive changes to those sources.",
    size=11.3,
    leading=17,
)
callout(
    178,
    "The strongest result concerns the evaluation design.",
    "In Italy, a lookup using only the number in the filename classified every held-out context correctly. Even when a classifier received only acoustic measurements, keeping nearby numbers together reduced its score. The pattern is consistent with recording conditions or batches varying across the archive.",
    104,
)
sub(323, "Four results worth separating")
table(
    343,
    ["Question", "Reference", "Comparison", "Measure"],
    [
        ["Can the Italian name reveal context?", "12.77% opaque", "100% original", "Macro F1"],
        [
            "Do numeric blocks matter to audio?",
            "53.48% shuffled",
            "44.70% blocked",
            "Forest macro F1",
        ],
        ["Does a familiar source help?", "55.40% unseen", "61.99% seen", "Forest macro F1"],
        ["Is the UK result stable?", "73.45% ten goats", "59.23% nine goats", "Balanced accuracy"],
    ],
    [204, 118, 132, 114],
)
para(
    486,
    "Rows use different designs. The exposure experiment fixes the same 754 clips and switches training sources. The block experiment covers 4,142 clips. The UK sensitivity removes the most frequently recorded goat from model fitting and assessment.",
)
sub(562, "How to read this report")
for n, (topic, loc) in enumerate(
    [
        ("14    Filename and metadata shortcuts", "02–04"),
        ("14    Holding numeric ranges together", "05"),
        ("15    Matched source swaps", "06–07"),
        ("16    Forecasting score inflation across seven species", "08–09"),
        ("17    Caller-independent decisions in UK goats", "10–12"),
        ("18    Uncertainty after retraining and cross-species sensitivity", "12–14"),
        ("          Reproduction, evidence limits and sources", "15"),
    ]
):
    text(38, 591 + n * 24, topic, 10, navy, "B" if n in [0, 2, 3, 4, 5] else "R")
    text(601, 591 + n * 24, loc, 10, teal, "B", "right")
    rect(36, 599 + n * 24, 568, 0.6, grid)
para(
    781,
    "Exploratory reanalysis  •  All observations come from the supplied recordings. Resampling changes weights or assignments on those observations. No synthetic calls, imputation, augmentation or generated training labels were used.",
    size=9.8,
)
link(36, 842, "Open the full results, source code and figures", root + "/tree/main/followup")

double(
    "Phase 14   /   Metadata",
    "An archive can give away its labels",
    "We stripped all directories before reading the eight characters after “wav.” as a base-36 number. For each test clip, the closest number in training supplied its context. No audio entered this calculation.",
    1,
    2,
    "The original name and a blinded control give very different results.",
    "Prediction was correct for 837 of 837 supplied Italian test files and 4,147 of 4,147 files across linked folds. Replacing each basename with an opaque digest dropped linked macro F1 to 12.77%. The acoustic benchmarks did not receive names. The Italian and UK scores concern different classification tasks.",
)

double(
    "Phase 14   /   Dependence",
    "Removing exact matches leaves the ordering intact",
    "Italian stems often recur across the supplied split. A separate lookup based on nearby numbers works even when those stems have never appeared in training. The two mechanisms require different controls.",
    3,
    4,
    "A stricter grouping check also gave zero classification errors.",
    "Joining every shared numeric token and recording group yielded 847 components. Leaving each component out in turn still classified all Italian files correctly. In the UK binary task, numeric lookup fell from 94.31% macro F1 with random files to 22.79% with unseen callers. The paired 95% range for the drop was 30.69 to 84.07 points.",
)

double(
    "Phase 14   /   Audio-only test",
    "Does the ordering matter if the model hears only audio?",
    "For each Italian context, split ordered filename numbers into five contiguous blocks. Compare with 99 shuffles of fold assignments within identical combinations of context, file count and group count. Both classifiers receive only 14 acoustic measurements.",
    5,
    10,
    "Every matched shuffle scored higher than the contiguous split.",
    "The difference was 8.79 macro F1 points for the forest and 4.03 for logistic regression. Each one-sided conditional permutation reference gave p = 0.01, or 0.02 after Bonferroni correction across models. This exploratory comparison assumes exchangeability within the matched sets. It cannot identify why neighbouring numbers sound alike.",
)
start("Phase 14   /   Sensitivity", "The decline is concentrated in other contexts")
para(
    103,
    "One possibility is that the way we combined context blocks across folds created an unusually difficult split. We therefore varied the alignment 20 times, pairing each arrangement with a matched shuffle. The drop persisted in every comparison.",
)
fig(24, 154)
sub(486, "Where the random forest lost recall")
table(
    507,
    ["Context", "Test files", "Shuffled mean", "Blocked", "Difference"],
    [
        ["Mother–kid separation", "212", "20.23%", "4.25%", "15.98 pp"],
        ["Parturition", "529", "55.67%", "41.21%", "14.46 pp"],
        ["Heat", "1,194", "71.44%", "57.96%", "13.49 pp"],
        ["Social isolation", "146", "24.72%", "24.66%", "0.06 pp"],
    ],
    [177, 79, 111, 95, 106],
)
para(
    648,
    "The table uses the original blocked arrangement and all 99 shuffles. Across the 20 alternative alignments, the forest’s overall macro F1 deficit ranged from 6.55 to 9.53 points. Logistic regression lost 3.37 to 5.57 points. Repeated arrangements reuse these files and cannot count as independent replications.",
)
callout(
    734,
    "The isolation result limits what this experiment can show.",
    "On this eight-class task, the forest identified only 36 of the 146 isolation clips when nearby numbers stayed together. Its recall was almost unchanged by shuffling. The overall macro F1 loss does not establish a loss of isolation recall or an isolation signature shared by the two archives.",
    110,
)

double(
    "Phase 15   /   Reciprocal exposure",
    "Familiar recording groups can help a forest",
    "We paired 432 recording groups within context. One group from each pair contributed training files. Every fit used 1,789 training calls from 556 groups. The same 754 test recordings were divided into two reciprocal panels.",
    6,
    7,
    "A controlled difference within the eligible sources.",
    "Moving from no familiar groups to all familiar groups in a panel raised forest macro F1 by 6.58 points (conditional 95% interval 1.19 to 12.18). Logistic regression gained 0.82 (−2.65 to 4.27). The panels swap roles, so exactly half the groups are familiar across both panels combined. Only seven pairs cover isolation.",
)

double(
    "Phase 15   /   Local comparisons",
    "Changing just one training source at a time",
    "For each pair, we changed which side contributed to training while keeping the other 215 pairs fixed. The two sides contributed the same number of real files, and no training component shared a detected 250 ms excerpt with the original test set.",
    8,
    9,
    "Why a second statistical test matters.",
    "Across paired refits the correct-class score rose by 3.77 points for the forest and 1.86 for logistic regression. A separate test comparing different groups under one random allocation was inconclusive (adjusted p = 0.645 and 0.616). Fixed-prediction intervals on paired changes exclude the uncertainty of fitting on a new archive.",
)

double(
    "Phase 16   /   Correction experiment",
    "Can the gap be estimated before testing new animals?",
    "For each species, estimate the difference between file-split and unseen-animal performance using the other six species. All five repetitions are averaged before estimation. The task is positive versus negative valence in OpenFARM.",
    21,
    22,
    "The proposed graph score failed its internal benchmark.",
    "The graph missed the large goat gap. Its ExtraTrees error averaged 7.74 points, versus 4.25 for the mean of the other six species. Logistic error was 5.65 versus 4.40. The graph beat that simple mean for just one of seven species per model. Direct testing on unseen animals remains necessary.",
)

start("Phase 16   /   How the estimate works", "Shared callers alone tell us very little")
para(
    102,
    "We used the earlier 2,592 screened calls from 167 animals. For each held-out file, find its five nearest training calls by acoustic distance. Estimate how often that animal appears among the neighbours beyond its share of the training set.",
)
fig(23, 155)
sub(482, "Combining two indicators")
para(
    508,
    "First, measure how strongly a caller’s training labels favour one class. Subtract the amount of concentration expected by chance at that caller’s sample size. Multiply the corrected value by the excess same-caller share, then average over the held-out calls. Test labels never enter that fold’s calculation.",
)
para(
    583,
    "Second, truncate the species average at zero. Fit a nonnegative slope using the six other species’ observed gaps, separately for each model. Subtract the estimated gap from the file-split score. This checks whether the proposed product predicts how much the model gains from familiar animals.",
)
callout(
    658,
    "Why the forecast can miss a large gap.",
    "For goats the product was slightly negative before truncation, giving a forecast of zero. The observed ExtraTrees loss was 14.87 points. Varying the neighbourhood to one or ten calls did not resolve the problem. The identity of a particularly influential animal can matter even when the average graph signal is weak.",
    114,
)
para(
    799,
    "The seven species come from the same collection and include the UK goats again. This is a retrospective internal test. The published analysis includes all competing estimators and held-species errors.",
    size=9.7,
)

double(
    "Phase 17   /   UK goats",
    "Distinguishing two contexts in an unfamiliar goat",
    "Ten of 19 screened goats supplied calls in both isolation and food frustration. For each test goat, train on the other nine. Weight each training goat and each of its two contexts equally. The 232 calls are observations on ten animals.",
    11,
    12,
    "A positive test under a specific exchangeability assumption.",
    "Mean balanced accuracy was 73.45% (6 of 1,024 exchanges as extreme, Holm p = 0.0234 across four endpoints). Within-goat ranking AUC was 81.42% (Holm p = 0.0820). Each assignment refits all ten folds. The test assumes that exchanging the two context blocks within a goat is valid under the null.",
)

double(
    "Phase 17   /   Calibration and representation",
    "Can a caller reference or an adversary help?",
    "Eight of the paired goats also have food-anticipation recordings. We used them as reference calls for shifting the decision threshold. A second experiment trained an encoder to separate context while discouraging prediction of the caller.",
    13,
    14,
    "Neither intervention demonstrated a reliable improvement.",
    "Personal calibration gained 0.87 balanced accuracy points over a global offset (conditional 95% interval −9.90 to +11.98). At full adversarial strength, mean AUC fell from 84.65% to 70.44%, while caller probe recall rose from 29.51% to 34.55%. No secondary comparison passed adjustment across ten tests.",
)

double(
    "Phases 17–18   /   Influence",
    "A single animal changes the interpretation",
    "Goat 99030 accounts for 163 of 232 paired calls. Omitting it from both fitting and scoring leaves 69 calls from nine animals. The second figure studies how many times this goat appears in resamples of the broader 19-goat analysis.",
    15,
    17,
    "Removing the most prolific goat weakens the result.",
    "Mean balanced accuracy dropped to 59.23% (124 of 512 label exchanges, Holm p = 0.727). The nine-goat analysis has less power. Single-call probabilities in the full ten-goat model also cost 0.24 bits per call more than even odds. A useful ranking on some goats does not guarantee calibrated probabilities.",
)

double(
    "Phase 18   /   Statistical checks",
    "Retraining widens the uncertainty",
    "Resample whole recording groups or goats and refit logistic regression, including scaling and class weighting. The second analysis checks whether removing direct audio matches is within a chosen margin of an equal-size comparison removal.",
    16,
    18,
    "The UK matched ranges include zero in both tasks.",
    "The two-class gap was 4.99 points with a middle 95% refit range of −18.06 to 24.40. Thirty-one of 1,000 draws lacked an isolation example in one training fold. Italy’s matched gap was 2.66. Its percentile and basic intervals disagreed about the sign. Only logistic regression met equivalence at ±2 and ±3 points after Holm adjustment.",
)

double(
    "Phase 18   /   Seven species",
    "A mean gap need not hold for the next species",
    "This analysis revisits the same OpenFARM calls using a hierarchical model with animal-level jackknife errors. The earlier unweighted mean ExtraTrees gap of 6.28 points and the model-based estimate below use different weights and assumptions.",
    19,
    20,
    "A new species could show a smaller gap or the opposite direction.",
    "Using call-weighted scores, the estimated mean ExtraTrees gap was 4.13 points (95% credible interval 1.59 to 7.22). The predictive interval for another exchangeable species was −1.76 to 10.73. Seven species in one preparation pipeline offer limited evidence about a new collection or recording protocol.",
)

start("Reproduction and scope", "What the recordings can support")
para(
    105,
    "The evidence supports an evaluation study. Even after known recording groups are separated, the way an archive is ordered can correlate with acoustic classification scores. Individual animals can dominate results when the available calls are highly uneven.",
    size=10.8,
    leading=16,
)
callout(
    170,
    "The biological question remains open.",
    "Social isolation is the only shared label. The Italian comparison involves seven other farm contexts. The focused UK comparison uses food frustration. A pooled binary task would change the negative class across countries. These results do not establish a universal isolation detector, an emotional state or an animal welfare outcome.",
    113,
)
sub(321, "What a stronger replication requires")
para(
    347,
    "1.   Have reviewers identify verified non-vocal intervals linked to source files. Compare duration-matched background and vocal segments using identical source folds. Quiet audio alone cannot establish the absence of a call.",
)
para(
    413,
    "2.   Freeze the outcome and model before evaluating an independently collected archive with compatible labels, caller identities and recording provenance. Check for shared studies and duplicate recordings first.",
)
para(
    479,
    "3.   Mask filenames, withhold animals and sessions, and report the distribution of calls per animal and context. Balance collection across goats. Keep enough observations in each context to estimate within-goat performance.",
)
sub(555, "Trace the analysis")
para(
    580,
    "All results are exploratory. P values account for the stated test families, without a correction across every research choice in the project. Conditional intervals treat model outputs as fixed. Full refit ranges still hold the original fold designs and feature panel fixed.",
)
for j, (label, url) in enumerate(
    [
        ("VOCAPRA   /   Italian study and data record", "https://doi.org/10.5281/zenodo.7530401"),
        (
            "OpenFARM   /   versioned ungulate calls",
            "https://huggingface.co/datasets/oliveirabruno01/openfarm-ungulate-valence/tree/9fd70b71c9f2bfa5058b9480f587f365bfd82851",
        ),
        ("Phases 14–18   /   full methods and offline verification", root + "/tree/main/followup"),
        ("Derived tables and per-recording predictions", root + "/tree/main/followup/tables"),
        (
            "Earlier experiments   /   published results and limitations",
            root + "/tree/main/extension",
        ),
        (
            "Input requirements for the two remaining checks",
            root + "/blob/main/extension/docs/pending.md",
        ),
    ]
):
    link(36, 663 + 31 * j, label, url)
    rect(36, 671 + 31 * j, 568, 0.6, grid)
c.save()
assert len(toc) == 15 and len(figures) == 24 and len({p for _, p, _ in figures}) == 24
doc = fitz.open(stream=buf.getvalue(), filetype="pdf")
for j, src, box in figures:
    with fitz.open(src) as layer:
        doc[j].show_pdf_page(box, layer, 0)
doc.set_toc(toc)
doc.save(dest, garbage=4, deflate=True, no_new_id=True)
doc.close()
print(dest)
