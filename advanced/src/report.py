"""Assemble the phases 19–28 report with all 24 vector figures. Run from the project root."""

from io import BytesIO
from pathlib import Path

import fitz
from matplotlib.font_manager import FontProperties, findfont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

P = Path("advanced/figures")
T = Path("advanced/tables")
root = "https://github.com/SLRICHRIS/goat-vocalization-audit"
dest = Path("advanced/Goat_Vocalization_Phases_19_28.pdf")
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
c.setTitle(
    "Goat vocalizations | Which conclusions survive changes in recording conditions?"
)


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
        f"EXPLORATORY ANALYSIS      {len(toc):02d}   /   15",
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


start("Phases 19–28", "What can we learn from a goat’s call?")
para(
    109,
    "We tested which acoustic patterns persist when the training recordings change. The clearest evidence concerns the way calls were collected and grouped. Uncertainty grows when each animal receives equal weight.",
    size=11.3,
    leading=17,
)
callout(
    177,
    "Only one of seven isolation comparisons shares an Italian archive prefix.",
    "Isolation and visits by unfamiliar people have a common recording marker. The other six comparisons cross disconnected groups of markers. More clips from the same groups cannot resolve that separation. The marker itself has no verified biological or physical meaning.",
    100,
)
sub(311, "Four results that change the interpretation")
table(
    329,
    ["Experiment", "Reference", "New condition", "Measure"],
    [
        ["Italy · remove nearby filename ranks", "38.05%", "31.01%", "Macro F1"],
        ["UK · exchange four training calls", "59.23%", "63.90%", "Balanced accuracy"],
        [
            "Seven species · train on paired calls",
            "0.590",
            "0.609",
            "Within-animal AUC",
        ],
        [
            "Seven species · remove shared codes",
            "0.512 matched",
            "0.500",
            "Within-animal AUC",
        ],
    ],
    [244, 105, 97, 122],
)
para(
    467,
    "The Italian decrease survived a restricted permutation test. The other three differences had refit ranges spanning zero. The fourth row compares exclusion with a reduced training set matched on surviving animals and call counts. Each row answers a different question.",
)
sub(542, "Three samples, with overlapping animals")
para(
    566,
    "VOCAPRA has 4,147 Italian clips across eight contexts. The UK goat subset of OpenFARM has 361 clips across three contexts. Social isolation is the only common context. We used each archive’s own comparisons. Italian filenames do not establish caller identity.",
)
para(
    634,
    "The seven-species analysis includes the UK goats. It uses 2,592 screened calls from 167 reported animals. The positive and negative labels come from experimental contexts. This sample cannot independently replicate the goat results.",
)
callout(
    715,
    "What the evidence supports",
    "The strongest paper would explain when a model can exploit archive structure and which comparisons can test that possibility. Emotion recognition and reliable use on a new farm remain open questions. Pages 2–13 show all 24 figures. Pages 14–15 give uncertainty and reproduction details.",
    112,
)

double(
    "19   /   Which contrasts are possible?",
    "The same prefix rarely covers two contexts",
    "We removed five clips in one mixed-context group. Among the remaining 4,142 clips, only 10 of 40 possible context and prefix combinations occur. Each occupied combination adds an edge to a graph.",
    1,
    2,
    "Only 8 of 28 differences are estimable under additive prefix effects.",
    "Six contrasts share a prefix. Two more connect through feeding. With no cycles in the prefix graph, the archive cannot test additivity at that level. The bounds illustrate assumptions about the maximum difference between prefixes. They omit sampling uncertainty.",
)

double(
    "22   /   Filename order",
    "Near neighbours carry acoustic information",
    "We represented each of 846 filename numbers by the median of 14 measurements. For every test number, training sets had matched counts by context, prefix and number of clips per number.",
    3,
    4,
    "Excluding 20 ranks on either side cost 7.04 macro F1 points.",
    "The loss ranged from 5.97 to 7.74 points over 12 matched allocations. None of 999 restricted permutations reached the observed loss. The adjusted p value was 0.003. The ranking comes from filenames. Its relationship to time, sessions and animals is unknown.",
)

double(
    "20   /   Within-animal comparisons",
    "Does an acoustic ordering carry across species?",
    "We trained on six species and tested on the seventh. For each animal we asked how often the positive-labelled call scored higher than the negative-labelled call. We averaged first over animals and then equally over species.",
    5,
    6,
    "The paired model scored 0.609, with a refit range of 0.531 to 0.673.",
    "The 104 animals with both labels contributed 2,147 calls. Ordinary ridge regression scored 0.590. The paired gain of 0.019 had a range of −0.032 to +0.087. Cattle and pigs scored below 0.5 under the paired model. These scores describe the seven observed species.",
)

double(
    "20–21   /   Eligibility and context",
    "The comparison changes with the training set",
    "Requiring three calls of each label reduced the cohort to 71 animals. In a separate analysis we removed training calls sharing a context code with the held species, then matched the surviving IDs and call counts.",
    7,
    8,
    "The apparent loss after context exclusion has several explanations.",
    "The score fell from 0.609 to 0.500. Matched training subsets scored 0.512. The paired exclusion-minus-control difference was −0.011, with a post hoc refit range from −0.045 to +0.026. No distinct matched control was available for two targets.",
)

double(
    "21 and 25   /   Protocol transfer",
    "Results vary with the experimental procedure",
    "We grouped related procedures for a stricter exclusion test. Separately we trained on one procedure and tested on a different one within species. We removed all calls from the test animal before fitting.",
    9,
    10,
    "Limited training support restricts what we can conclude.",
    "Broad exclusion left six evaluable targets with a mean AUC of 0.503. For domestic horses the two transfer directions scored 0.688 and 0.646. In cattle they scored 0.254 and 0.494. Only five cattle supported the first direction. The two Przewalski’s horse tests had very few training animals.",
)

double(
    "23   /   UK caller influence",
    "How much did one prolific goat contribute?",
    "Goat 99030 supplied 146 of 166 isolation calls among the ten goats with both isolation and frustration. For nine other test goats, we compared restoring four calls from peers with adding two per context from 99030.",
    11,
    12,
    "Balanced accuracy rose by 4.67 points. The estimate is imprecise.",
    "Five goats improved, two were unchanged and two declined. One test goat accounted for over half the net gain. Only 408 of 500 resamples supported the exchange. Their middle 95% ran from −13.47 to +17.48 points. The donor stayed fixed and each resample used fresh quotas.",
)

double(
    "23–24   /   Training composition",
    "More calls and different weights can offset",
    "We repeated the donor analysis for the two valence labels across species. Separately, we fitted all 16 combinations of four training choices for each of 436 Italian source groups, scoring 760 held-out clips.",
    13,
    14,
    "The Italian mean score for the recorded class moved from 29.07% to 29.56%.",
    "Averaging over all orders of changing the settings assigned +0.57 points to source familiarity, +0.63 to proximity, +2.45 to sample volume and −3.16 to class weighting. The joint shift was +0.49 points. These allocations depend on how each training set was constructed.",
)

double(
    "24 and 26   /   Alternative designs",
    "Which choices affect the reported score?",
    "An additional 800 Italian fits exchanged directly matching excerpts in 100 eligible sources. We then compared file and group splits across two windows, eight feature panels, three classifiers and two weighting choices per archive.",
    15,
    16,
    "The experiments measure different quantities.",
    "The excerpt exchange raised the correct-label probability on the directly matched calls by 0.34 points. The specification curves measure a macro F1 difference. Across the choices, file splits scored higher in 94 of 96 Italian and 92 of 96 UK comparisons. Their errors are correlated.",
)

double(
    "26   /   Scoring weights",
    "Each animal’s share of the score matters",
    "The same predictions can give one vote to each recording or one total vote to each linked source or goat. The gap is pooled macro F1 for matched file splits minus pooled macro F1 when whole groups are held out.",
    17,
    18,
    "Equal goat weighting reduced the median UK gap from 14.10 to 7.67 points.",
    "The Italian median fell from 6.72 to 2.23 points. No UK goat-weighted gap had a simultaneous lower bound above zero. These bands condition on the fitted predictions. The two YAMNet runs and nine targeted-removal comparisons use different designs and are shown separately.",
)

double(
    "27   /   Multilevel model",
    "Duration is the most suggestive measurement",
    "We separated within-animal changes from differences between animals using 271 animal-by-label means. The model allows each species its own intercept and slope and each animal its own intercept.",
    19,
    20,
    "The pooled duration ratio was 0.788, with a 95% credible interval of 0.630 to 0.987.",
    "The wider prior admits a ratio of one. Species estimates range from about 0.55 for wild boar to 0.99 for goats. Spectral centroid, amplitude spread and entropy all have intervals spanning zero change. The pooled result does not establish shorter isolation calls in goats.",
)

double(
    "27–28   /   Prediction and concentration",
    "Seven species give a limited prediction check",
    "Each prediction for an omitted species used estimates from the other six. We compared its error with predicting no change. The lower chart measures how unevenly recordings are distributed across units.",
    21,
    22,
    "Only duration slightly improved mean absolute error.",
    "For log₂ duration the error was 0.334 octaves, compared with 0.348 for no change. The UK subset has 19 goats, but its file shares are as concentrated as those of 2.61 equally represented individuals. That number describes the distribution of recordings and cannot replace the sample size.",
)

double(
    "28   /   Reusable archive audit",
    "Caller separation cannot rule out audio reuse",
    "We audited 20 overlapping designs using the existing manifests, digest matches and detected shared segments. The checks distinguish an animal appearing on both sides of a split from an identical file appearing on both sides.",
    23,
    24,
    "The supplied cattle test set contained 109 of 272 files with training digests.",
    "The horse count was 2 of 79 and the goat count was 0 of 59. Those test animal IDs were disjoint from training. The screened seven-species file digests are unique, but the 15 context codes still determine the valence labels. The audit cannot estimate the size of a score bias.",
)

start("Statistical interpretation", "What the intervals measure")
para(
    105,
    "Each analysis uses a different unit of comparison. The intervals below have different interpretations. One percentage point equals 0.01 on a zero-to-one score. AUC measures the probability of correctly ordering two calls from one animal.",
)
table(
    166,
    ["Difference or ratio", "Estimate", "95% limits", "Method"],
    [
        ["Paired minus ordinary AUC", "+0.019", "−0.032 to +0.087", "Animal refits"],
        [
            "Context exclusion minus matched AUC",
            "−0.011",
            "−0.045 to +0.026",
            "Animal refits",
        ],
        ["UK donor exchange, points", "+4.67", "−13.47 to +17.48", "Eligible refits"],
        [
            "Italy joint probability shift, points",
            "+0.49",
            "−0.74 to +1.74",
            "Fixed scores",
        ],
        ["Italy direct match, points", "+0.34", "+0.20 to +0.50", "Fixed scores"],
        ["Duration ratio, positive / negative", "0.788", "0.630 to 0.987", "Posterior"],
    ],
    [220, 75, 140, 133],
)
sub(368, "What varied in each calculation")
for j, (name, desc) in enumerate(
    [
        (
            "Animal refits",
            "We resampled animals 2,000 times within each fixed species and refitted both models. The extra exclusion check followed inspection of the initial results. No resampling scheme here establishes performance in a new population of species.",
        ),
        (
            "Donor and source experiments",
            "The UK range conditions on eligible draws and one donor. It describes single exchanges per fold. Italian ranges use 10,000 target-group resamples and retain fitted predictions. They omit variation in training and candidate selection.",
        ),
        (
            "Permutation tests and model choices",
            "Holm adjustment covers three directional order statistics only. The null permits swaps within matched strata. For each archive we used 4,000 shared reweightings of observed groups to form approximate simultaneous bands over 96 choices.",
        ),
        (
            "Bayesian estimates",
            "We integrated over animal and species effects and checked numerical accuracy against direct covariance calculations and a finer grid. The intervals apply separately to four exploratory measurements. Changing the prior shifts the duration conclusion.",
        ),
    ]
):
    y = 395 + 94 * j
    text(36, y, name, 10.7, teal, "B")
    assert para(y + 19, desc, leading=14) < y + 88
callout(
    769,
    "Separate pitch analysis",
    "Across 12 eligible UK goats, both trackers and both filtering choices yielded Holm-adjusted p values of 1. These sparse data leave substantial uncertainty about pitch changes.",
    82,
)

start("Scope and reproduction", "How to review the evidence")
para(
    105,
    "This retrospective analysis reuses the published measurements and assignments from repository revision 7a004348. Earlier findings were known when the plans were written. We generated no synthetic recordings, observations or labels.",
)
sub(178, "Reproduce from the repository root")
rect(36, 195, 568, 104, soft)
for j, s in enumerate(
    [
        "python -m pip install -r advanced/requirements.txt",
        "python advanced/run.py",
        "python advanced/run.py --refit",
    ]
):
    text(51, 219 + j * 30, s, 10.3, navy, "B")
para(
    323,
    "The default command checks the release, the input files and the numerical results offline. The last command refits the analyses and rebuilds charts and this report in place. The report prose is fixed for this release. Work in a clean copy and retain the original checksums.",
)
callout(
    397,
    "What remains unresolved",
    "There are no verified Italian animal IDs or recording times, annotated background-only regions or independent third goat collection here. Estimating performance on a new farm would require new, separately recorded observations with a common comparison condition and reliable animal identifiers.",
    103,
)
sub(535, "Study records and original sources")
for j, (label, url) in enumerate(
    [
        ("Analysis decisions, methods and phase index", root + "/tree/main/advanced"),
        (
            "Results, assignments, observed predictions and resampling summaries",
            root + "/tree/main/advanced/tables",
        ),
        (
            "Gallery of all 24 figures and separate vector PDFs",
            root + "/blob/main/advanced/figures/README.md",
        ),
        (
            "Input measurements and earlier experiments at revision 7a004348",
            root + "/tree/7a00434834622c29d2beddce880bc9e29e1faaa2",
        ),
        (
            "Ntalampiras et al. · VOCAPRA goat bleatings, Italy (2023)",
            "https://doi.org/10.5281/zenodo.7530401",
        ),
        (
            "Lefèvre, Sypherd and Briefer · Ungulate vocalization data (2025)",
            "https://doi.org/10.5281/zenodo.14636641",
        ),
        (
            "OpenFARM · Prepared ungulate valence release",
            "https://huggingface.co/datasets/oliveirabruno01/openfarm-ungulate-valence/tree/9fd70b71c9f2bfa5058b9480f587f365bfd82851",
        ),
        (
            "Briefer, Tettamanti and McElligott · Goat recording protocol (2015)",
            "https://doi.org/10.1016/j.anbehav.2014.11.002",
        ),
    ]
):
    link(36, 565 + 37 * j, label, url)
    rect(36, 574 + 37 * j, 568, 0.6, grid)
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
