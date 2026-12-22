"""Render the fixed study narrative and all 36 plots. Run from the project root."""

from io import BytesIO
from pathlib import Path

import fitz
import pandas as pd
from design import P, T
from matplotlib.font_manager import FontProperties, findfont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

root = "https://github.com/SLRICHRIS/goat-vocalization-audit"
dest = Path("extension/Goat_Vocalization_Phases_6_13.pdf")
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
c.setTitle("Goat vocalizations | Recording overlap, caller identity and transfer")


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
    text(604, 889, f"EXPLORATORY ANALYSIS      {len(toc):02d}   /   20", 8.2, muted, "B", "right")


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


start("Phases 6–13", "What changes when the caller is unfamiliar?")
para(
    106,
    "A model can recognise the recording source, learn which goats usually appear in each context, or detect properties of the vocalisation itself. This study tests how performance changes as those sources of information are separated.",
    size=11,
    leading=16,
)
for i, (a, b) in enumerate(
    [
        ("4,147", "Italian recordings"),
        ("357", "UK recordings after screening"),
        ("2,592", "Files in seven-species tests"),
    ]
):
    x = 36 + 192 * i
    rect(x, 160, 184, 63, soft)
    text(x + 9, 187, a, 19, teal, "B")
    text(x + 9, 208, b, 8.3, navy, "B", maximum=168)
text(
    36,
    253,
    "Shared excerpts and shared recording groups give different answers",
    12.3,
    navy,
    "B",
    maximum=566,
)
para(
    274,
    "The same 837 Italian test files were evaluated after targeted training exclusions and after equally sized class-matched exclusions. The values below are control minus targeted macro F1 in percentage points. Brackets show conditional 95% intervals.",
    size=10,
)
q = pd.read_csv(T / "italy_removal_summary.csv").query('control=="class"')
rows = []
for k, label in [
    ("Logistic", "Logistic regression"),
    ("Forest", "Random forest"),
    ("XGBoost", "XGBoost"),
]:
    row = [label]
    for mode in ["direct_250", "source"]:
        a = q[(q.model == k) & (q.removal == mode)].iloc[0]
        row.append(f"{100 * a.gap:+.2f}   [{100 * a.lo:+.2f}, {100 * a.hi:+.2f}]")
    rows.append(row)
table(321, ["Model", "Remove ≥250 ms matches", "Remove linked groups"], rows, [158, 205, 205])
para(
    436,
    "The direct-overlap intervals include zero. Removing source groups produced larger gaps, even against controls of the same training size. These comparisons also change source composition, so the gap cannot be attributed solely to memorisation.",
)
text(36, 504, "UK caller identity predicts context even without audio", 12, navy, "B")
para(
    525,
    "An ID-only lookup scored 79.98% macro F1 on randomly split isolation and frustration recordings. On unseen animals, the same rule falls back to the most frequent training label. Logistic regression for all three contexts fell from 64.04% on random files to 49.45% for unseen goats.",
)
text(36, 600, "Evidence across seven species", 12, navy, "B")
para(
    621,
    "For valence classification, holding out animals lowered mean ExtraTrees macro F1 by 6.28 points (95% interval 2.37 to 9.75). Weighting animals equally reduced the gap to 3.42 points. The species analysis includes the same UK goat subset. Counts above must not be summed.",
)
callout(
    700,
    "Interpretation",
    "This is evidence about evaluation design. Neither the matched removals nor cross-archive transfer establishes a universal isolation cue or a welfare diagnostic. Background-only verification and independent third-archive replication remain open.",
    98,
)
link(36, 837, "Open the 36-figure gallery", root + "/tree/main/extension/figures")
link(320, 837, "Inspect prediction and result tables", root + "/tree/main/extension/tables")
start("Methods and scope", "How to interpret the comparisons")
para(
    104,
    "Macro F1 averages class-specific F1 scores with equal weight. A point means one percentage point on the 0–100 scale. AUROC describes ranking, while average precision reflects the proportion of positives among high-scoring observations.",
)
text(36, 166, "Which observations are independent?", 12, navy, "B")
table(
    183,
    ["Comparison", "Files", "Grouping unit", "Outcome"],
    [
        ["Italian cross-validation", "4,147", "849 linked groups", "Eight contexts"],
        ["Italian supplied test", "837", "509 linked groups", "Eight contexts"],
        ["UK caller holdout", "357", "19 animals", "Three contexts"],
        ["UK two contexts", "264", "19 animals", "Isolation / frustration"],
        ["UK paired subset", "232", "10 animals", "Isolation / frustration"],
        ["Archive identification", "330", "50 groups + 16 goats", "Recording archive"],
        ["Seven species", "2,592", "167 species-specific IDs", "Valence"],
    ],
    [163, 65, 162, 178],
)
para(
    390,
    "Italian groups combine filename stems with observed audio links. They are proxies for recording provenance. Goat IDs are available in the UK archive. The seven-species analysis removes all members of repeated hashes, unmatched metadata rows and four UK clips with contained excerpts.",
)
text(36, 465, "What the intervals capture", 12, navy, "B")
para(
    487,
    "The primary checks resample linked groups or animals 10,000 times, preserving paired predictions. The intervals describe sensitivity to the observed test groups with models held fixed. New training sets, independent sessions and new farms could add uncertainty. Folds and random seeds are never counted as independent animals.",
)
text(36, 572, "How to read this report", 12, navy, "B")
para(
    594,
    "Pages 3–10 cover classification, overlap and identity. Pages 11–15 examine caller weighting, feature importance and archive differences. Pages 16–20 report transfer, model sensitivity, multiple species and split controls. Each page has links to two result tables. Figure numbers refer to the follow-up, separate from the original 11 figures.",
)
callout(
    676,
    "Scope of inference",
    "The two collections share only isolation. Feeding-related labels have different meanings. The UK protocol also links recording location and context. Short, quiet windows may contain vocal material. No quiet segment is treated as a verified background control.",
    94,
)
link(
    36,
    805,
    "Data, model settings and statistical assumptions",
    root + "/blob/main/extension/docs/methods.md",
)
link(
    36,
    834,
    "Original dataset citations and five-phase audit",
    root + "#data-sources-and-attribution",
)
chapters = [
    (
        "Classification",
        "Eight contexts, one shared evaluation",
        "The SVM had the highest grouped macro F1 in this comparison (55.43%). The confusion matrices show how the forest redistributed its errors when recording groups were held out.",
        "scores_benchmark",
        "scores_by_label",
        "A file can contain several sounds. Labels describe recording contexts and may include background cues.",
    ),
    (
        "Isolation detection",
        "A rare class changes how to read performance",
        "Only 146 of the 4,147 Italian files have the isolation label. Average precision therefore provides a useful complement to ROC area. The two plots use exactly the same held-out scores.",
        "scores_by_label",
        "scores_benchmark",
        "Neural scores come from the isolation output of the eight-way model. Conventional binary models were fitted separately.",
    ),
    (
        "Probability and context",
        "Confidence and errors vary by class",
        "A strong ranking score can coexist with poorly calibrated probabilities. The heatmap breaks the aggregate score into the eight classes on which each model was evaluated.",
        "scores_benchmark",
        "scores_by_label",
        "The calibration curves are descriptive. Predictions have not been calibrated on independent farms.",
    ),
    (
        "Fixed test set",
        "A high score on reused audio needs a control",
        "158 of 837 test files share at least 250 ms with training. Another 621 have the same filename stem without a detected excerpt. Just 58 have an unseen source group.",
        "italy_removal_summary",
        "italy_design",
        "Changing the training size and changing source exposure can both affect performance. The next comparison holds size fixed.",
    ),
    (
        "Matched controls",
        "Separate training quantity from source overlap",
        "For each targeted removal, the control excludes the same number of recordings. The class-matched version also preserves every training class count. All models see the same 837 test files.",
        "italy_removal_summary",
        "italy_removal_by_exposure",
        "The broad source control draws from all training rows. There are too few unexposed rows to draw a wholly disjoint comparison.",
    ),
    (
        "Recording independence",
        "The gap persists across evaluation designs",
        "The first plot holds the original test set fixed. The second tests all recordings once in each cross-validation design. They answer different questions and their numerical gaps need not coincide.",
        "italy_removal_summary",
        "scores_gaps",
        "Training changes can alter source composition. Treat these differences as protocol sensitivity rather than causal estimates.",
    ),
    (
        "Context sensitivity",
        "Isolation is especially sensitive for the forest",
        "For the random forest, isolation F1 in the eight-class experiment fell by 23.8 points when recording groups were held together. Other contexts changed less.",
        "scores_folds",
        "scores_by_label",
        "The isolation row here belongs to the eight-class task. Its F1 differs from a dedicated binary isolation model.",
    ),
    (
        "Caller information",
        "Ranking models and recognising a familiar goat",
        "The top three Italian models retain their order across these protocols. In the UK, 350 recordings from 14 eligible callers allow a separate known-caller identification task.",
        "scores_benchmark",
        "callers_identity",
        "The caller confusion matrix measures recognition among previously observed animals. It does not test a new goat.",
    ),
    (
        "Unseen animals",
        "A caller can be a shortcut to the context",
        "Each UK caller contributes a different mix of contexts. Holding out one animal at a time tests a harder prediction task. Removing a prolific caller can also change the training distribution.",
        "callers_scores",
        "callers_influence",
        "The binary logistic score fell from 66.96% to 48.77% after restricting fitting and evaluation to the ten goats contributing both contexts.",
    ),
    (
        "Animal weighting",
        "Which observations should carry the most weight?",
        "The first graph uses the original 24 medians from eight animals. The second uses screened file-level predictions. Weighting a caller or caller–context cell equally changes the target of estimation.",
        "callers_scores",
        "callers_class_metrics",
        "An animal with one observed call provides a less precise context median than an animal with dozens of calls.",
    ),
    (
        "Acoustic evidence",
        "The contribution of acoustic feature families",
        "These feature comparisons use group-weighted evaluation and a broader panel than the initial 14-feature benchmark. The UK subset includes the ten goats with both target contexts.",
        "transfer_scores",
        "transfer_permutation",
        "Permutation effects can be shared across correlated features. They do not isolate the biological cause of a vocal change.",
    ),
    (
        "Time and feature selection",
        "Where in the recording is the information?",
        "The Italian peak-window score exceeds the quiet-window score by 11.76 points. The UK contrast is 1.85 points with a wide interval. Both estimates use actual intervals from the recordings.",
        "transfer_permutation",
        "transfer_differences",
        "A quiet interval may include part of a call. The window comparison cannot stand in for a verified background-only test.",
    ),
    (
        "Source identification",
        "Can the archive be recognised from isolation calls?",
        "After duration and spectral power controls, archive prediction still reaches 92.37% group-weighted macro F1. A separate pretrained audio representation yields a similar 92.27%.",
        "transfer_quality",
        "transfer_scores",
        "Source identification is a distinct outcome from identifying the condition of an animal.",
    ),
    (
        "Distribution shift",
        "How far apart are the two recording collections?",
        "Each Italian recording group and UK animal contributes one summary. The projections visualise variation in a joint coordinate system for each window definition.",
        "transfer_shifts",
        "transfer_pca",
        "Only 16 UK caller IDs and 50 Italian source groups contribute to the primary isolation comparison.",
    ),
    (
        "Transfer and attribution",
        "What travels across archives?",
        "The full-panel isolation score yields AUROC 0.629 from Italy to the UK and 0.373 in reverse. Feature and masking checks below describe how the fitted Italian models use information.",
        "transfer_retrieval",
        "italy_treeshap",
        "The destination cohorts use different comparison contexts. A below-chance ranking is retained in its original direction.",
    ),
    (
        "Valence across seven species",
        "The effect of caller separation varies by species",
        "The task changes to positive versus negative context labels. The comparison keeps class counts fixed within folds, averages five repetitions and weights each species equally.",
        "species_scores",
        "species_identity",
        "Only four Przewalski’s horse IDs had both labels before exclusions. Species-specific estimates can be imprecise.",
    ),
    (
        "Source quality and transfer",
        "Separate animal IDs can still share recordings",
        "In the prepared cattle split, 109 of 272 test files match training hashes despite disjoint IDs. Across species, predictions also deteriorate when the entire target species is withheld.",
        "species_audit",
        "species_transfer",
        "The duplicate audit concerns the prepared dataset. It does not establish what happened in a previous published evaluation.",
    ),
    (
        "Robustness",
        "Two checks on the generalisation gap",
        "Reassigning folds within classes preserves the number of recordings per class and fold. In a second check, the same predictions receive equal file or equal animal weights within each species.",
        "stress_scores",
        "species_equal_id",
        "The cross-species tree gap falls from 6.28 to 3.42 points under equal-animal evaluation. Replication in an independent archive remains open.",
    ),
]
assert len(chapters) == 18
for i, (sec, title, desc, table1, table2, note) in enumerate(chapters):
    start(sec, title)
    assert para(102, desc, size=10, leading=14) < 151
    for j, y in enumerate([148, 448]):
        n = 2 * i + j + 1
        f = next(P.glob(f"{n:02d}_*.pdf"))
        figures.append((len(toc) - 1, fitz.Rect(32, y, 608, y + 286), f))
        if j == 0:
            rect(36, 440, 568, 0.7, grid)
    callout(754, "Reading the evidence", note, 69)
    for x, file in [(36, table1), (322, table2)]:
        assert (T / (file + ".csv")).is_file()
        link(x, 847, file + ".csv", root + "/blob/main/extension/tables/" + file + ".csv")
c.save()
doc = fitz.open(stream=buf.getvalue(), filetype="pdf")
for page, box, path in figures:
    with fitz.open(path) as fig:
        doc[page].show_pdf_page(box, fig, 0)
doc.set_toc(toc)
assert len(doc) == 20 and len(figures) == 36
doc.save(dest, garbage=4, deflate=True, no_new_id=True)
print(dest)
