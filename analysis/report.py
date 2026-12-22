"""Render the frozen narrative and measured tables with vector plots. Run after graphs.py."""

from io import BytesIO
from pathlib import Path

import fitz
import pandas as pd
from matplotlib import font_manager
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

out = Path("results")


def read(s):
    return pd.read_csv(out / (s + ".csv"))


for bold, face in [(False, "Reg"), (True, "B")]:
    path = Path("/usr/share/fonts/truetype/artifacts/inter") / (
        "Inter_700Bold.ttf" if bold else "Inter_400Regular.ttf"
    )
    pdfmetrics.registerFont(
        TTFont(
            face,
            str(path)
            if path.exists()
            else font_manager.findfont(
                font_manager.FontProperties(
                    family="DejaVu Sans", weight="bold" if bold else "normal"
                )
            ),
        )
    )
W, H = 612, 848
L, R = 40, 572
bw = R - L
ink = "#102C45"
teal = "#007565"
blue = "#315BA6"
orange = "#A6411C"
sub = "#425E72"
line = "#D4E1E9"
pale = "#ECF7F5"
ice = "#F0F5FA"
buf = BytesIO()
c = Canvas(buf, pagesize=(W, H))
c.setTitle("Goat vocalizations | Two-dataset analysis, phases 1–5")
figs = []
pg = 0


def txt(x, y, s, sz=10, col=ink, b=False, align="left"):
    font = "B" if b else "Reg"
    s = str(s)
    c.setFillColor(HexColor(col))
    c.setFont(font, sz)
    getattr(
        c, {"left": "drawString", "right": "drawRightString", "center": "drawCentredString"}[align]
    )(x, H - y, s)


def box(x, y, w, h, col):
    c.setFillColor(HexColor(col))
    c.rect(x, H - y - h, w, h, stroke=0, fill=1)


def rule(y, x=L, w=bw, col=line):
    box(x, y, w, 0.7, col)


def para(y, s, sz=10.2, lh=14.8, col=ink, x=L, w=bw, b=False):
    z = simpleSplit(s, "B" if b else "Reg", sz, w)
    for i, v in enumerate(z):
        txt(x, y + i * lh, v, sz, col, b)
    return y + lh * len(z)


def start(section, headline, deck):
    global pg
    if pg:
        c.showPage()
    pg += 1
    txt(L, 33, "GOAT VOCALIZATIONS     /     " + section.upper(), 8.3, teal, True)
    txt(R, 33, "22 DEC 2026", 8.3, sub, True, "right")
    rule(45)
    sz = min(22.5, 22.5 * bw / pdfmetrics.stringWidth(headline, "B", 22.5))
    txt(L, 80, headline, sz, ink, True)
    end = para(103, deck, 10.6, 15.2, sub)
    if end > 143:
        print("Check deck", pg, end)
    rule(806)
    txt(L, 824, "VOCAPRA   +   OPENFARM     /     EXPLORATORY REANALYSIS", 7.4, sub, True)
    txt(R, 824, f"{pg:02d}    /    12", 8, sub, True, "right")


def head(y, s):
    txt(L, y, s, 13.2, ink, True)


def note(y, cap, body, h=75):
    box(L, y, bw, h, pale)
    box(L, y, 3, h, teal)
    txt(L + 14, y + 19, cap, 10.4, teal, True)
    z = para(y + 36, body, 9.55, 13.2, ink, L + 14, bw - 27)
    if z - 7 > y + h:
        print("Check note", pg, z, y + h)


def fig(y, name, height):
    file = next(Path("figures").glob(name + "_*.pdf"))
    figs.append((pg - 1, fitz.Rect(L, y, R, y + height), file))


def table(y, headers, rows, widths, rowh=20, sz=9.2, emph=(), left=(0,)):
    assert abs(sum(widths) - bw) < 0.01
    for k, row in enumerate([headers] + rows):
        yy = y + k * rowh
        box(
            L,
            yy,
            bw,
            rowh,
            ink if k == 0 else pale if k - 1 in emph else ice if k % 2 == 0 else "#FFFFFF",
        )
        xx = L
        for j, (val, width) in enumerate(zip(row, widths)):
            bold = k == 0 or k - 1 in emph
            col = "#FFFFFF" if k == 0 else teal if bold else ink
            s = str(val)
            size = min(
                sz,
                (width - 11) * sz / max(1, pdfmetrics.stringWidth(s, "B" if bold else "Reg", sz)),
            )
            if size < 7.3:
                print("small", pg, s, size)
            txt(
                xx + 6 if j in left else xx + width - 6,
                yy + rowh * 0.5 + size * 0.34,
                s,
                size,
                col,
                bold,
                "left" if j in left else "right",
            )
            xx += width
    rule(y + rowh * (len(rows) + 1))
    return y + rowh * (len(rows) + 1)


def metrics(y, vals):
    for j, (val, caption) in enumerate(vals):
        x = L + j * (bw + 8) / 3
        w = (bw - 16) / 3
        box(x, y, w, 59, ice)
        txt(x + 10, y + 26, val, 19, teal if j == 0 else ink, True)
        txt(x + 10, y + 45, caption, 8.2, sub, True)


def cap(y, s):
    return para(y, s, 8.8, 12.25, sub)


def fmt(x, n=2):
    return f"{x:.{n}f}".replace("-", "−")


# 1
start(
    "Findings   /   phases 1–5",
    "Can a goat’s voice help identify isolation?",
    "The recordings contain strong clues about the caller and the source. The evidence that a personal pitch reference improves recognition of isolation is much weaker.",
)
metrics(
    143,
    [
        ("4,508", "WAV files analysed"),
        ("334", "Isolation-labelled files"),
        ("8", "UK goats in all three contexts"),
    ],
)
head(233, "What the sound could identify")
para(
    253,
    "For each test group, I found the closest match using 14 acoustic features without pitch. The Italian task matched filename groups within a context. The UK task matched a goat to its food-anticipation calls. Each bar shows the fraction of correct group or goat matches.",
    9.85,
    14,
)
fig(292, "01", 174)
cap(
    481,
    "Orange shows the expected rate under random matching. After removing overlaps and conflicting groups, 149 Italian groups matched against 8 expected (exact p < 0.001). Within isolation, 6 of 12 matched (p = 0.00016). Animal identities are unknown in Italy. The UK analysis omitted four overlapping files.",
)
head(546, "Three main findings")
items = [
    (
        "01",
        "Training and test audio overlap in Italy.",
        "158 of 837 test clips share at least 250 ms of identical sound with training clips. Three of the 25 isolation test clips share at least one second.",
    ),
    (
        "02",
        "UK calls carry information about which goat was calling.",
        "Five of eight isolated goats matched their own reference calls, compared with one expected under random assignment (exact one-sided p = 0.00288).",
    ),
    (
        "03",
        "The benefit of a personal reference depends on pitch measurement.",
        "The gain in cross-goat ranking was 0.28 percentage points with one pitch method and 6.11 with another. Neither gain was unusual in the two-sided context-swap check.",
    ),
]
for i, (n, h, s) in enumerate(items):
    y = 573 + 57 * i
    txt(L, y, n, 10, teal, True)
    txt(L + 26, y, h, 10.1, ink, True)
    para(y + 15, s, 9.4, 13, sub, L + 26, bw - 26)
note(
    731,
    "Conclusion",
    "These data support a study of caller information and recording overlap. They do not establish a universal acoustic signature of isolation, a welfare diagnosis or a dependable benefit from personal calibration.",
    64,
)
# 2
start(
    "Phase 1   /   Integrity",
    "How much test audio also appears in training?",
    "The VOCAPRA ZIP matches the published checksum. All 4,147 files decoded. Hashing detected 15 exact cross-split copies. Comparing raw samples revealed substantially more shared audio.",
)
d = read("IT_integrity_contexts")
a = d.iloc[1:].copy()


def short(s):
    return {
        "Presence of unknown visitors": "Unknown visitors",
        "Mother-kid separation": "Mother–kid separation",
        "Mother-kid reunion": "Mother–kid reunion",
    }.get(s, s)


rows = [
    [
        short(r.context),
        r.training,
        r.testing,
        r.stems,
        r.test_files_with_train_excerpt_incl_exact,
        f"{100 * r.test_files_with_train_excerpt_incl_exact / r.testing:.1f}%",
    ]
    for r in pd.concat([a, d.iloc[:1]]).itertuples()
]
table(
    141,
    ["Italian context", "Train", "Test", "Stems", "Overlap", "% of test"],
    rows,
    [170, 70, 67, 69, 76, 80],
    19,
    9.05,
    (7, 8),
)
cap(
    349,
    "Overlap counts distinct test files sharing at least 4,000 consecutive identical PCM samples at 16 kHz. A stem is the filename before its final .s<number>.wav suffix. Stems provide grouping clues. They do not identify individual goats.",
)
head(398, "A real isolation example from the two folders")
fig(410, "02", 132)
cap(
    555,
    "The highlighted region contains 19,419 matching samples in files s1 and s7 of stem wav.3g7273e4.ingestion-5658b4dcf-6fwch. I aligned the waveforms by time and used the same vertical scale. Shared audio can include background sounds.",
)
head(607, "The audit found 178 overlapping training–test pairs")
para(
    628,
    "Across all folders, 437 pairs shared at least 250 ms. Of 837 test recordings, 158 met that threshold, 95 shared at least 500 ms and 42 shared at least one second. The sets overlap. All 15 byte-identical pairs were in the unknown-visitors category. Three segment matches crossed the feed and visitors labels.",
    9.85,
    14,
)
para(
    696,
    "Of the 850 stems, 452 appeared in both folders. That covered 779 of 837 test files, including 21 of 25 isolation files. Only four isolation test files had a stem absent from training.",
    9.85,
    14,
)
note(
    735,
    "A safer split for subsequent evaluation",
    "The supplied five-fold partition keeps each stem together and merges the two stems linked across labels. None of the detected identical excerpts crosses its fold boundaries. Caller and farm independence remain unknown.",
    61,
)
# 3
start(
    "Phases 2–3   /   Quality and measurement",
    "The shared label masks a large recording difference",
    "All 361 UK clips were shorter than every Italian clip. Even after I cropped both collections to the same length, the frequency balance of isolation recordings remained different.",
)
head(158, "Social isolation in the two archives")
fig(169, "03", 180)
cap(
    364,
    "Each curve gives the percentage of isolation files at or below a frequency. Dots mark medians. The spectral centroid is the centre of mass of the power spectrum. A larger value indicates more power at higher frequencies.",
)
cros = read("isolation_between_studies")


def get(v, win="calls", unit="all_files"):
    return cros[(cros.feature == v) & (cros.unit == unit) & (cros.window == win)].iloc[0]


rows = []
for var, name, prec, win in [
    ("clip_s", "File length (s)", 3, "calls"),
    ("centroid_hz", "Centroid (Hz)", 1, "calls"),
    ("centroid_hz", "Centroid, 350 ms (Hz)", 1, "peak350"),
    ("entropy", "Spectral entropy", 3, "calls"),
    ("f0_hz", "Pitch, NSDF (Hz)", 1, "calls"),
    ("praat_hz", "Pitch, Praat (Hz)", 1, "calls"),
]:
    v = get(var, win)
    rows.append(
        [
            name,
            f"{int(v.n_a)} / {int(v.n_b)}",
            fmt(v.median_a, prec),
            fmt(v.median_b, prec),
            fmt(v.cliffs_delta, 3),
        ]
    )
table(
    405,
    ["Isolation descriptor", "Italy / UK n", "Italy median", "UK median", "Cliff’s δ"],
    rows,
    [166, 85, 97, 98, 86],
    19,
    9.15,
    (1, 2),
)
cap(
    555,
    "Cliff’s δ equals the proportion of Italy–UK pairs with a larger Italian value minus the proportion with a smaller one. It ranges from −1 to 1. Repeated callers and recording groups make clip-level significance tests inappropriate.",
)
head(605, "What changed after controlling file length")
para(
    626,
    "One highest-energy 350 ms window was taken from every file at 16 kHz without padding. The centroid difference persisted. Giving each Italian stem and UK goat one median also preserved the difference (δ = 0.872 for full recordings and 0.950 for excerpts). The grouping units are different across studies.",
    9.9,
    14.1,
)
para(
    691,
    "Median fast amplitude-modulation power shares on the excerpts were 30.1% in Italy and 15.7% in the UK. These values describe the sound envelope. Their relationship to perceived roughness in goats is unknown.",
    9.9,
    14.1,
)
note(
    729,
    "Interpretation",
    "Equipment, background sound and trimming can all change these measures. With one collection per setting, the data cannot isolate country or breed effects.",
    67,
)
# 4
start(
    "Phases 3–4   /   Acoustic structure",
    "How isolation compares with the other contexts",
    "I mapped the recordings in each study separately. Isolation clips appear in multiple parts of both maps. Each dot represents one file. Green and blue mark isolation, and pale dots show the other contexts.",
)
fig(132, "04", 234)
cap(
    382,
    "PCA and UMAP use 14 standardised features. The PCA percentages are the variance retained by the first two components. UMAP preserves local relationships approximately. Distances across panels have no common scale.",
)
head(428, "Italian isolation versus seven different comparisons")
df = read("IT_isolation_contrasts")
it = df[(df.unit == "per_stem") & (df.window == "calls")].pivot(
    index="contrast_b", columns="feature", values="cliffs_delta"
)
rows = [
    [short(c) if c != "MACRO_7" else "Equal-context mean"]
    + [fmt(it.loc[c, v], 3) for v in ["active_s", "centroid_hz", "entropy", "praat_hz"]]
    for c in list(it.drop(index="MACRO_7").index) + ["MACRO_7"]
]
table(
    445,
    ["Comparison context", "Active time", "Centroid", "Entropy", "Praat pitch"],
    rows,
    [177, 90, 86, 85, 94],
    19,
    9.1,
    (7,),
)
cap(
    634,
    "Each cell is Cliff’s δ for isolation minus the indicated context. After removing byte duplicates I calculated one median per filename stem, including 50 isolation stems. Positive values favour a larger measurement in isolation.",
)
head(684, "The choice of comparison changes the result")
para(
    706,
    "Isolation showed less active sound than each other Italian context. The mean δ was −0.326 on complete clips and +0.013 on the fixed windows, where active time was constrained. Praat pitch was higher against injury or death (+0.426) and lower against heat (−0.231). Pooling all other contexts would obscure that reversal.",
    10.1,
    14.6,
)
cap(
    778,
    "The UK food conditions have no exact Italian counterparts. I kept them separate from feed distribution and compared the two studies directly only on social isolation.",
)
# 5
start(
    "Phase 4   /   Individual consistency",
    "The same goat can sound similar across contexts",
    "The UK data contain 188 isolation, 80 frustration and 93 anticipation recordings from 19 goats. Only eight goats contributed to every context. Their 24 context medians form the balanced comparison below.",
)
fig(139, "05", 195)
cap(
    348,
    "A. The intraclass correlation summarises consistency in the relative ordering of goats. B. The bars divide squared variation in the medians (7 goat, 2 context and 14 residual degrees of freedom). The remaining variation combines context-specific responses and sampling noise. IQR means interquartile range. HNR means harmonics-to-noise ratio.",
)
head(412, "Consistency is strongest for active time and spectral centroid")
v = read("UK_consistency").query("sample=='all'").set_index("feature")
m = read("UK_mixed").query("sample=='all'").set_index("feature")
rows = []
for k, n in [
    ("active_s", "Active time"),
    ("centroid_hz", "Centroid"),
    ("amp_iqr_db", "Level IQR"),
    ("f0_hz", "Pitch, NSDF"),
    ("praat_hz", "Pitch, Praat"),
    ("f0_iqr_hz", "Pitch IQR"),
]:
    a = v.loc[k]
    rows.append(
        [
            n,
            fmt(a.icc_c1, 3),
            f"{fmt(a.icc_l95, 3)} to {fmt(a.icc_u95, 3)}",
            f"{a.caller_pct:.1f}%",
            f"{a.context_pct:.1f}%",
            fmt(m.loc[k].icc, 3),
        ]
    )
table(
    427,
    ["Descriptor", "ICC", "95% interval", "Goat", "Context", "Call ICC"],
    rows,
    [121, 60, 118, 74, 81, 78],
    19,
    9.05,
    (0, 1),
)
cap(
    576,
    "ICC(C,1) targets a single context median from the eight-goat panel. Nominal F intervals assume an additive model with independent normal errors of equal variance. The untruncated negative estimate is consistent with weak repeatability. Call ICC comes from a separate random-intercept model across all 19 goats, using individual calls.",
)
head(638, "One goat supplied 149 of the 188 isolation files")
para(
    659,
    "Goat 99030 supplied 220 of 361 UK calls. Removing it changed the context-median ICC from 0.814 to 0.818 for active time and from 0.751 to 0.766 for centroid. The call-level estimates were more sensitive to the sampling imbalance. Only three goats had three or more calls in every context.",
    9.9,
    14,
)
note(
    730,
    "Why Italy has no caller ICC",
    "VOCAPRA lacks verified caller IDs. A filename group can reflect a shared recording or background. Treating each such group as one goat would give a misleading estimate.",
    66,
)
# 6
start(
    "Phase 5   /   Paired evidence",
    "The apparent pitch difference changes with weighting",
    "Pooled UK pitch medians were 216.7 Hz in isolation and 206.0 Hz in frustration. Among ten paired goats, six had lower pitch in isolation. Their group’s median paired difference was −3.41 Hz.",
)
fig(136, "06", 172)
cap(
    321,
    "Each row is one goat. Lines join medians from the same animal. Goat 99012 contributed one call per condition. Its large change helps explain why the mean and median paired changes differ. All ten goats remain in the comparison.",
)
head(366, "Within-goat differences for isolation minus food frustration")
q = read("UK_paired_tests")
q = q[(q["sample"] == "all_paired") & (q.contrast == "ShortIsolation-FoodFrustration")].set_index(
    "feature"
)
rows = []
for v, n, prec, k in [
    ("f0_hz", "Pitch (Hz)", 2, 1),
    ("f0_iqr_hz", "Pitch IQR (Hz)", 2, 1),
    ("active_s", "Active time (ms)", 1, 1000),
    ("amp_iqr_db", "Level IQR (dB)", 2, 1),
    ("centroid_hz", "Centroid (Hz)", 2, 1),
    ("entropy", "Entropy", 3, 1),
    ("rolloff85_hz", "Rolloff (Hz)", 2, 1),
    ("praat_hnr_db", "Praat HNR (dB)", 2, 1),
]:
    r = q.loc[v]
    rows.append(
        [
            n,
            f"{int(r.negative)}/10",
            fmt(r.median_diff * k, prec),
            fmt(r.low * k, prec) + " to " + fmt(r.high * k, prec),
            fmt(r.sign_p, 3),
            fmt(r.holm8, 3),
        ]
    )
table(
    383,
    ["Descriptor", "Lower", "Median Δ", "97.85% interval", "Exact p", "Holm p"],
    rows,
    [122, 57, 74, 147, 63, 69],
    19,
    9.05,
    (0,),
)
cap(
    571,
    "Two-sided exact sign tests give each goat one vote. Rank intervals use the second and ninth ordered differences, attaining 97.85% coverage under independent continuous differences. These are individual intervals. Holm p adjusts for eight comparisons. Extending the correction to 24 tests across all three contrasts gave a minimum adjusted p of 1.000.",
)
head(635, "No tested feature cleared the adjusted 5% threshold")
para(
    657,
    "Centroid, entropy and rolloff each fell in eight of ten goats. The smallest unadjusted p was 0.109 and the smallest adjusted p was 0.875. With goat 99030 omitted, the median pitch change was −4.74 Hz (nine goats, p = 0.508). Using Praat on all ten gave −11.73 Hz (p = 0.344).",
    9.9,
    14.1,
)
note(
    729,
    "Small samples leave room for meaningful changes",
    "The interval spans decreases and increases. The UK study also recorded isolation outdoors and feeding indoors, so acoustic differences could partly reflect those settings.",
    67,
)
# 7
start(
    "Phase 5   /   Caller reference test",
    "Does a personal pitch reference help?",
    "Each of eight UK goats supplied a food-anticipation reference. I scored lower relative pitch toward isolation. This direction is exploratory, and anticipation itself is an active state.",
)
fig(140, "07", 164)
cap(
    316,
    "Bars give the fraction of all 40,320 assignments of the eight real references in each score bin. The dashed orange line shows the unadjusted score. The solid green line shows the correct assignment. A common population offset preserves every rank, so its score is identical to the raw score.",
)
head(377, "The result depends on how pitch is measured")
rows = []
ref = read("UK_reference_tests")
for key, name in [("main", "NSDF"), ("praat", "Praat"), ("strict", "Strict NSDF")]:
    r = ref[(ref["sample"] == key) & (ref.excluded == 0)].iloc[0]
    rows.append(
        [
            name,
            int(r.n),
            f"{r.raw:.2%}",
            f"{r.mismatch_median:.2%}",
            f"{r.own:.2%}",
            f"{r.gain * 100:+.2f}",
            f"{r.p_upper:.5f}",
        ]
    )
table(
    392,
    ["Pitch method", "Goats", "Raw", "Wrong", "Own", "Gain (pp)", "Match p"],
    rows,
    [108, 52, 70, 77, 67, 80, 78],
    21,
    9.0,
)
cap(
    492,
    "Wrong is the median across assignments in which every goat receives another goat’s reference. Match p is the one-sided share of all assignments equalling or beating the observed score. It tests unusual reference matching under label exchangeability. It cannot establish a gain over the raw score. pp means percentage points.",
)
head(553, "Two different questions require two different checks")
para(
    575,
    "I subtracted each goat’s median anticipation pitch in semitones from its target calls. I then compared isolation calls to frustration calls from other goats. The score averages the fraction correctly ordered across all 56 ordered goat pairs, counting ties as half. A constant offset cannot reorder calls within one goat.",
    9.9,
    14,
)
para(
    630,
    "I also exchanged the two entire context blocks within each goat in all 256 possible ways. Absolute gains at least as large occurred in 242/256 cases for NSDF (p = 0.945) and 44/256 for Praat (p = 0.172). This diagnostic assumes exchangeable context blocks. Different call counts and recording conditions limit that assumption.",
    9.9,
    14,
)
note(
    710,
    "Sensitivity checks",
    "Using the same WAVs for both methods gave gains of 0.28 and 6.08 points. Removing all four overlapping UK clips gave 0.28 and 6.10 points. Requiring agreement within a semitone and passing all pitch checks left five goats. The two gains were then 6.13 and 5.06 points.",
    83,
)
# 8
start(
    "Methods   /   Replication",
    "How to verify and interpret these results",
    "Every measurement comes from recorded audio. There are no simulated calls, augmented samples or imputed values. The exact tests rearrange observed labels only.",
)
head(154, "Data and signal quality")
para(
    175,
    "I verified all 3,181 WAV hashes in the prepared ungulate collection and used its 361 goat files. The UK subset has 14 train and five test goats, with no shared IDs. Two UK training pairs contain nearly identical shorter clips after alignment (r > 0.99999998). One pair carries two IDs. All four files were removed for the non-pitch matching test.",
    9.65,
    13.55,
)
para(
    242,
    "Both collections are mono, 16-bit PCM. Italian audio is 16 kHz and UK audio 44.1 kHz. Every Italian RIFF length overstates the file size by eight bytes, but all declared audio samples decoded. Ten Italian clips differed from two seconds. None in either study had over 1% exact edge zeros. Forty-four Italian files reached near full scale.",
    9.65,
    13.55,
)
table(
    300,
    ["Quality check", "Italy", "UK"],
    [
        ["Both pitch methods returned a value", "4,047 / 4,147", "349 / 361"],
        ["Within one semitone among jointly measured calls", "2,647 / 4,047", "276 / 349"],
        ["Within one semitone and passed quality checks", "1,173 / 4,147", "189 / 361"],
        ["Same strict condition among isolation files", "46 / 146", "79 / 188"],
    ],
    [308, 116, 108],
    18,
    8.8,
)
head(420, "Measurement and statistical choices")
para(
    440,
    "The normalised square difference function (NSDF) uses overlapping 40 ms frames. Praat uses autocorrelation at the input rate. Both use a 75–800 Hz search range. Weak voicing, frequent jumps and boundary estimates trigger review. Spearman correlations between the two pitch measures were 0.725 in Italy and 0.838 in the UK. Agreement alone cannot verify pitch accuracy.",
    9.5,
    13.2,
)
para(
    503,
    "For spectral measures I used 16 kHz audio, 10 ms activity cells, a relative 20 dB gate and 40 ms Hann windows. Active time can include background sound. Fixed-ceiling Burg resonances are exploratory. The amplitude-envelope ratio compares power at 30–150 Hz with 2–200 Hz. Full definitions and every per-file measurement are in the repository.",
    9.5,
    13.2,
)
para(
    566,
    "Matching used Euclidean distance between 14-feature medians, scaled by reference-set standard deviations. Features were active time, two amplitude measures, zero crossings, centroid, rolloff, entropy, flatness and six cepstral coefficients. Only groups present on both sides were eligible. The exact test permuted reference identities within each task, conditioning on the observed acoustic distances.",
    9.5,
    13.2,
)
head(641, "Data and protocol sources")
refs = [
    (
        "Ntalampiras et al. (2023). Goat Bleatings, v1.0.0. Zenodo 7530401.",
        "https://doi.org/10.5281/zenodo.7530401",
    ),
    (
        "Ntalampiras et al. (2023). An integrated system for the acoustic monitoring of goat farms.",
        "https://doi.org/10.1016/j.ecoinf.2023.102043",
    ),
    (
        "Lefèvre, Sypherd & Briefer (2025). Ungulate vocalizations, iScience 28, 111834.",
        "https://doi.org/10.1016/j.isci.2025.111834",
    ),
    (
        "OpenFARM ungulate valence. Prepared audio release from Zenodo 14636641.",
        "https://huggingface.co/datasets/oliveirabruno01/openfarm-ungulate-valence",
    ),
    (
        "Briefer, Tettamanti & McElligott (2015). Goat emotions, Animal Behaviour 99, 131–143.",
        "https://doi.org/10.1016/j.anbehav.2014.11.002",
    ),
    (
        "Arnal et al. (2015). Human screams and amplitude modulation. Current Biology.",
        "https://www.sciencedirect.com/science/article/pii/S096098221500737X",
    ),
]
for i, (s, url) in enumerate(refs):
    y = 661 + i * 16
    txt(L, y, str(i + 1).zfill(2), 8.6, teal, True)
    txt(L + 21, y, s, 8.6, blue)
    c.linkURL(url, (L + 20, H - y - 3, R, H - y + 10), relative=0)
cap(
    771,
    "All analyses are exploratory. Results describe the released files and eligible individuals. Independent farms, verified identities and repeated sessions are needed to test generalisation.",
)
# Supplemental analyses
start(
    "Supplement A   /   Split integrity",
    "Overlap affects every Italian context",
    "Whole-file hashes found exact copies in one context. Looking for shorter identical excerpts found shared audio in all eight. The plot counts affected test files once each.",
)
fig(133, "08", 269)
cap(
    421,
    "Figure 8. Each bar uses the number of test files in that context as its denominator. The colours partition files by their longest match. For isolation, one file matched for less than 0.5 s and three matched for at least 1 s.",
)
head(474, "A proposed five-fold split keeps linked recordings together")
para(
    495,
    "Grouping by the filename prefix yielded 850 stems. Three pairs crossed both stem and context boundaries, linking two stems. Combining those stems produced 849 groups. Each group belongs to exactly one fold.",
    9.8,
    14,
)
g = read("IT_groups")
groups = g.groupby("group_fold")
table(
    544,
    ["Fold", "Files", "Groups", "Isolation files", "Other files"],
    [
        [
            f"Fold {i}",
            f"{len(x):,}",
            x.linked_group.nunique(),
            (x.context == "Social isolation").sum(),
            (x.context != "Social isolation").sum(),
        ]
        for i, x in groups
    ],
    [100, 82, 100, 125, 125],
    20,
    9.3,
)
cap(
    684,
    "All 437 pairs with a detected shared excerpt remain in the same fold. The original split and the proposed group_fold column are both available in results/IT_groups.csv.",
)
note(
    723,
    "What the split can protect against",
    "The new folds prevent reuse of the detected excerpts across folds. Different stems could still belong to one animal, bout or session. A new-farm evaluation needs independent farm and animal identifiers.",
    68,
)
start(
    "Supplement B   /   Sampling",
    "Which animals support each UK comparison?",
    "With 188 isolation recordings, the UK sample looks substantial. Removing one animal leaves just 39 isolation recordings across the rest of the collection.",
)
fig(133, "09", 350)
cap(
    498,
    "Figure 9. Each row represents one recorded goat ID. The darkest cells indicate high counts. A zero means the archive supplies no call in that context for that animal. It says nothing about how often the goat called.",
)
head(548, "Eligibility changes with the question")
u = read("UK_counts").set_index("animal_id")


def subset_row(label, x):
    return [label, len(x), *map(int, x.sum().tolist())]


allthree = u[(u > 0).all(axis=1)]
table(
    565,
    ["Available recordings", "Goats", "Isolation", "Frustration", "Anticipation"],
    [
        subset_row("Any context", u),
        subset_row("Isolation and frustration", u[(u.iloc[:, :2] > 0).all(axis=1)]),
        subset_row("All three contexts", allthree),
        subset_row("At least three in each", u[(u >= 3).all(axis=1)]),
    ],
    [188, 65, 80, 99, 100],
    20.5,
    9.1,
    (2,),
)
cap(
    689,
    "These rows overlap. They count available recordings before pitch-quality screens or removal of matching audio. A goat needs a usable measurement in each required context to enter a particular test.",
)
note(
    725,
    "Why the animal is the unit of inference",
    "A pooled median gives a prolific goat more influence. The paired analysis first computes each animal’s median in each context, then gives each eligible animal one vote in the sign test.",
    65,
)
start(
    "Supplement C   /   Pitch quality",
    "Pitch agreement varies by recording context",
    "Two independent algorithms can return different fundamental frequencies from the same recording. Both the fraction with a usable estimate and the degree of agreement affect interpretation.",
)
fig(134, "10", 312)
cap(
    462,
    "Figure 10. The denominator is every file in each row, including missing estimates. The strict subset also requires sufficient voicing, infrequent jumps and few estimates close to the pitch limits.",
)
head(517, "Why the denominator matters")
qa = read("quality_audit")
qa = qa[(qa.window == "calls") & qa.context.isin(["ALL", "Social isolation", "ShortIsolation"])]


def frac(a, b):
    return f"{a:,} / {b:,}  ({100 * a / b:.1f}%)"


table(
    535,
    ["Recordings", "Both returned F0", "Agree among both", "Strict among all"],
    [
        [
            ("Italy" if x.study == "IT" else "UK")
            + (" overall" if x.context == "ALL" else " isolation"),
            f"{x.valid_both:,}",
            frac(x.agree, x.valid_both),
            frac(x.strict, x.files),
        ]
        for x in qa.itertuples()
    ],
    [111, 108, 156, 157],
    21,
    9.1,
)
cap(
    659,
    "The middle comparison includes only recordings with two pitch estimates. Agreement means a difference of at most one semitone. F0 is the estimated fundamental frequency.",
)
note(
    710,
    "A quality screen changes the study sample",
    "Only 46 Italian and 79 UK isolation files met the strict criteria. Restricting analysis to these files can preferentially retain particular kinds of calls. A manually annotated subset would help quantify pitch errors.",
    78,
)
start(
    "Supplement D   /   Sensitivity",
    "Does the result depend on a single goat?",
    "Subtracting an animal’s reference pitch changed how often isolation and frustration calls were ordered correctly. Repeating the calculation after omitting one goat at a time shows how stable that change was.",
)
fig(134, "11", 272)
cap(
    423,
    "Figure 11. Each line connects the two pitch estimates for the same retained goats. The shaded area indicates a lower score after adjustment. These eight overlapping refits are sensitivity checks, not independent trials.",
)
head(471, "Holding the files constant and changing the quality rules")
q = read("UK_tracker_checks")
rows = []
for name, label in [
    ("both_report", "Both trackers returned a value"),
    ("exclude_overlaps", "Remove four overlapping files"),
    ("within_one_semitone", "Require agreement within one semitone"),
    ("strict_agreement", "Require agreement and pass all checks"),
]:
    k = q[q["sample"] == name].set_index("feature")
    rows.append(
        [label, k.n.iloc[0], *[f"{100 * k.loc[f, 'gain']:+.2f}" for f in ["f0_hz", "praat_hz"]]]
    )
table(
    490,
    ["Sensitivity check", "Goats", "NSDF gain", "Praat gain"],
    rows,
    [264, 62, 103, 103],
    21,
    9.2,
)
cap(
    614,
    "Gains are percentage points. Each row applies a separate rule. Only five goats remain under the strictest rule. Requiring agreement changes both the animals and the recordings available for comparison.",
)
head(659, "What would provide a stronger test?")
para(
    681,
    "Record the same goats on multiple days, collect balanced comparison calls in matched locations and reserve separate farms for final evaluation. Choose the pitch tracker, direction and reference protocol in advance. Report performance per animal and quantify uncertainty across independent animals and farms.",
    9.8,
    14,
)
rule(748)
txt(L, 770, "Analysis, numerical tables and all figures", 9.4, teal, True)
url = "https://github.com/SLRICHRIS/goat-vocalization-audit"
txt(L, 787, url, 9.6, blue)
c.linkURL(url, (L, H - 791, R, H - 775), relative=0)
assert pg == 12 and len(figs) == 11

c.save()
doc = fitz.open(stream=buf.getvalue(), filetype="pdf")
for p, rect, f in figs:
    with fitz.open(str(f)) as src:
        doc[p].show_pdf_page(rect, src, 0)
doc.set_toc(
    [
        [1, t, i + 1]
        for i, t in enumerate(
            [
                "Key findings",
                "Audio integrity",
                "Isolation comparison",
                "Acoustic structure",
                "Caller consistency",
                "Paired tests",
                "Caller references",
                "Methods and sources",
                "A. Shared audio and grouped folds",
                "B. UK sample by caller",
                "C. Pitch agreement",
                "D. Reference sensitivity",
            ]
        )
    ]
)
Path("reports").mkdir(exist_ok=True)
doc.save("reports/Goat_Vocalization_Findings.pdf", deflate=True, garbage=4)
doc[0].get_pixmap(matrix=fitz.Matrix(2.1, 2.1)).save("reports/Goat_Vocalization_Summary.png")
