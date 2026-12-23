"""Render all figures from the measured scores, inputs and analytic support counts."""

import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

sys.path.insert(0, str(Path("audit/src").resolve()))
import selection as s

T = Path("generalization/tables")
P = Path("generalization/figures")
P.mkdir(parents=True, exist_ok=True)
NAVY = "#112F47"
TEAL = "#007565"
BLUE = "#335DA9"
RUST = "#B2411E"
PALE = "#dce6ed"
MUTED = "#405d73"
INK = "#101f2d"
TINT = "#edf6f5"
GREY = "#8298a8"
mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.family": "DejaVu Sans",
        "font.size": 10.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": PALE,
        "axes.labelcolor": MUTED,
        "text.color": NAVY,
        "xtick.color": MUTED,
        "ytick.color": NAVY,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.titlesize": 11.5,
        "axes.titlepad": 10,
        "axes.labelpad": 7,
    }
)
BOTH = "Seven species"
SPEC = s.SPECIES
SHORT = [
    "Cattle",
    "Goats",
    "Horses",
    "Pigs",
    "Przewalski’s horse",
    "Sheep",
    "Wild boar",
]
M = ["strict", "file", "logistic", "constant"]
ML = ["Whole goat", "File", "Fixed logistic", "Constant 0.5"]
COL = [TEAL, BLUE, RUST, GREY]
TITLES = {}


def read(name, gz=False):
    return pd.read_csv(T / (name + ".csv" + (".gz" if gz else "")))


def panel(title, lead, foot):
    fig = plt.figure(figsize=(11.25, 5.5))
    for y, msg, size, color in [
        (0.916, title, 16.8, NAVY),
        (0.855, lead, 10.3, MUTED),
        (0.036, foot, 9.1, MUTED),
    ]:
        txt = fig.text(
            0.04,
            y,
            msg,
            ha="left",
            color=color,
            fontsize=size,
            weight="bold" if y > 0.9 else "normal",
        )
        w = txt.get_window_extent(fig.canvas.get_renderer()).width
        if w > 0.925 * fig.bbox.width:
            txt.set_fontsize(size * 0.925 * fig.bbox.width / w)
    return fig


def save(fig, name):
    title = fig.texts[0].get_text()
    TITLES[name] = title
    fig.savefig(
        P / (name + ".pdf"),
        metadata={"CreationDate": None, "ModDate": None, "Title": title},
    )
    fig.savefig(P / (name + ".png"), dpi=165)
    plt.close(fig)


def grid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=PALE, linewidth=0.7)


def zero(ax):
    ax.axvline(0, c=NAVY, lw=1.1, zorder=1)


def marker(c, lab, m="o"):
    return Line2D(
        [0], [0], marker=m, color=c, linestyle="none", markersize=7, label=lab
    )


RULES = [
    "Optimized",
    "Types",
    "Balance",
    "Shuffled",
    "GroupKFold",
    "StratifiedGroupKFold",
    "Repeated",
    "LeaveOneOut",
]
NAMES = [
    "Optimized",
    "Types only",
    "Balance only",
    "Shuffled",
    "GroupKFold",
    "StratifiedGroupKFold",
    "Five repeats",
    "Leave one out",
]
PR = SPEC[4]
UK = ["UK paired", "UK nine"]
Y = np.arange(8)


def rows(f, labels, xlim, caption, box=(0.225, 0.19, 0.7, 0.59)):
    ax = f.add_axes(box)
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_xlim(xlim)
    ax.set_xlabel(caption)
    grid(ax)
    return ax


def legend(ax, items):
    ax.legend(
        handles=[marker(c, l, m) for c, l, m in items],
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(-0.03, 0.99),
        ncol=len(items),
        columnspacing=1.5,
        handletextpad=0.25,
        fontsize=9.6,
    )


def label(ax, x, y, t, c=NAVY, delta=5):
    ax.annotate(
        t,
        (x, y),
        xytext=(delta, 0),
        textcoords="offset points",
        va="center",
        ha="left" if delta > 0 else "right",
        fontsize=9.4,
        color=c,
        weight="bold",
    )


OPT = "Optimized"
G = "GroupKFold"
EXTRA = "Fixed logistic"
ALL = RULES + [EXTRA]
LABELS = NAMES + [EXTRA]
MODES = ["rebuild", "preserve"]
MLABEL = ["Rebuild validation folds", "Preserve validation folds"]
PANEL_NAMES = ["UK, ten goats", "UK, nine goats"]


def twins(
    f, x, labels, xlim, caption, titles, colors=(TEAL, BLUE), fmt=".2f", baseline=None
):
    for j, (vals, c) in enumerate(zip(x, colors)):
        a = rows(
            f,
            labels if not j else [""] * len(labels),
            xlim,
            caption,
            (0.222 + 0.395 * j, 0.18, 0.337, 0.58),
        )
        a.set_title(titles[j])
        for i, q in enumerate(vals):
            if baseline is not None:
                a.hlines(i, baseline, q, color=PALE, lw=3.2)
            a.scatter(q, i, c=c, s=48, zorder=3)
            label(a, q, i, format(q, fmt), c, 7)
        if caption.endswith("(%)"):
            a.set_xticks([0, 25, 50, 75, 100] if xlim[0] == 0 else [70, 80, 90, 100])
        elif xlim[1] == 301:
            a.set_xticks([0, 64, 128, 192, 256])
        else:
            a.xaxis.set_major_locator(MaxNLocator(nbins=4))


def chart38():
    out = read("38_outcomes")
    exact = read("38_exact")
    dv = read("38_contrasts")

    def scope(df, task, mode):
        return df[(df.task == task) & (df["mode"] == mode)].set_index("rule")

    f = panel(
        "Can all seven species be evaluated on the same draw?",
        "A success requires every task to finish under one scheduled outer layout. The two panels use the same 256 whole-animal draws.",
        "The fixed logistic reference requires only the outer fits. Repeated validation requires all five inner partitions. Larger counts mean fewer failed draws.",
    )
    twins(
        f,
        [scope(out, BOTH, m).loc[ALL].successful for m in MODES],
        LABELS,
        (0, 301),
        "Successful draws out of 256",
        MLABEL,
        fmt=".0f",
        baseline=0,
    )
    save(f, "01_completion")
    f = panel(
        "Which tasks limit the optimized design?",
        "Exact probabilities under the scheduled mix of outer layouts, derived after the first refits. Only original animals and labels enter the calculation.",
        "The seven-species row requires simultaneous success. Neither UK task enters that calculation. A displayed 100.00% can conceal a small probability of failure.",
    )
    ts = SPEC + [BOTH] + UK
    twins(
        f,
        [
            exact[(exact.rule == OPT) & (exact["mode"] == m)]
            .set_index("task")
            .loc[ts]
            .rate
            * 100
            for m in MODES
        ],
        SHORT + ["All seven"] + PANEL_NAMES,
        (68, 108),
        "Feasibility (%)",
        MLABEL,
        baseline=68,
    )
    save(f, "02_exact")
    f = panel(
        "The rules can succeed on different samples",
        "Each row partitions all 256 draws for the seven-species benchmark. A failed task blocks the aggregate score for that rule.",
        "A prediction difference is defined only on the common successful draws in teal. Comparators that require the same label coverage can share a denominator.",
    )
    names = [G, "StratifiedGroupKFold", "Balance", "LeaveOneOut", EXTRA]
    cats = ["both", "only_optimized", "only_rule", "neither"]
    styles = [
        (TEAL, "Both"),
        (BLUE, "Optimized only"),
        (RUST, "Comparator only"),
        (GREY, "Neither"),
    ]
    a = rows(
        f,
        [
            v
            for v in [
                "GroupKFold",
                "StratifiedGroupKFold",
                "Balance only",
                "Leave one out",
                "Fixed logistic",
            ]
            for _ in [0]
        ],
        (0, 256),
        "Draw count for each design   ·   top bar rebuilt, bottom bar preserved",
        (0.23, 0.19, 0.712, 0.542),
    )
    a.set_xticks([0, 64, 128, 192, 256])
    for j, m in enumerate(MODES):
        q = scope(out, BOTH, m).loc[names]
        left = np.zeros(5)
        for col, (color, _) in zip(cats, styles):
            v = q[col].to_numpy()
            a.barh(
                np.arange(5) + j * 0.365 - 0.18, v, left=left, color=color, height=0.31
            )
            for i, (l, n) in enumerate(zip(left, v)):
                if n >= 17:
                    a.text(
                        l + n / 2,
                        i + j * 0.365 - 0.18,
                        str(n),
                        ha="center",
                        va="center",
                        color="white",
                        fontsize=8.7,
                        weight="bold",
                    )
            left += v
        assert (left == q.attempts.to_numpy()).all()
    legend(a, [(c, v, "s") for c, v in styles])
    save(f, "03_paired_support")
    st = read("38_selection")
    f = panel(
        "Which selections change after full retraining?",
        "A change means a different model or cutoff in a nonempty outer test compared with that layout’s original choice.",
        "Only successful task fits contribute here. Shares are pooled across seven species and outer decisions. Shared animals make these decisions dependent.",
    )
    pairs = [
        st[st.task.isin(SPEC) & (st["mode"] == m)]
        .groupby("rule")[["decisions", "changed"]]
        .sum()
        .loc[RULES]
        for m in MODES
    ]
    twins(
        f,
        [100 * d.changed / d.decisions for d in pairs],
        NAMES,
        (0, 105),
        "Changed choices (%)",
        MLABEL,
        fmt=".1f",
        baseline=0,
    )
    save(f, "04_selection")
    compare = RULES[1:] + [EXTRA]
    labs = NAMES[1:] + [EXTRA]

    def contrast(task, metric, mode):
        return scope(dv[dv.metric == metric], task, mode)

    for figid, metric, title, desc, base in [
        (
            5,
            "unit_f1",
            "Macro F1 after selecting and fitting again",
            "Macro F1 difference (points)   ·   higher favors optimized",
            100,
        ),
        (
            6,
            "unit_brier",
            "Probability error after selecting and fitting again",
            "Summed Brier loss difference   ·   lower favors optimized",
            1,
        ),
    ]:
        f = panel(
            title,
            "Optimized minus comparator, equal weights for animals and species. Dots show medians. Lines span the middle 95% of matched draws.",
            "The paired sample size appears beside each line. Quantiles are conditional on joint success and exclude failed draws. These are descriptive ranges.",
        )
        ds = [contrast(BOTH, metric, m).loc[compare] for m in MODES]
        lim = max(max(z.hi.max(), -z.lo.min()) for z in ds) * base
        for j, d in enumerate(ds):
            a = rows(
                f,
                labs if not j else [""] * 8,
                (-lim * 1.05, lim * 1.35),
                "",
                (0.222 + j * 0.39, 0.225, 0.342, 0.52),
            )
            a.set_title(MLABEL[j])
            zero(a)
            a.xaxis.set_major_locator(MaxNLocator(4))
            c = [TEAL, BLUE][j]
            for i, r in enumerate(d.itertuples()):
                assert r.matched >= 100
                a.hlines(i, r.lo * base, r.hi * base, lw=2.25, color=c)
                a.scatter(r.median * base, i, c=c, s=60, ec="white", zorder=3)
                label(a, r.hi * base, i, str(r.matched), c)
        f.text(0.57, 0.107, desc, ha="center", color=MUTED)
        save(f, f"{figid:02d}_" + metric)
    f = panel(
        "How much variation does a fixed prediction miss?",
        "Each pair uses the same held-out animals and their multiplicities. Lines span the middle 95% of differences in animal-weighted macro F1.",
        "The fixed-prediction calculation retains the archived choices. Every full refit reruns feature ranking, scaling, model selection, cutoff selection and fitting.",
    )
    refs = [G, "Balance", "LeaveOneOut", EXTRA]
    ds = [contrast(BOTH, "unit_f1", m).loc[refs] for m in MODES]
    lim = (
        max(
            max(v[["hi", "frozen_hi"]].max().max(), -v[["lo", "frozen_lo"]].min().min())
            for v in ds
        )
        * 105
    )
    for j, d in enumerate(ds):
        a = rows(
            f,
            ["GroupKFold", "Balance only", "Leave one out", EXTRA]
            if not j
            else [""] * 4,
            (-lim, lim),
            "Optimized minus comparator (points)",
            (0.205 + j * 0.402, 0.189, 0.351, 0.5),
        )
        a.set_title(MLABEL[j])
        zero(a)
        for k, (prefix, c) in enumerate([("", TEAL), ("frozen_", GREY)]):
            pos = np.arange(4) + k * 0.29 - 0.145
            a.hlines(
                pos, d[prefix + "lo"] * 100, d[prefix + "hi"] * 100, color=c, lw=2.4
            )
            a.scatter(
                d[prefix + "median"] * 100, pos, color=c, s=55, ec="white", zorder=3
            )
    f.text(0.206, 0.77, "●  Full refit", color=TEAL, weight="bold")
    f.text(0.39, 0.77, "●  Fixed predictions", color=MUTED, weight="bold")
    save(f, "07_reweighting")
    f = panel(
        "Do gains depend on the species?",
        "Optimized minus GroupKFold after rebuilding. Each animal has equal total weight. The seven-species average requires both rules to work in all tasks.",
        "Dots show paired medians and lines show central 95% ranges. n counts eligible draws. Ranges across species are descriptive and have no multiplicity adjustment.",
    )
    d = (
        dv[(dv["mode"] == "rebuild") & (dv.metric == "unit_f1") & (dv.rule == G)]
        .set_index("task")
        .loc[SPEC + [BOTH]]
    )
    assert d.matched.min() >= 100
    a = rows(
        f,
        SHORT + [BOTH],
        (d.lo.min() * 100 - 1, d.hi.max() * 100 + 4),
        "Macro F1 change (percentage points)",
        (0.21, 0.19, 0.73, 0.59),
    )
    zero(a)
    for i, r in enumerate(d.itertuples()):
        c = TEAL if i == 7 else BLUE
        a.hlines(i, r.lo * 100, r.hi * 100, color=c, lw=2)
        a.scatter(r.median * 100, i, color=c, s=72, ec="white", zorder=3)
        label(a, r.hi * 100, i, "n=" + str(r.matched), c)
    save(f, "08_species_f1")
    f = panel(
        "What changes when goat 99030 is missing?",
        "The ten-goat UK draw can omit the dominant goat. The nine-goat panel removes that animal before creating any folds or draws.",
        "The two subgroups of the ten-goat panel are conditional summaries. Nine draws from nine goats define a different experiment from ten draws conditional on absence.",
    )
    ts = ["UK paired", "UK present", "UK absent", "UK nine"]
    sub = out[out.rule == OPT].set_index(["task", "mode"])
    for j, m in enumerate(MODES):
        a = rows(
            f,
            ["UK, ten goats", "99030 present", "99030 absent", "UK, nine goats"]
            if j == 0
            else [""] * 4,
            (0, 132),
            "Successful refits (%)",
            (0.192 + 0.4 * j, 0.184, 0.351, 0.55),
        )
        a.set_title(MLABEL[j])
        a.set_xticks([0, 25, 50, 75, 100])
        for i, t in enumerate(ts):
            r = sub.loc[(t, m)]
            c = RUST if i == 2 else [TEAL, BLUE][j]
            a.barh(i, 100 * r.rate, color=c, height=0.49)
            label(a, 100 * r.rate, i, f"{int(r.successful)}/{int(r.attempts)}", c)
    save(f, "09_uk_eligibility")
    f = panel(
        "Which UK comparisons survive changes in the animal sample?",
        "Optimized minus comparator with rebuilt inner assignments. Medians and central 95% ranges use only the draws each comparison can score.",
        "The two panels share recordings. The outer tests and per-goat contributions change after removing goat 99030. Intervals do not isolate that animal’s causal effect.",
    )
    ds = [contrast(t, "unit_f1", "rebuild").loc[compare] for t in UK]
    lim = max(max(v.hi.max(), -v.lo.min()) for v in ds) * 100
    for j, d in enumerate(ds):
        a = rows(
            f,
            labs if j == 0 else [""] * 8,
            (-lim * 1.07, lim * 1.27),
            "Macro F1 change (points)",
            (0.219 + j * 0.389, 0.174, 0.34, 0.55),
        )
        a.set_title(PANEL_NAMES[j])
        zero(a)
        for i, r in enumerate(d.itertuples()):
            assert r.matched >= 100
            a.hlines(i, r.lo * 100, r.hi * 100, color=BLUE, lw=2)
            a.scatter(r.median * 100, i, c=BLUE, s=55, ec="white", zorder=3)
            label(a, r.hi * 100, i, str(r.matched), BLUE)
    save(f, "10_uk_prediction")


def chart40():
    d = read("40m_designs")
    f = panel(
        "Three UK contexts leave little room for improvement",
        "The failure event is loss of at least one training label. Counts are calculated probabilities expressed per 10,000 possible resamples.",
        "The three-fold optimizer has a small absolute advantage. Leave-one-out requires 19 or 18 inner fits. Repeated validation requires five layouts to succeed together.",
    )
    ds = [
        d[d.panel == k].set_index("rule").loc[RULES]
        for k in ["UK all", "UK without 99030"]
    ]
    mx = 10000 * max(1 - z.support.min() for z in ds)
    twins(
        f,
        [(1 - z.support) * 10000 for z in ds],
        NAMES,
        (0, mx * 1.25),
        "Expected failures per 10,000",
        ["19 goats, all screened calls", "18 goats, removing 99030"],
        fmt=".3f",
        baseline=0,
    )
    save(f, "11_multiclass")
    f = panel(
        "Similar numbers of goats can hide very different call counts",
        "The optimal UK three-fold assignment keeps all recordings of one goat together. Each panel uses the same assignment.",
        "Each recording belongs to one context. A goat contributing several contexts can appear in several rows of its fold. The largest contributor is in the first fold.",
    )
    c = read("40m_carriers").query('panel=="UK all" and rule=="Optimized"')
    for j, v in enumerate(["validation_ids", "validation_calls"]):
        a = rows(
            f,
            ["Isolation", "Frustration", "Anticipation"] if j == 0 else [""] * 3,
            (0, 7.5 if not j else 184),
            "Goats" if not j else "Recordings",
            (0.186 + 0.403 * j, 0.185, 0.349, 0.51),
        )
        a.set_title(["Distinct goats in validation", "Calls in validation"][j])
        a.xaxis.set_major_locator(MaxNLocator(5, integer=True))
        for k, col in enumerate([RUST, BLUE, TEAL]):
            data = (
                c[c.fold == k]
                .set_index("context")
                .loc[["ShortIsolation", "FoodFrustration", "FoodAnticipation"], v]
            )
            for i, val in enumerate(data):
                yy = i + (k - 1) * 0.235
                a.barh(yy, val, color=col, height=0.195)
                label(a, val, yy, str(val), col)
    for i, col in enumerate([RUST, BLUE, TEAL]):
        f.text(0.187 + i * 0.158, 0.766, f"■  Fold {i + 1}", weight="bold", color=col)
    save(f, "12_goats_and_calls")
    f = panel(
        "Even the least common Italian label has 50 source groups",
        "Shown for the certified three-fold design. For each label the smaller count is the minimum retained across the three training sets.",
        "VOCAPRA has 849 linked recording groups. One mixed group carries two labels. These source counts cannot identify the number of independent animals.",
    )
    d = (
        read("40i_labels")
        .query('rule=="Certified three-fold"')
        .sort_values("groups", ascending=False)
    )
    a = rows(
        f,
        list(d.label),
        (0, 215),
        "Distinct linked recording groups",
        (0.282, 0.18, 0.65, 0.56),
    )
    for i, r in enumerate(d.itertuples()):
        a.barh(i, r.groups, color=PALE, height=0.66)
        a.barh(i, r.min_train, color=TEAL, height=0.48)
        label(a, r.min_train, i, str(r.min_train), "white", -5)
        label(a, r.groups, i, str(r.groups))
    legend(a, [(TEAL, "Minimum in training", "s"), (PALE, "All available groups", "s")])
    save(f, "13_italian_support")
    f = panel(
        "Class loss is rare across all four Italian layouts",
        "The horizontal axis uses a logarithmic scale because these exact failure probabilities are very small. Lower values indicate higher feasibility.",
        "The original five-fold design uses a larger training proportion. Neither low failure risk nor balanced groups establish generalization to an unfamiliar goat.",
    )
    d = read("40i_designs").sort_values("failure")
    a = rows(
        f,
        d.rule,
        (1e-17, 1e-13),
        "Probability of missing at least one training class",
        (0.238, 0.197, 0.68, 0.58),
    )
    a.set_xscale("log")
    a.minorticks_off()
    for i, r in enumerate(d.itertuples()):
        col = TEAL if r.rule == "Certified three-fold" else BLUE
        a.scatter(r.failure, i, color=col, s=98, zorder=3)
        label(a, r.failure, i, f"{r.failure:.3g}", col, 10)
    save(f, "14_italian_risk")
    f = panel(
        "A mean over tasks can hide failures of the complete analysis",
        "Fixed layouts under animal resampling. The left side averages 21 individual probabilities. The right side requires all 21 on the same draws.",
        "Each of seven species has three layouts. Animal samples are independent between species and shared across layouts of the same species.",
    )
    x = read("40h_within").query("joint==0").set_index("rule").loc[ALL]
    twins(
        f,
        [100 * x.single_mean, 100 * x.fixed],
        LABELS,
        (0, 129),
        "Exact feasibility (%)",
        ["Mean across tasks and layouts", "All seven species and all layouts"],
        colors=[BLUE, TEAL],
        baseline=0,
    )
    save(f, "15_joint")
    f = panel(
        "Successful samples can underrepresent a species",
        "Sample seven species with replacement, then draw animals within each selected species. Each represented species must support all three layouts.",
        "The inclusion probability before conditioning is 66.01% per species. The shift is a property of the resampling scheme on these records.",
    )
    q = read("40h_species").query("joint==0")
    u = q[q.rule == G].set_index("task").loc[SPEC]
    w = q[q.rule == OPT].set_index("task").loc[SPEC]
    low = min(u.inclusion_given_pass.min(), w.inclusion_given_pass.min()) * 100 - 1
    a = rows(
        f,
        SHORT,
        (low, 68.7),
        "Probability of inclusion among successful samples (%)",
        (0.202, 0.195, 0.718, 0.545),
    )
    a.axvline(u.inclusion.iloc[0] * 100, color=MUTED, ls="--", lw=1)
    for j, (col, v) in enumerate([(TEAL, w), (BLUE, u)]):
        for i, x in enumerate(v.inclusion_given_pass * 100):
            yy = i + (j - 0.5) * 0.31
            a.scatter(x, yy, s=42, color=col, zorder=3)
            if i == 4:
                label(a, x, yy, f"{x:.2f}", col, 7)
    legend(
        a,
        [
            (TEAL, "Optimized", "o"),
            (BLUE, G, "o"),
            (MUTED, "Unconditional inclusion", "|"),
        ],
    )
    save(f, "16_representation")
    f = panel(
        "How coordinated inner pairs protect a pooled analysis",
        "Each row holds out one entire species. Each colored pair forms one inner validation fold among the other six species.",
        "Each pair of species appears in one of seven distinct triples. The held-out species plus one inner pair identifies a triple removed from a training set.",
    )
    x = read("40h_systems").query("design=='Cover01'").iloc[0]
    a = f.add_axes([0.20, 0.17, 0.748, 0.565])
    a.set(xticks=range(7), yticks=range(7), xlim=(-0.5, 6.5), ylim=(6.5, -0.5))
    a.set_xticklabels(
        ["Cattle", "Goat", "Horse", "Pig", "Przewalski’s", "Sheep", "Wild boar"],
        fontsize=9,
    )
    a.set_yticklabels(SHORT)
    a.xaxis.tick_top()
    a.spines["bottom"].set_visible(False)
    for h in range(7):
        row = x["out_" + str(h)].split()
        for l in range(7):
            j = -1 if l == h else next(idx for idx, m in enumerate(row) if str(l) in m)
            a.add_patch(
                plt.Rectangle(
                    (l - 0.485, h - 0.46),
                    0.97,
                    0.92,
                    color=[TEAL, BLUE, "#654b89", PALE][j],
                    lw=0,
                )
            )
            a.text(
                l,
                h,
                "Outer test" if j < 0 else "Pair " + str(j + 1),
                color=NAVY if j < 0 else "white",
                va="center",
                ha="center",
                weight="bold",
                fontsize=9.2,
            )
    save(f, "17_pairs")
    f = panel(
        "Coordinating the pairs reduces failures when species repeat",
        "Pooled valence task with whole species held out. The comparison uses the same seven observed species and the same two-stage sampling rule.",
        "Selecting three distinct species occurs in 7.68% of draws. Leaving one species out inside requires six fits per candidate. The other methods require three.",
    )
    names = ["Coordinated", "Balance", "Independent", "LeaveOneOut"]
    p0 = read("40h_pooled").set_index("rule").loc[names]
    p1 = read("40h_occupancy").query("distinct==3").set_index("rule").loc[names]
    twins(
        f,
        [100 * p0.redraw, 100 * p1.given_count],
        ["Coordinated pairs", "Call balance", "Independent pairs", "Leave one out"],
        (0, 126),
        "Exact feasibility (%)",
        ["All species draws", "Exactly three species present"],
        baseline=0,
    )
    save(f, "18_pooled")


def gallery():
    assert len(TITLES) == 18
    lines = [
        "# Full refitting and multiclass validation",
        "",
        "[13-page report](../Goat_Vocalization_Phases_38_40.pdf) · [Study overview](../README.md) · [Numerical tables](../tables/)",
        "",
    ]
    for i, (key, title) in enumerate(TITLES.items(), 1):
        groups = {
            1: "38 · Joint feasibility and changes in model choice",
            5: "38 · Matched predictions and reweighting",
            9: "38 · UK isolation and frustration",
            11: "40 · Three UK and eight Italian contexts",
            15: "40 · Animal and species hierarchies",
        }
        if i in groups:
            lines.extend(["## " + groups[i], ""])
        lines.extend(
            [
                f"### {i:02d} · {title}",
                "",
                f"[Vector PDF]({key}.pdf) · [Full-size image]({key}.png)",
                "",
                f"![{title}]({key}.png)",
                "",
            ]
        )
    (P / "README.md").write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    chart38()
    chart40()
    gallery()
