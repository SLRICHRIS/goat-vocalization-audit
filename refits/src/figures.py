"""Render all figures from the measured scores, inputs and analytic support counts."""

import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter

sys.path.insert(0, str(Path("audit/src").resolve()))
import selection as s

T = Path("refits/tables")
P = Path("refits/figures")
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


def entry():
    d = pd.read_csv("extension/tables/species_features.csv").query("kept")
    cnt = (
        d.groupby(["species", "animal_id"])
        .valence.nunique()
        .groupby(level=0)
        .agg(["size", lambda x: (x == 2).sum()])
        .loc[SPEC]
    )
    cnt.columns = ["total", "paired"]
    assert (cnt.total.sum(), cnt.paired.sum(), len(d)) == (167, 104, 2592)
    calls = d.groupby("species").size().loc[SPEC]
    f = panel(
        "Who contributes to the seven-species comparison?",
        "All 167 screened animals enter the valence analysis. Each species contributes the same weight to the final comparison.",
        "A single-label animal can contribute to a pooled score. Its own calls cannot identify a within-animal change.",
    )
    y = np.arange(7)
    a, b = f.add_axes([0.21, 0.18, 0.35, 0.545]), f.add_axes([0.66, 0.18, 0.286, 0.545])
    a.barh(y, cnt.total, color=PALE, height=0.56)
    a.barh(y, cnt.paired, color=TEAL, height=0.56)
    a.set(yticks=y, yticklabels=SHORT, ylim=(6.6, -0.6), xlim=(0, 39))
    a.set_title("Animals with both labels / all animals")
    b.set(yticks=[], ylim=(6.6, -0.6), xlim=(0, 850))
    b.barh(y, calls, color=BLUE, height=0.56)
    b.set_title("Recorded calls")
    for i, (n, k, v) in enumerate(zip(cnt.total, cnt.paired, calls)):
        a.text(n + 0.55, i, f"{k} / {n}", va="center", fontsize=9.8)
        b.text(v + 12, i, str(v), va="center", fontsize=9.8)
    for ax in [a, b]:
        grid(ax)
    save(f, "01_animals")
    exact = (
        read("support_exact")
        .query("design=='fixed' and reps=='all' and condition=='any'")
        .set_index("task")
        .loc[SPEC + [BOTH]]
    )
    f = panel(
        "One incomplete species can prevent a pooled comparison",
        "A complete draw requires both selection rules to be trainable in every required fold of all three partitions.",
        "Exact probability uses the observed animal IDs and fixed folds. The count is the number supported among 256 attempted draws.",
    )
    a = f.add_axes([0.215, 0.165, 0.49, 0.595])
    y = np.arange(8)
    a.axhspan(6.5, 7.5, color=TINT)
    a.barh(y, 100 * exact.probability, color=[TEAL] * 7 + [NAVY], height=0.53)
    a.scatter(
        exact.supported / 2.56,
        y,
        marker="D",
        color=RUST,
        edgecolor="white",
        s=42,
        zorder=4,
    )
    a.set(yticks=y, yticklabels=SHORT + ["All seven"], xlim=(0, 102), ylim=(7.5, -0.5))
    a.xaxis.set_major_formatter(PercentFormatter(100))
    grid(a)
    for pos, head in [(1.21, "Exact"), (1.45, "Supported")]:
        a.text(
            pos,
            1.025,
            head,
            ha="right",
            transform=a.transAxes,
            color=MUTED,
            weight="bold",
        )
    for j, row in enumerate(exact.itertuples()):
        a.text(
            1.21,
            j,
            f"{row.probability:.2%}",
            va="center",
            ha="right",
            transform=a.get_yaxis_transform(),
            weight="bold",
        )
        a.text(
            1.45,
            j,
            f"{row.supported} / 256",
            va="center",
            ha="right",
            transform=a.get_yaxis_transform(),
            color=RUST,
        )
    save(f, "02_exact_support")


def animals():
    _, y, g, _, _, ids, _ = s.data(s.UK)
    outer, folds = s.partition(s.UK, s.SPLIT)
    donor = np.flatnonzero(ids == 99030).item()
    fig = panel(
        "Why the original UK folds depend on one goat",
        "Each cell counts isolation calls available to train an inner model during file-based selection. The indices start at zero.",
        "Three inner fits lose every isolation example. A sample with only outer fold 0 active has no outer training animals.",
    )
    for side, (title, include) in enumerate(
        [("Original ten goats", True), ("After excluding goat 99030", False)]
    ):
        a = fig.add_axes([0.17 + side * 0.47, 0.20, 0.30, 0.52])
        arr = np.zeros((4, 3), int)
        for f, masks in enumerate(folds):
            z = outer != f
            for k in range(3):
                arr[f, k] = np.sum(
                    (masks["file"] != k) & (y[z] == 1) & ((g[z] != donor) | include)
                )
        a.set_title(title)
        a.set(
            xticks=range(3),
            xticklabels=[f"Inner {x}" for x in range(3)],
            yticks=range(4),
            yticklabels=[f"Outer {x}" for x in range(4)],
            ylim=(3.5, -0.5),
            xlim=(-0.5, 2.5),
        )
        assert include or (arr == 0).sum() == 3
        for (r, k), v in np.ndenumerate(arr):
            color = RUST if v == 0 else (TEAL if v >= 30 else TINT)
            a.add_patch(plt.Rectangle((k - 0.49, r - 0.48), 0.98, 0.96, color=color))
            a.text(
                k,
                r,
                str(v),
                va="center",
                ha="center",
                color="white" if v == 0 or v >= 30 else NAVY,
                fontsize=13,
                weight="bold",
            )
    save(fig, "07_missing_isolation")
    exact = (
        read("support_exact")
        .query("task=='UK paired'")
        .set_index(["design", "condition"])
    )
    f = panel(
        "Rebuilding folds restores the ability to train",
        "The first UK split was held fixed in A27. The redesigned analysis holds out one active goat at a time, inside and outside.",
        "Observed counts are feasible draws. The exact probabilities include rare compositions with too few animals to train.",
    )
    a = f.add_axes([0.265, 0.17, 0.44, 0.56])
    keys = [
        ("fixed", "any"),
        ("fixed", "absent"),
        ("rebuilt", "any"),
        ("rebuilt", "absent"),
        ("remove99030", "any"),
    ]
    d = exact.loc[keys]
    y = [0, 1, 2.6, 3.6, 5.2]
    a.barh(y, d.probability * 100, height=0.55, color=[RUST, RUST, TEAL, TEAL, BLUE])
    a.set(
        yticks=y,
        yticklabels=[
            "Original · all draws",
            "Original · donor absent",
            "Rebuilt · all draws",
            "Rebuilt · donor absent",
            "Remove donor, rebuild",
        ],
        ylim=(5.9, -0.7),
        xlim=(0, 101),
    )
    grid(a)
    a.xaxis.set_major_formatter(PercentFormatter(100))
    for i, row in zip(y, d.itertuples()):
        a.text(
            1.245,
            i,
            f"{row.probability:.4%}",
            va="center",
            ha="right",
            transform=a.get_yaxis_transform(),
            weight="bold",
        )
        a.text(
            1.5,
            i,
            f"{row.supported} / {row.attempted}",
            va="center",
            ha="right",
            transform=a.get_yaxis_transform(),
        )
    for x, k in [(1.245, "Exact"), (1.5, "Observed")]:
        a.text(
            x, 1.02, k, ha="right", weight="bold", color=MUTED, transform=a.transAxes
        )
    save(f, "08_rebuilt")
    d = (
        read("32_scores")
        .query("weight=='animal' and design!='all'")
        .set_index(["design", "policy"])
    )
    f = panel(
        "How well do models score on the same nine goats?",
        "The outer test animals and their 69 calls are identical. We varied whether goat 99030 was in the training pool.",
        "Each goat has the same total evaluation weight. The constant rule assigns equal probabilities and breaks ties toward frustration.",
    )
    for j, (measure, name) in enumerate(
        [
            ("f1", "Macro F1"),
            ("recall_isolation", "Isolation recall"),
            ("recall_frustration", "Frustration recall"),
        ]
    ):
        a = f.add_axes([0.187 + 0.27 * j, 0.22, 0.222, 0.452])
        a.set_title(name)
        for i, p in enumerate(M):
            v = [100 * d.loc[(z, p), measure] for z in ["without", "with"]]
            a.plot(v, [i, i], color=GREY, lw=1.8)
            a.scatter(
                v[1],
                i,
                s=66,
                facecolors="white",
                edgecolors=BLUE,
                linewidths=1.6,
                zorder=3,
            )
            a.scatter(v[0], i, s=33, c=TEAL, zorder=4)
            a.text(
                v[0],
                i - 0.23,
                f"{v[0]:.1f}",
                ha="center",
                fontsize=9.5,
                color=TEAL,
                weight="bold",
            )
        a.set(
            xticks=[0, 25, 50, 75, 100],
            yticks=np.arange(4),
            yticklabels=ML if j == 0 else [],
            ylim=(3.46, -0.60),
            xlim=(-7, 107),
        )
        grid(a)
    f.legend(
        handles=[
            marker(TEAL, "Without 99030 · values shown in %"),
            Line2D(
                [0],
                [0],
                marker="o",
                markerfacecolor="white",
                markeredgecolor=BLUE,
                lw=0,
                label="With 99030 in training",
            ),
        ],
        loc="lower center",
        bbox_to_anchor=(0.54, 0.081),
        frameon=False,
        ncol=2,
    )
    save(f, "09_same_goats")
    df = (
        read("32_animals")
        .query("design=='without' and policy=='strict'")
        .sort_values("animal")
    )
    f = panel(
        "Four of nine goats have only one isolation recording",
        "Observed calls and class-specific recall for the whole-goat selector, excluding 99030. Each goat was tested once.",
        "A single correct decision can move an individual’s recall from 0% to 100%. Observations within each row share a caller.",
    )
    assert (df.isolation == 1).sum() == 4
    y = np.arange(len(df))
    a = f.add_axes([0.125, 0.17, 0.315, 0.55])
    a.barh(y, df.isolation, color=TEAL, height=0.57)
    a.barh(y, df.frustration, color=BLUE, height=0.57, left=df.isolation)
    a.set(
        yticks=y,
        yticklabels=[str(x) for x in df.animal],
        ylim=(8.55, -0.55),
        xlim=(0, 19),
        xticks=[0, 3, 6, 9, 12, 15, 18],
    )
    a.set_title("Recorded calls by goat")
    for i, row in enumerate(df.itertuples()):
        for value, start in [(row.isolation, 0), (row.frustration, row.isolation)]:
            a.text(
                start + value / 2,
                i,
                str(value),
                ha="center",
                va="center",
                fontsize=9,
                color="white",
                weight="bold",
            )
    b = f.add_axes([0.55, 0.17, 0.39, 0.55])
    b.set(yticks=[], ylim=(8.55, -0.55), xlim=(-4, 104), xticks=[0, 25, 50, 75, 100])
    b.set_title("Recall within each goat")
    for i in y:
        b.hlines(i, 0, 100, color=PALE, lw=1)
    b.scatter(df.recall_isolation * 100, y - 0.105, c=TEAL, s=40, zorder=4)
    b.scatter(
        df.recall_frustration * 100, y + 0.105, c=BLUE, marker="s", s=33, zorder=4
    )
    b.xaxis.set_major_formatter(PercentFormatter(100))
    grid(b)
    f.legend(
        handles=[marker(TEAL, "Isolation"), marker(BLUE, "Frustration", "s")],
        loc="upper right",
        bbox_to_anchor=(0.96, 0.811),
        frameon=False,
        ncol=2,
    )
    save(f, "10_individuals")


def interval(ax, y, lo, md, hi, color, m="o"):
    ax.hlines(y, lo, hi, color=color, lw=2.2)
    ax.plot(md, y, m, ms=6.5, mec="white", mew=0.65, color=color, zorder=3)


def transfers():
    a = read("31_ranges")
    d = (
        a.query("metric=='f1' and weight=='unit' and method=='refit'")
        .set_index("task")
        .loc[SPEC + [BOTH]]
    )
    f = panel(
        "How much does animal-based selection help?",
        "Change in animal-weighted macro F1 on unseen animals, in percentage points. Each species uses its own supported draws.",
        "Dots show the original score difference. Lines show the central 95% of full refits. The pooled row requires all seven species.",
    )
    ax = f.add_axes([0.22, 0.17, 0.46, 0.57])
    ax.axhspan(6.5, 7.5, color=TINT)
    grid(ax)
    zero(ax)
    for i, row in enumerate(d.itertuples()):
        interval(
            ax,
            i,
            100 * row.lo,
            100 * row.observed,
            100 * row.hi,
            TEAL if i < 7 else NAVY,
        )
        ax.text(
            1.065,
            i,
            f"{100 * row.observed:+.2f}",
            transform=ax.get_yaxis_transform(),
            va="center",
            ha="left",
            weight="bold",
        )
        ax.text(
            1.525,
            i,
            f"{100 * row.lo:+.1f} to {100 * row.hi:+.1f}",
            transform=ax.get_yaxis_transform(),
            va="center",
            ha="right",
        )
    for u, msg, align in [(1.065, "Observed", "left"), (1.525, "Refit range", "right")]:
        ax.text(
            u, 1.04, msg, transform=ax.transAxes, weight="bold", color=MUTED, ha=align
        )
    ax.set(ylim=(7.5, -0.5), yticks=np.arange(8), yticklabels=SHORT + ["All seven"])
    save(f, "03_species_refits")
    b = read("31_paired", True).query("task=='Seven species'").set_index("draw")
    orig = b.loc[-1]
    b = b.drop(index=-1)
    f = panel(
        "Frozen predictions and full retraining on the same animals",
        f"The same {len(b)} complete draws are scored twice. Each dot in the right panel is one matched draw. Both axes use macro F1 points.",
        "Retraining repeats preprocessing, model fitting and selection. The diagonal represents equal changes under both calculations.",
    )
    x, y = 100 * b.frozen_unit_f1, 100 * b.refit_unit_f1
    lo = np.floor(min(x.min(), y.min()) - 1)
    hi = np.ceil(max(x.max(), y.max()) + 1)
    u, v = f.add_axes([0.10, 0.21, 0.38, 0.48]), f.add_axes([0.62, 0.21, 0.32, 0.48])
    u.set_title("Strict minus file selection")
    for col, txt, c in [(x, "Frozen", BLUE), (y, "Refitted", TEAL)]:
        u.step(
            np.sort(col),
            np.arange(1, len(col) + 1) / len(col),
            where="post",
            color=c,
            lw=2.25,
            label=txt,
        )
    u.set(
        xlim=(lo, hi),
        ylim=(0, 1.015),
        xlabel="Change in macro F1",
        ylabel="Cumulative share",
    )
    u.yaxis.set_major_formatter(PercentFormatter(1))
    u.legend(loc="lower right", frameon=False)
    zero(u)
    v.set_title("Matched changes")
    v.scatter(x, y, s=17, color=TEAL, alpha=0.58, linewidths=0)
    v.plot([lo, hi], [lo, hi], ls="--", c=GREY, lw=1)
    v.axhline(0, c=PALE, zorder=0)
    v.axvline(0, c=PALE, zorder=0)
    v.set(
        xlim=(lo, hi), ylim=(lo, hi), xlabel="Frozen predictions", ylabel="Full refits"
    )
    save(f, "04_frozen")
    f = panel(
        "One animal, one vote changes the comparison",
        "Pooled performance over the seven species. Positive macro F1 changes favour whole-animal selection. Negative loss changes favour it.",
        "Lines show the central 95% of supported retraining results. Dots mark the original differences. Brier loss sums both classes.",
    )
    for i, (measure, title, mult) in enumerate(
        [
            ("f1", "Change in macro F1, points", 100),
            ("brier", "Change in Brier loss", 1),
        ]
    ):
        ax = f.add_axes([0.203 + i * 0.422, 0.22, 0.324, 0.473])
        grid(ax)
        zero(ax)
        ax.set_title(title)
        for k, (h, color) in enumerate(
            zip(["unit", "call", "unit_minus_call"], [TEAL, BLUE, RUST])
        ):
            line = a[
                (a.task == BOTH)
                & (a.metric == measure)
                & (a.weight == h)
                & (a.method == "refit")
            ].iloc[0]
            interval(ax, k, mult * line.lo, mult * line.observed, mult * line.hi, color)
            ax.text(
                line.observed * mult,
                k - 0.22,
                f"{line.observed * mult:+.2f}" if i == 0 else f"{line.observed:+.4f}",
                fontsize=10,
                ha="center",
                weight="bold",
                color=color,
            )
        ax.set(
            yticks=range(3),
            yticklabels=["Animal weights", "Call weights", "Animal − call"]
            if i == 0
            else [],
            ylim=(2.45, -0.55),
        )
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.margins(x=0.15)
    save(f, "05_weighting")
    f = panel(
        "Which species affect the pooled estimate?",
        "Each row omits one species from the average. The right panel keeps all 256 attempts and shows how many comparisons were unavailable.",
        "The left panel uses the original scores. Missing cells on the right limit the coverage of a seven-species refit summary.",
    )
    ax = f.add_axes([0.214, 0.20, 0.265, 0.51])
    drop = (
        read("31_omit_species").query("weight=='unit'").set_index("omitted").loc[SPEC]
    )
    grid(ax)
    zero(ax)
    ax.axvline(orig.refit_unit_f1 * 100, color=RUST, ls="--")
    ax.scatter(drop.observed * 100, np.arange(7), color=TEAL, s=49, zorder=3)
    ax.set(
        yticks=np.arange(7),
        yticklabels=SHORT,
        ylim=(6.6, -0.6),
        xlabel="Macro F1 change, points",
    )
    ax.set_title("Excluded from average")
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.legend(
        handles=[Line2D([0], [0], ls="--", color=RUST, label="All seven")],
        loc="lower right",
        frameon=False,
        fontsize=9,
    )
    ax = f.add_axes([0.60, 0.20, 0.34, 0.51])
    n = (
        read("31_envelopes", True)
        .query("weight=='unit' and metric=='f1'")
        .missing.value_counts()
        .sort_index()
    )
    ax.bar(
        n.index, n.values, color=[TEAL if i == 0 else BLUE for i in n.index], width=0.62
    )
    ax.set(
        ylim=(0, n.max() * 1.22),
        xticks=n.index,
        xlabel="Missing cells out of 21",
        ylabel="Draws",
    )
    ax.set_title("Species × partition failures")
    for k, v in n.items():
        ax.text(k, v + 4, str(v), ha="center", weight="bold")
    save(f, "06_species_sensitivity")


def stress():
    d = read("32_ranges")
    q = d.query("policy=='strict-file' and metric=='f1'").set_index(
        ["design", "subset"]
    )
    keys = [
        ("old", "shared"),
        ("all", "shared"),
        ("all", "recovered"),
        ("all", "full"),
        ("without", "full"),
    ]
    names = [
        "Original · shared",
        "Rebuilt · shared",
        "Rebuilt · recovered",
        "Rebuilt · all",
        "Donor removed",
    ]
    f = panel(
        "Recovering failed draws changes who is evaluated",
        "Animal-weighted macro F1 points from selecting by goat rather than by file. The same 165 draws support both original and rebuilt folds.",
        "Each dot is a median and the lines show the central 95%. Recovered draws failed the original split. Comparisons share observations.",
    )
    ax = f.add_axes([0.245, 0.185, 0.465, 0.55])
    grid(ax)
    zero(ax)
    for i, key in enumerate(keys):
        row = q.loc[key]
        interval(
            ax,
            i,
            100 * row.lo,
            100 * row["median"],
            100 * row.hi,
            [GREY, BLUE, BLUE, TEAL, RUST][i],
        )
        ax.text(
            1.1,
            i,
            str(int(row.n)),
            transform=ax.get_yaxis_transform(),
            va="center",
            ha="right",
        )
        ax.text(
            1.49,
            i,
            f"{100 * row.lo:+.1f} to {100 * row.hi:+.1f}",
            transform=ax.get_yaxis_transform(),
            va="center",
            ha="right",
        )
    for x, t in [(1.1, "Draws"), (1.49, "95% range")]:
        ax.text(
            x, 1.045, t, transform=ax.transAxes, weight="bold", ha="right", color=MUTED
        )
    ax.set(
        yticks=range(5),
        yticklabels=names,
        ylim=(4.6, -0.6),
        xlabel="Change in macro F1, points",
    )
    save(f, "11_recovered")
    f = panel(
        "What changes when goat 99030 is in training?",
        "Each comparison holds the other test goats fixed. Scores are for the same recipients with minus without 99030 in the training pool.",
        "Dots mark the nine-goat estimate. Ranges use the 167 resamples containing 99030. Higher recall helps, while lower loss helps.",
    )
    tab = read("32_scores").query("weight=='animal'").set_index(["design", "policy"])
    for i, (measure, title, z) in enumerate(
        [
            ("f1", "Macro F1, points", 100),
            ("recall_isolation", "Isolation recall, points", 100),
            ("brier", "Brier loss", 1),
        ]
    ):
        ax = f.add_axes([0.181 + i * 0.268, 0.245, 0.221, 0.44])
        ax.set_title(title)
        grid(ax)
        zero(ax)
        for j, p in enumerate(M[:3]):
            tt = d.query(
                "design=='difference' and subset=='present' and policy==@p and metric==@measure"
            ).iloc[0]
            value = (
                tab.loc[("with", p), measure] - tab.loc[("without", p), measure]
            ) * z
            interval(ax, j, z * tt.lo, value, z * tt.hi, COL[j])
            ax.text(
                value,
                j - 0.22,
                f"{value:+.1f}" if z > 1 else f"{value:+.3f}",
                ha="center",
                color=COL[j],
                weight="bold",
                fontsize=9.5,
            )
        ax.set(
            yticks=range(3), yticklabels=ML[:3] if i == 0 else [], ylim=(2.46, -0.61)
        )
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.margins(x=0.13)
    save(f, "12_donor")
    f = panel(
        "Removing one more goat tests the stability of the result",
        "Each row drops one of the nine remaining goats and retrains on the other eight using nested leave-one-goat-out evaluation.",
        "The panel changes with every omission. The nine rows overlap and cannot be counted as independent replications.",
    )
    a = read("32_omissions").query("weight=='animal'").sort_values("omitted")
    for j, (measure, name) in enumerate(
        [("f1", "Macro F1"), ("recall_isolation", "Isolation recall")]
    ):
        ax = f.add_axes([0.164 + j * 0.43, 0.18, 0.355, 0.518])
        ax.set_title(name)
        for i, p in enumerate(M[:3]):
            arm = a[a.policy == p]
            ax.scatter(
                100 * arm[measure],
                np.arange(9) + (i - 1) * 0.18,
                marker=["o", "s", "^"][i],
                color=COL[i],
                s=30,
                zorder=3,
            )
        ax.set(
            yticks=range(9),
            yticklabels=arm.omitted.astype(str) if j == 0 else [],
            ylim=(8.55, -0.55),
        )
        if j == 0:
            ax.set_ylabel("Omitted goat")
        ax.xaxis.set_major_formatter(PercentFormatter(100))
        ax.xaxis.set_major_locator(MaxNLocator(5))
        grid(ax)
    f.legend(
        handles=[marker(c, lab, m) for c, lab, m in zip(COL, ML, ["o", "s", "^"])],
        frameon=False,
        ncol=3,
        loc="upper right",
        bbox_to_anchor=(0.94, 0.82),
    )
    save(f, "13_omissions")
    f = panel(
        "How far can the nine-goat scores vary?",
        "The same observations support three prediction rules and a constant probability baseline. All training excludes goat 99030.",
        "Dots show original scores. The lines span the middle 95% of 256 animal resamples. A Brier loss below 0.5 beats the constant baseline.",
    )
    for i, (measure, title, z) in enumerate(
        [("f1", "Macro F1, %", 100), ("brier", "Brier loss", 1)]
    ):
        ax = f.add_axes([0.188 + 0.426 * i, 0.204, 0.33, 0.493])
        ax.set_title(title)
        grid(ax)
        if i == 1:
            ax.axvline(0.5, color=NAVY, ls="--", lw=1.1)
        for j, p in enumerate(M):
            tt = d.query(
                "design=='without' and subset=='full' and policy==@p and metric==@measure"
            ).iloc[0]
            val = tab.loc[("without", p), measure] * z
            interval(ax, j, z * tt.lo, val, z * tt.hi, COL[j])
            ax.text(
                val,
                j - 0.21,
                f"{val:.1f}" if z > 1 else f"{val:.3f}",
                ha="center",
                fontsize=9.6,
                weight="bold",
                color=COL[j],
            )
        ax.set(yticks=range(4), yticklabels=ML if i == 0 else [], ylim=(3.43, -0.50))
        ax.xaxis.set_major_locator(MaxNLocator(5))
    save(f, "14_performance")


if __name__ == "__main__":
    entry()
    transfers()
    animals()
    stress()
    assert len(TITLES) == 14
    text = [
        "# Phases 31 and 32 · All graphs",
        "[Findings and code](../README.md) · [Full report](../Goat_Vocalization_Phases_31_32.pdf) · [Tables](../tables/)",
    ]
    for name, title in sorted(TITLES.items()):
        text.extend(
            [
                f"## {name[:2]} · {title}",
                f"[Vector PDF]({name}.pdf) · [PNG]({name}.png)",
                f"![{title}]({name}.png)",
            ]
        )
    (P / "README.md").write_text("\n\n".join(text) + "\n", encoding="utf-8")
