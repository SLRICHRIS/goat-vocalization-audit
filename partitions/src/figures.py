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

T = Path("partitions/tables")
P = Path("partitions/figures")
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
B = read("35_benchmark")
PRED = read("35_performance").query("weight=='unit'")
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


def bench(t):
    return B[B.task == t].set_index("rule").loc[RULES]


def draw_uk():
    x, y, g, _, labels, ids, _ = s.data(s.UK)
    assert labels[1] == "ShortIsolation"
    r = np.bincount(2 * g + y).reshape(-1, 2)
    f = panel(
        "One goat contributed 146 of the 166 isolation calls",
        "The ten UK goats each contributed calls in both contexts. Each context uses its own count scale.",
        "The other nine goats together supplied 20 isolation calls and 49 food-frustration calls. The unit for resampling is the animal.",
    )
    for j, (title, c) in enumerate(
        [("Social isolation", RUST), ("Food frustration", BLUE)]
    ):
        a = rows(
            f,
            [str(i) for i in ids] if not j else [""] * 10,
            (0, 165 if not j else 22),
            "Calls",
            (0.12 + 0.46 * j, 0.18, 0.37, 0.585),
        )
        a.set_title(title)
        a.barh(
            range(10),
            r[:, 1 - j],
            height=0.64,
            color=[c if z == 99030 else GREY for z in ids],
        )
        for h, v in enumerate(r[:, 1 - j]):
            label(a, v, h, str(v))
        a.xaxis.set_major_locator(MaxNLocator(5, integer=True))
    save(f, "01_uk_counts")
    e = read("33_summary").query("policy=='paired'").set_index("metric")
    f = panel(
        "Can both validation procedures run without goat 99030?",
        "The same nine goats can lead to different outcomes when the original ten-goat layout is preserved.",
        "The middle outcome is possible because removing every test animal in one outer fold removes its training requirement.",
    )
    a = f.add_axes([0.07, 0.225, 0.86, 0.49])
    for i, k in enumerate(["analytic", "empirical"]):
        v = e.loc["zero_absent", k]
        u = e.loc["all_nine", k]
        z = 0
        for w, c in zip([v, 1 - v - u, u], [RUST, BLUE, TEAL]):
            a.barh(1 - i, 100 * w, left=100 * z, color=c, height=0.60)
            a.text(
                100 * (z + w / 2),
                1 - i,
                f"{w:.2%}",
                ha="center",
                va="center",
                color="white",
                weight="bold",
                fontsize=12,
            )
            z += w
        a.text(
            0,
            1 - i + 0.4,
            [
                "Exact probability under the assignment rule",
                "Observed frequency over 4,096 new layouts",
            ][i],
            weight="bold",
        )
    a.set_xlim(0, 100)
    a.set_ylim(-0.45, 1.7)
    a.set_yticks([])
    a.xaxis.set_major_formatter(PercentFormatter(100))
    for x, c, t in zip(
        [0.07, 0.348, 0.765],
        [RUST, BLUE, TEAL],
        ["No subset works", "Some subsets work, all nine fail", "All nine work"],
    ):
        f.text(x, 0.763, "●  " + t, color=c, weight="bold")
    save(f, "02_assignment_law")
    d = (
        read("33_summary")
        .pivot(index="metric", columns="policy", values="analytic")
        .loc[["present", "any", "all_nine", "absent", "remove"]]
        * 100
    )
    f = panel(
        "Adding the file comparison changes feasibility",
        "Exact probabilities average over the same original outer and inner animal assignments under each condition.",
        "Ten draws use replacement. Deleting goat 99030 after drawing can leave fewer than ten draws. The all-nine row uses one copy of each remaining goat.",
    )
    a = rows(
        f,
        [
            "99030 present",
            "Unconditional",
            "All nine others active",
            "99030 absent",
            "Delete after drawing",
        ],
        (0, 110),
        "Probability that the required procedures can run (%)",
    )
    for j, (k, c) in enumerate([("paired", BLUE), ("strict", TEAL)]):
        for i, v in enumerate(d[k]):
            y = i - 0.155 + 0.31 * j
            a.barh(y, v, height=0.24, color=c)
            label(a, v, y, f"{v:.2f}", c)
    legend(
        a,
        [
            (BLUE, "Animal and file procedures", "s"),
            (TEAL, "Animal procedure alone", "s"),
        ],
    )
    save(f, "03_uk_conditions")
    f = panel(
        "Which UK layouts survive when 99030 is absent?",
        "Each curve includes 4,096 newly assigned layouts. Each layout’s conditional probability is calculated exactly.",
        "The vertical rise at zero captures 1,934 joint layouts with no feasible draw. The three earlier joint layouts all had feasibility zero.",
    )
    a = f.add_axes([0.12, 0.185, 0.80, 0.56])
    d = read("33_assignments", True)
    for k, c in [("paired", BLUE), ("strict", TEAL)]:
        v = d[d.policy == k].absent.to_numpy() * 100
        a.step(
            np.r_[0, np.sort(v), 100],
            np.r_[0, np.arange(1, len(v) + 1) / len(v), 1],
            where="post",
            color=c,
            lw=2.7,
        )
    a.set(
        xlim=(-1, 101),
        ylim=(-2, 102),
        xlabel="Feasibility given ten draws without goat 99030 (%)",
        ylabel="Share of layouts at or below (%)",
    )
    a.set_ylim(-0.02, 1.02)
    a.yaxis.set_major_formatter(PercentFormatter(1))
    grid(a)
    legend(
        a,
        [
            (BLUE, "Animal and file procedures", "s"),
            (TEAL, "Animal procedure alone", "s"),
        ],
    )
    save(f, "04_uk_distribution")


def draw_animals():
    d = read("34_species").query("arm=='both'").set_index("task").loc[SPEC]
    f = panel(
        "Single-animal failures concentrate in two tasks",
        "Each row covers 512 new validation layouts for one species. An event counts once per layout, even if multiple IDs qualify.",
        "Complete dependence requires zero feasible resamples without one ID. A failed single deletion can still leave some smaller subsets feasible.",
    )
    prot = (
        read("34_limits")
        .groupby(["task", "animal_id"])
        .protected.min()
        .groupby(level=0)
        .sum()
        .loc[SPEC]
    )
    for j, (title, values, cap, c) in enumerate(
        [
            ("Single deletion fails", d.any_delete_fail, 19, BLUE),
            ("Complete dependence", d.any_zero, 8, RUST),
            ("IDs protected by counts", prot, 39, TEAL),
        ]
    ):
        a = rows(
            f,
            SHORT if j == 0 else [""] * 7,
            (0, cap),
            "Layouts out of 512" if j < 2 else "Animals out of total",
            (0.191 + j * 0.272, 0.182, 0.221, 0.567),
        )
        a.set_title(title)
        a.barh(range(7), values, height=0.55, color=c)
        a.xaxis.set_major_locator(MaxNLocator(4, integer=True))
        for i, v in enumerate(values):
            label(a, v, i, str(v) if j < 2 else f"{v}/{d.animals.iloc[i]}", c)
    save(f, "05_species_failures")
    d = (
        read("34_animals")
        .query("arm=='both' and mean_gap>=0.05")
        .sort_values("mean_gap", ascending=False)
    )
    f = panel(
        "Six animals had an average presence gap above five points",
        "For each animal, subtract feasibility when absent from feasibility when present. Lines span the middle 95% of layouts.",
        "These six animals were selected descriptively from 167. The lines show variation across layouts, with all 512 layouts contributing per animal.",
    )
    a = rows(
        f,
        [
            ("Goat" if t == "Goat" else "Przewalski’s horse") + "  " + str(i)
            for t, i in zip(d.task, d.animal_id)
        ],
        (-5, 54),
        "Difference in conditional feasibility (percentage points)",
        (0.275, 0.19, 0.65, 0.60),
    )
    zero(a)
    for i, r in enumerate(d.itertuples()):
        c = TEAL if r.task == "Goat" else BLUE
        a.hlines(i, 100 * r.q025_gap, 100 * r.q975_gap, color=c, lw=2.1)
        a.scatter(r.mean_gap * 100, i, s=82, color=c, edgecolor="white", zorder=3)
        a.text(
            100 * r.mean_gap,
            i - 0.21,
            f"{r.mean_gap * 100:.2f}",
            ha="center",
            weight="bold",
            color=c,
            fontsize=9.1,
        )
    save(f, "06_presence_gap")


def draw_bench():
    v = bench(BOTH)
    f = panel(
        "Eight rules for assigning whole animals to validation",
        "Each species has equal weight. Within each task we average three outer assignments and their four development panels.",
        "Local feasibility uses one development panel. Nested feasibility uses one common draw across a full outer assignment. Five repeats must work together.",
    )
    for j, (title, k, xlim) in enumerate(
        [
            ("Development panel", "probability", (97.5, 100.52)),
            ("Complete nested analysis", "nested", (91, 101.8)),
        ]
    ):
        a = rows(
            f,
            NAMES if not j else [""] * 8,
            xlim,
            "Feasibility (%)",
            (0.221 + 0.396 * j, 0.186, 0.343, 0.55),
        )
        a.set_title(title)
        for i, q in enumerate(v[k] * 100):
            c = TEAL if i == 0 else (BLUE if i in [4, 5] else MUTED)
            a.hlines(i, xlim[0], q, color=PALE, lw=3)
            a.scatter(q, i, c=c, s=48)
            label(a, q, i, f"{q:.2f}", c, 7)
        a.xaxis.set_major_locator(MaxNLocator(4))
    save(f, "07_benchmark")
    f = panel(
        "The largest feasibility gain came from Przewalski’s horses",
        "Mean nested feasibility of the optimized design minus GroupKFold, across the same three four-fold outer assignments.",
        "UK isolation panels overlap with each other and the goat valence task. They are excluded from the seven-species average.",
    )
    a = rows(
        f,
        SHORT + ["Seven species", "UK, 10 goats", "UK, 9 goats"],
        (0, 6.15),
        "Change in feasibility (percentage points)",
        (0.203, 0.177, 0.725, 0.62),
    )
    a.axhspan(6.5, 7.5, color=TINT, zorder=-1)
    for i, t in enumerate(SPEC + [BOTH] + UK):
        d = bench(t).nested
        q = 100 * (d.Optimized - d.GroupKFold)
        c = TEAL if i == 7 else (BLUE if i < 7 else RUST)
        a.barh(i, q, color=c, height=0.58)
        label(
            a,
            q,
            i,
            f"{q:+.2f}" if abs(q) > 0.005 else ("< +0.01" if q > 0 else f"{q:+.4f}"),
            c,
        )
    save(f, "08_task_gain")
    f = panel(
        "Better call balance can cost resampling feasibility",
        "All six methods use three inner fits per candidate. Imbalance measures how far each class’s call shares depart from equal thirds.",
        "The balancing step leaves local feasibility unchanged for the optimal type counts. Balance alone is a separate search with freedom to change those counts.",
    )
    a = f.add_axes([0.128, 0.19, 0.798, 0.60])
    for i, (dx, dy) in enumerate(
        [(0, -17), (0, -17), (0, -18), (-4, -17), (0, -18), (0, 11)]
    ):
        q = v.iloc[i]
        x = 100 * q.imbalance
        y = 100 * q.probability
        c = TEAL if i == 0 else (RUST if i == 2 else BLUE)
        a.scatter(x, y, c=c, s=93, zorder=5, edgecolor="white")
        a.annotate(
            NAMES[i],
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="center",
            color=c,
            weight="bold",
            fontsize=9.7,
        )
    a.set(
        xlim=(3, 18),
        ylim=(99.035, 99.72),
        xlabel="Mean class imbalance (%)   ·   lower is better",
        ylabel="Local feasibility (%)",
    )
    grid(a)
    a.grid(axis="y", color=PALE, lw=0.7)
    save(f, "09_call_balance")
    f = panel(
        "How much failure could smaller holdouts avoid?",
        "Przewalski’s horse, 15 animals. Only four contributed both labels. Bar lengths are exact probabilities of failure averaged over layouts.",
        "The last row changes both outer and inner validation. At least three active animals per class are necessary and sufficient when fold sizes are unrestricted.",
    )
    d = bench(PR)
    t = read("35_ceiling").set_index("panel")
    values = [
        100 * (1 - d.nested[k])
        for k in ["StratifiedGroupKFold", "GroupKFold", "Optimized", "LeaveOneOut"]
    ] + [100 * t.loc[PR, "failure_probability"]]
    a = rows(
        f,
        [
            "StratifiedGroupKFold",
            "GroupKFold",
            "Optimized",
            "Leave one out inside",
            "Leave one out at both levels",
        ],
        (0, 21),
        "Failure probability (%)",
        (0.292, 0.19, 0.645, 0.595),
    )
    for i, q in enumerate(values):
        c = [MUTED, BLUE, TEAL, BLUE, RUST][i]
        a.barh(i, q, height=0.55, color=c)
        label(a, q, i, f"{q:.3f}", c)
    a.axhline(3.5, color=PALE, lw=1.4)
    save(f, "10_nested_ceiling")


def intervals(f, df, ylabels, xlim, axis, scale=100):
    a = rows(f, ylabels, xlim, axis, (0.229, 0.184, 0.70, 0.59))
    zero(a)
    for i, r in enumerate(df.itertuples()):
        c = TEAL if (r.optimized_minus_rule > 0) == (scale == 100) else RUST
        a.hlines(i, r.lo * scale, r.hi * scale, color=c, lw=2)
        a.scatter(
            r.optimized_minus_rule * scale,
            i,
            s=68,
            color=c,
            edgecolor="white",
            zorder=4,
        )
        label(
            a,
            r.hi * scale,
            i,
            f"{r.optimized_minus_rule * scale:+.2f}"
            if scale == 100
            else f"{r.optimized_minus_rule:+.4f}",
            c,
            6,
        )


def draw_perf():
    p = PRED[PRED.task == BOTH]
    keys = RULES[1:] + ["Fixed logistic"]
    names = NAMES[1:] + ["Fixed logistic"]
    for k, title, lim, axis, base, scale in [
        (
            "f1",
            "No clear average gain in held-out macro F1",
            (-4.6, 3.4),
            "Optimized minus comparator (percentage points)   ·   higher favors optimized",
            "11_f1_differences",
            100,
        ),
        (
            "brier",
            "Probability errors are similar on average",
            (-0.027, 0.035),
            "Optimized minus comparator (summed Brier loss)   ·   lower favors optimized",
            "12_brier_differences",
            1,
        ),
    ]:
        f = panel(
            title,
            "Points and numbers show observed differences. Lines span the middle 95% of 2,048 paired animal reweightings with predictions held fixed.",
            "Each species has equal weight. Ranges are pointwise, omit retraining variability and cannot establish superiority or equivalence.",
        )
        intervals(
            f, p[p.metric == k].set_index("rule").loc[keys], names, lim, axis, scale
        )
        save(f, base)
    f = panel(
        "Better feasibility and better predictions can diverge",
        "Optimized versus GroupKFold on identical held-out animals. Both measures use the same percentage-point scale.",
        "Support is computed exactly for fixed layouts. F1 measures classification on the original data. Neither change measures a biological effect.",
    )
    a = rows(
        f,
        SHORT + ["Seven species"],
        (-6.4, 6.6),
        "Change from GroupKFold (percentage points)",
        (0.202, 0.182, 0.735, 0.56),
    )
    zero(a)
    a.axhspan(6.5, 7.5, color=TINT, zorder=-1)
    for i, t in enumerate(SPEC + [BOTH]):
        d = bench(t).nested
        r = PRED.query("task==@t and rule=='GroupKFold' and metric=='f1'").iloc[0]
        for j, (q, c) in enumerate(
            [
                (100 * (d.Optimized - d.GroupKFold), BLUE),
                (100 * r.optimized_minus_rule, TEAL),
            ]
        ):
            a.barh(i - 0.16 + j * 0.32, q, height=0.275, color=c)
            if i in [4, 7]:
                label(a, q, i - 0.16 + j * 0.32, f"{q:+.2f}", c, 4 if q >= 0 else -4)
    legend(a, [(BLUE, "Nested feasibility", "s"), (TEAL, "Observed macro F1", "s")])
    save(f, "13_feasibility_and_f1")
    f = panel(
        "The highest UK macro F1 comes from a different rule in each panel",
        "Observed animal-weighted macro F1 over three partitions. Each method uses the same outer tests within its panel.",
        "The nine-goat task removes goat 99030 and rebuilds the outer folds. These are overlapping tasks, so a change between panels cannot isolate the effect of that goat.",
    )
    for i, t in enumerate(UK):
        a = rows(
            f,
            NAMES + ["Fixed logistic"] if not i else [""] * 9,
            (53, 70.4),
            "Macro F1 (%)",
            (0.215 + i * 0.398, 0.18, 0.347, 0.567),
        )
        a.set_title(["Ten goats  /  232 calls", "Nine goats  /  69 calls"][i])
        for j, q in enumerate(
            PRED.query('metric=="f1" and task==@t')
            .set_index("rule")
            .loc[RULES + ["Fixed logistic"]]
            .observed
            * 100
        ):
            c = TEAL if j == 0 else (BLUE if j == 4 else MUTED)
            a.hlines(j, 53, q, color=PALE, lw=3)
            a.scatter(q, j, c=c, s=46)
            label(a, q, j, f"{q:.2f}", c, 7)
        a.set_xticks([55, 60, 65, 70])
    save(f, "14_uk_scores")


def gallery():
    lines = [
        "# Figures for Phases 33–35",
        "",
        "[Report](../Goat_Vocalization_Phases_33_35.pdf) · [Data tables](../tables/) · [Methods and reproduction](../README.md)",
        "",
    ]
    for i, (name, title) in enumerate(TITLES.items(), 1):
        if i in (1, 5, 7, 11):
            lines.extend(
                [
                    "## "
                    + {
                        1: "33 · UK isolation and frustration",
                        5: "34 · Seven species",
                        7: "35 · Validation design",
                        11: "35 · Held-out predictions",
                    }[i],
                    "",
                ]
            )
        lines.extend(
            [
                f"### {i:02d} · {title}",
                "",
                f"[Vector PDF]({name}.pdf) · [Full-size PNG]({name}.png)",
                "",
                f"![{title}]({name}.png)",
                "",
            ]
        )
    (P / "README.md").write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    draw_uk()
    draw_animals()
    draw_bench()
    draw_perf()
    gallery()
