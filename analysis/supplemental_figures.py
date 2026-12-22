"""Render Figures 8–11 from the four released summary tables.

Run from the project root with python analysis/supplemental_figures.py. The only inputs
are IT_integrity_contexts, UK_counts, quality_audit and UK_reference_tests in
results/. All four figures are saved as PNG and vector PDF.
"""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter

OUT = Path("results")
FIG = Path("figures")
INK, MUTED, GRID = "#102C45", "#405D72", "#D5E1E8"
TEAL, BLUE, ORANGE = "#027669", "#315BA6", "#B84920"
ICE = "#F1F6FA"
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "axes.edgecolor": GRID,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "xtick.color": MUTED,
    "ytick.color": INK,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "pdf.fonttype": 42,
}
SHORT = {
    "Presence of unknown visitors": "Unknown visitors",
    "Mother-kid reunion": "Mother–kid reunion",
    "Mother-kid separation": "Mother–kid separation",
    "FoodAnticipation": "Food anticipation",
    "FoodFrustration": "Food frustration",
    "ShortIsolation": "Short isolation",
}


def page(height, title, caption):
    fig = plt.figure(figsize=(10.5, height), facecolor="white")
    fig.text(0.028, 1 - 0.135 / height, title, fontsize=14.0, weight="bold", va="top")
    fig.text(0.028, 1 - 0.435 / height, caption, fontsize=10, color=MUTED, va="top")
    return fig


def export(fig, name):
    FIG.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=220, facecolor="white")
    plt.close(fig)


def label(ax, x, y, text, *, align="left", color=INK, bold=False, size=10):
    """Use axes fractions horizontally and the chart's row scale vertically."""
    ax.text(
        x,
        y,
        text,
        transform=ax.get_yaxis_transform(),
        ha=align,
        va="center",
        color=color,
        weight="bold" if bold else "normal",
        fontsize=size,
        clip_on=False,
    )


def italy_overlap():
    data = pd.read_csv(OUT / "IT_integrity_contexts.csv").set_index("context")
    data = data.rename(
        columns={
            "test_files_with_train_excerpt_incl_exact": "t250",
            "test_files_with_train_excerpt_500ms": "t500",
            "test_files_with_train_excerpt_1s": "t1000",
        }
    )
    for key in ("t250", "t500", "t1000", "testing"):
        assert data.loc["All", key] == data.drop(index="All")[key].sum()
    data["fraction"] = data.t250 / data.testing
    order = data.drop(index="All").sort_values("fraction", ascending=False).index.tolist()
    data = data.loc[order + ["All"]]
    # Assign each affected test clip to exactly one bin for its longest match.
    bins = [data.t250 - data.t500, data.t500 - data.t1000, data.t1000]
    assert min(v.min() for v in bins) >= 0 and sum(bins).equals(data.t250)
    fig = page(
        5.25,
        "Shared training audio by Italian test context",
        "Each test file counts once, according to its longest identical segment in any training file.",
    )
    ax = fig.add_axes([0.254, 0.145, 0.518, 0.636])
    yy = np.arange(len(data))[::-1]
    ax.set_ylim(-0.54, 8.54)
    ax.set_xlim(0, 0.25)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, lw=0.65)
    ax.set_xticks(np.arange(0, 0.251, 0.05))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_yticks([])
    ax.set_xlabel("Share of test files in that context", labelpad=7)
    left = np.zeros(len(data))
    for counts, col, desc in zip(
        bins, ["#A8C9DF", BLUE, TEAL], ["0.25 to <0.50 s", "0.50 to <1 s", "1 s or longer"]
    ):
        share = counts / data.testing
        ax.barh(yy, share, left=left, height=0.55, color=col, label=desc)
        left = left + share
    ax.legend(
        loc="center left",
        bbox_to_anchor=(-0.45, 1.115),
        ncol=3,
        frameon=False,
        handlelength=1.4,
        handletextpad=0.6,
        fontsize=9.6,
    )
    for x, text in [(1.218, "Files"), (1.37, "Share")]:
        label(ax, x, 9.22, text, align="right", size=9.3, color=MUTED, bold=True)
    for y, (context, row) in zip(yy, data.iterrows()):
        special = context in {"All", "Social isolation"}
        color = TEAL if context == "Social isolation" else INK
        title = "All contexts" if context == "All" else SHORT.get(context, context)
        label(ax, -0.028, y, title, align="right", bold=special, color=color)
        label(
            ax,
            1.218,
            y,
            f"{int(row.t250)} / {int(row.testing)}",
            align="right",
            color=color,
            bold=special,
        )
        label(ax, 1.37, y, f"{row.fraction:.1%}", align="right", bold=special, color=color)
    ax.axhline(0.5, xmin=-0.435, xmax=1.377, c=GRID, lw=1, clip_on=False)
    export(fig, "08_italy_overlap")


def uk_counts():
    df = pd.read_csv(OUT / "UK_counts.csv").set_index("animal_id")
    assert df.shape == (19, 3) and df.to_numpy().sum() == 361
    df = df.loc[df.sum(axis=1).sort_values(ascending=False, kind="stable").index]
    order = ["ShortIsolation", "FoodFrustration", "FoodAnticipation"]
    df = df[order]
    top = df.iloc[0]
    complete = (df > 0).all(axis=1)
    fig = page(
        7.15,
        "UK recordings are concentrated in one goat",
        f"Goat {df.index[0]} contributed {top.sum()} of {df.values.sum()} calls "
        f"({top.sum() / df.values.sum():.1%}) and {top.iloc[0]} of {df.iloc[:, 0].sum()} "
        f"isolation calls ({top.iloc[0] / df.iloc[:, 0].sum():.1%}).",
    )
    ax = fig.add_axes([0.04, 0.116, 0.925, 0.738])
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.55, len(df) - 0.45)
    ax.axis("off")
    # Fixed logarithmic colour transform keeps rare counts visible.
    mapper = colors.LogNorm(vmin=1, vmax=df.values.max())
    cmap = colors.LinearSegmentedColormap.from_list(
        "counts", ["#EBF3FA", "#BCDAE5", "#419D9D", "#035D58"]
    )
    centers = [0.19, 0.342, 0.494]
    for x, s in zip(
        [0.05, *centers, 0.626, 0.843],
        ["Goat ID", "Isolation", "Frustration", "Anticipation", "Total", "Share of all calls"],
    ):
        label(ax, x, 19, s, align="center", bold=True, size=9.6)
    for y, (goat, row) in zip(range(18, -1, -1), df.iterrows()):
        label(
            ax,
            0.05,
            y,
            str(goat),
            align="center",
            color=TEAL if complete[goat] else INK,
            bold=bool(complete[goat]),
        )
        for x, count in zip(centers, row):
            shade = cmap(mapper(count)) if count else ICE
            ax.add_patch(Rectangle((x - 0.074, y - 0.454), 0.148, 0.908, fc=shade, ec="none"))
            label(
                ax,
                x,
                y,
                str(count) if count else "–",
                align="center",
                bold=count > 0,
                color="white" if count >= 20 else (INK if count else "#8C9DAB"),
                size=9.8,
            )
        total = row.sum()
        share = total / df.values.sum()
        label(ax, 0.626, y, str(total), align="center", bold=True)
        ax.barh(y, share * 0.374, left=0.688, height=0.5, color=TEAL if complete[goat] else BLUE)
        label(ax, 0.991, y, f"{share:.1%}", align="right", color=MUTED, size=9.6)
    ax.axhline(-0.62, color=GRID, lw=1, clip_on=False)
    for x, text in zip(
        [0.05, *centers, 0.626, 0.991], ["Total", *df.sum(), df.values.sum(), "100%"]
    ):
        label(ax, x, -1.24, str(text), align="right" if x > 0.9 else "center", bold=True)
    fig.text(
        0.041,
        0.024,
        f"Teal IDs have all three contexts ({complete.sum()} goats). "
        "Dashes mean zero files. Darker cells indicate more calls on a logarithmic colour scale.",
        color=MUTED,
        fontsize=9.2,
    )
    export(fig, "09_uk_call_counts")


def pitch_agreement():
    q = pd.read_csv(OUT / "quality_audit.csv")
    q = q.loc[q.window == "calls"].copy()
    assert (q.strict <= q.agree).all() and (q.agree <= q.valid_both).all()
    assert (q.valid_both <= q.files).all()
    fig = page(
        6.2,
        "How often did the two pitch trackers agree?",
        "Agreement means a gap of at most one semitone. The strict subset also passes three pitch quality checks.",
    )
    ax = fig.add_axes([0.26, 0.132, 0.448, 0.674])
    ax.set_ylim(-0.63, 12.98)
    ax.set_xlim(0, 1)
    ax.set_yticks([])
    ax.set_xticks(np.linspace(0, 1, 5))
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Share of all files in the row", labelpad=8)
    ax.set_axisbelow(True)
    ax.grid(axis="x", c=GRID, lw=0.65)
    labels = [
        "Agree and pass checks",
        "Agree with a warning",
        "Disagree by >1 semitone",
        "One or both estimates missing",
    ]
    palette = [TEAL, "#87C6BE", ORANGE, "#D7E1EB"]
    for x, s in zip([1.183, 1.393, 1.606], ["Files", "Agree", "Strict"]):
        label(ax, x, 13.6, s, color=MUTED, size=9.4, bold=True, align="right")
    for j, (key, first_y, region) in enumerate([("IT", 12.4, "Italy"), ("UK", 3, "UK")]):
        d = q.loc[q.study == key].set_index("context")
        d = d.loc[["ALL"] + d.drop(index="ALL").index.tolist()]
        for v in ("strict", "agree", "valid_both", "files"):
            assert d.loc["ALL", v] == d.drop(index="ALL")[v].sum()
        y = first_y - np.arange(len(d))
        parts = [d.strict, d.agree - d.strict, d.valid_both - d.agree, d.files - d.valid_both]
        assert sum(parts).equals(d.files)
        left = np.zeros(len(d))
        for part, col, s in zip(parts, palette, labels):
            width = part / d.files
            ax.barh(y, width, left=left, color=col, height=0.57, label=s if not j else None)
            left += width
        for i, (c, row) in enumerate(d.iterrows()):
            allfiles = c == "ALL"
            cap = region + "  •  All contexts" if allfiles else SHORT.get(c, c)
            iso = "isolation" in cap.lower()
            textcolor = TEAL if iso else INK
            label(ax, -0.035, y[i], cap, align="right", bold=allfiles or iso, color=textcolor)
            for x, value in zip(
                [1.183, 1.393, 1.606],
                [
                    f"{int(row.files):,}",
                    f"{row.agree / row.files:.1%}",
                    f"{row.strict / row.files:.1%}",
                ],
            ):
                label(
                    ax,
                    x,
                    y[i],
                    value,
                    align="right",
                    bold=allfiles or iso,
                    size=9.7,
                    color=textcolor,
                )
    ax.axhline(3.7, xmin=-0.51, xmax=1.61, color=GRID, lw=1.2, clip_on=False)
    ax.legend(
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.531, 1.143),
        frameon=False,
        fontsize=9.0,
        handlelength=1.1,
        handletextpad=0.38,
        columnspacing=1.4,
    )
    export(fig, "10_pitch_agreement")


def reference_sensitivity():
    results = pd.read_csv(OUT / "UK_reference_tests.csv")
    d = results[results["sample"].isin(["main", "praat"])]
    assert np.allclose(d.own - d.raw, d.gain)
    gain = d.pivot(index="excluded", columns="sample", values="gain") * 100
    assert gain.shape == (9, 2) and gain.index[0] == 0
    assert d[d.excluded == 0].n.eq(8).all() and d[d.excluded != 0].n.eq(7).all()
    fig = page(
        5.3,
        "How much does one goat change the estimated gain?",
        "Gain is the change in isolation versus frustration ranking after subtracting each goat’s food-anticipation pitch.",
    )
    ax = fig.add_axes([0.205, 0.155, 0.57, 0.637])
    y = np.array([8.45, *range(7, -1, -1)])
    ax.set_xlim(-3, 9.1)
    ax.set_ylim(-0.54, 9.02)
    ax.set_xticks(np.arange(-2, 9, 2))
    ax.set_yticks([])
    ax.set_axisbelow(True)
    ax.grid(axis="x", lw=0.65, color=GRID)
    ax.set_xlabel("Change in ranking score (percentage points)", labelpad=8)
    ax.axvspan(-3, 0, facecolor="#FFF4ED", zorder=-1)
    ax.axvline(0, color=ORANGE, lw=1.2)
    ax.axhline(7.73, xmin=-0.299, xmax=1.346, color=GRID, lw=1, clip_on=False)
    ax.hlines(y, gain.main, gain.praat, color="#ACC4D4", lw=1.6)
    ax.scatter(gain.main, y, marker="o", s=55, color=BLUE, label="NSDF", zorder=4)
    ax.scatter(gain.praat, y, marker="D", s=46, color=TEAL, label="Praat", zorder=4)
    for x, s, col in [(1.16, "NSDF", BLUE), (1.34, "Praat", TEAL)]:
        label(ax, x, 9.58, s, align="right", bold=True, color=col)
    for position, (excluded, row) in zip(y, gain.iterrows()):
        label(
            ax,
            -0.03,
            position,
            "All 8 goats" if excluded == 0 else f"Omit {excluded}",
            align="right",
            bold=not excluded,
        )
        for x, val, col in [(1.16, row.main, BLUE), (1.34, row.praat, TEAL)]:
            txt = f"{val:+.2f}".replace("-", "−")
            label(ax, x, position, txt, align="right", bold=not excluded, color=col)
    ax.legend(
        loc="center left",
        bbox_to_anchor=(-0.316, 1.117),
        ncol=2,
        frameon=False,
        handletextpad=0.3,
        columnspacing=1,
    )
    export(fig, "11_reference_sensitivity")


if __name__ == "__main__":
    with mpl.rc_context(STYLE):
        italy_overlap()
        uk_counts()
        pitch_agreement()
        reference_sensitivity()
