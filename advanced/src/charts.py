"""Draw vector charts for Phases 26–28 from saved numerical results."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

D = Path("advanced/tables")
P = Path("advanced/figures")
P.mkdir(exist_ok=True, parents=True)
navy = "#112F47"
blue = "#315BA6"
teal = "#007565"
rust = "#B44722"
grey = "#496378"
grid = "#D6E5EA"
fill = "#EDF5F6"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": navy,
        "axes.edgecolor": grid,
        "axes.labelcolor": navy,
        "xtick.color": grey,
        "ytick.color": grey,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "ytick.major.size": 0,
        "xtick.major.size": 3,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
    }
)


def read(n):
    return pd.read_csv(D / (n + ".csv"))


def page(title, lead, note):
    f = plt.figure(figsize=(11.25, 5.5))
    for y, s, sz, col in [
        (0.91, title, 17, navy),
        (0.847, lead, 10.5, grey),
        (0.035, note, 9.2, grey),
    ]:
        label = f.text(
            0.037, y, s, size=sz, color=col, weight="bold" if y > 0.9 else "normal"
        )
        ext = label.get_window_extent(f.canvas.get_renderer())
        if ext.width > f.bbox.width * 0.93:
            label.set_fontsize(sz * f.bbox.width * 0.93 / ext.width)
    return f


def chart(f, title, x, w, y=0.188, h=0.53, axis="y"):
    a = f.add_axes([x, y, w, h])
    a.set_title(title, weight="bold", fontsize=11, loc="left", pad=10)
    a.grid(axis=axis, c=grid, lw=0.65)
    return a


def finish(f, name):
    f.savefig(P / (name + ".pdf"), metadata={"CreationDate": None})
    f.savefig(P / (name + ".png"), dpi=164)
    plt.close(f)


def legend(f, labels, colors, y=0.082):
    f.legend(
        [Line2D([], [], lw=0, color=c, marker="o", ms=7) for c in colors],
        labels,
        ncol=len(labels),
        loc="center",
        bbox_to_anchor=(0.5, y),
        frameon=False,
        fontsize=9.5,
    )


def spec():
    d = read("spec_scores")
    f = page(
        "Most file splits score higher, but uncertainty varies",
        "Each point is one comparison with the same class counts per fold. Thin bars are simultaneous 95% bands within each archive.",
        "The 96 choices in each panel reuse recordings. Bands vary whole-group scoring weights with predictions fixed. Vertical scales differ.",
    )
    for j, (st, lab) in enumerate(
        [
            ("IT", "Italy   /   Eight contexts"),
            ("UK", "United Kingdom   /   Three contexts"),
        ]
    ):
        a = chart(f, lab, 0.081 + 0.487 * j, 0.395, 0.232, 0.485)
        b = d[d.study == st].sort_values("gap")
        x = np.arange(1, 97)
        a.vlines(x, b.sim_low * 100, b.sim_high * 100, color="#B9CDD6", lw=0.8)
        a.axhline(0, c=navy, ls="--", lw=0.8)
        a.scatter(
            x,
            b.gap * 100,
            c=np.where(b.unit == "Calls", teal, blue),
            s=15,
            zorder=4,
            lw=0,
        )
        a.set_xticks([1, 24, 48, 72, 96])
        a.set_xlim(-1, 98)
        a.set_xlabel("Comparisons ordered by gap")
        a.set_ylabel("Macro F1 gap (points)")
        a.yaxis.set_major_locator(MaxNLocator(6))
    legend(
        f,
        ["Each call counts equally", "Each source or caller counts equally"],
        [teal, blue],
        0.096,
    )
    finish(f, "16_specification_curve")
    f = page(
        "Equal weighting changes the estimated advantage",
        "Each row summarizes the same 48 model and measurement settings. A line connects two scores computed from the same predictions.",
        "In Italy each unit is a linked recording group. In the UK each unit is a goat. The median difference of two estimates need not equal the difference of their medians.",
    )
    for j, (st, lab) in enumerate([("IT", "Italy"), ("UK", "United Kingdom")]):
        a = chart(f, lab, 0.085 + 0.485 * j, 0.39, 0.236, 0.48, "x")
        w = (
            d[d.study == st]
            .pivot(index="spec", columns="unit", values="gap")
            .sort_values("Calls")
            * 100
        )
        y = np.arange(len(w))
        a.axvline(0, c=grey, ls="--", lw=0.8)
        a.hlines(y, w.Groups, w.Calls, color="#A3BBC9", lw=1.1)
        a.scatter(w.Groups, y, color=blue, s=12, zorder=3)
        a.scatter(w.Calls, y, color=teal, s=12, zorder=3)
        a.set_xlabel("File minus held-group macro F1 (points)")
        a.set_yticks([0, 11, 23, 35, 47], [1, 12, 24, 36, 48])
        a.set_ylabel("Matched setting")
        a.set_title(
            f"{lab}     /     Medians {w.Calls.median():.2f} and {w.Groups.median():.2f}",
            weight="bold",
            loc="left",
            fontsize=11,
        )
    legend(f, ["Per call", "Per source or caller"], [teal, blue], 0.097)
    finish(f, "17_unit_weighting")
    f = page(
        "Pretrained audio features and direct audio overlap",
        "These two sensitivity checks reuse earlier predictions. Their splits, test sets and interpretation differ from the matched grid.",
        "Left, file versus group splits with YAMNet. Right, Italian controls minus targeted removal with conditional 95% intervals. All nine overlap intervals include zero.",
    )
    a = chart(f, "Frozen encoder   /   Two training seeds", 0.078, 0.385)
    b = read("spec_yamnet")
    for i, key in enumerate(["Calls", "Groups"]):
        q = b[b.unit == key]
        x = np.arange(4)
        a.bar(
            x - 0.18 + i * 0.36,
            q.gap * 100,
            width=0.32,
            color=[teal, blue][i],
            label=["Per call", "Per unit"][i],
        )
    a.set_ylabel("Macro F1 gap (points)")
    a.set_xticks(x, ["Italy\n42", "Italy\n137", "UK\n42", "UK\n137"])
    a.legend(loc="upper left", ncol=2, frameon=False, fontsize=9.3)
    a.set_ylim(0, 7.3)
    a = chart(f, "Direct matches   /   Original Italian test", 0.61, 0.34, axis="x")
    a.axvline(0, c=grey, ls="--", lw=1)
    for i, (model, q) in enumerate(read("spec_removal").groupby("model")):
        y = np.arange(3) + (i - 1) * 0.2
        col = [blue, teal, rust][i]
        a.hlines(y, q.lo * 100, q.hi * 100, color=col, lw=1.5)
        a.scatter(q.gap * 100, y, color=col, s=28, label=model, zorder=3)
    a.set_ylim(-0.46, 2.9)
    a.set_yticks(range(3), ["1,000 ms", "500 ms", "250 ms"])
    a.set_xlabel("Control minus removal (points)")
    a.legend(
        loc="upper center",
        ncol=3,
        fontsize=8.4,
        frameon=False,
        handletextpad=0.2,
        columnspacing=0.5,
    )
    finish(f, "18_secondary_checks")


def hierarchy():
    b = read("hierarchy_posterior")
    f = page(
        "Which acoustic changes survive a change of prior?",
        "Positive-labelled minus negative-labelled means within animals. Effects are divided by the SD across observed animal-by-label means.",
        "Each dot is a posterior mean with a 95% credible interval. These are four exploratory outcomes. Label assignments are tied to experimental contexts.",
    )
    a = chart(
        f,
        "Within-animal association across seven species",
        0.213,
        0.729,
        0.235,
        0.478,
        "x",
    )
    a.axvline(0, c=navy, lw=0.9, ls="--")
    for j, (key, col) in enumerate(zip(["narrow", "base", "wide"], [blue, teal, rust])):
        q = b[b.design == key]
        y = np.arange(len(q)) + 0.2 * (j - 1)
        a.hlines(y, q.lo / q.scale, q.hi / q.scale, color=col, lw=1.7)
        a.scatter(
            q["mean"] / q.scale, y, c=col, s=35, edgecolors="white", lw=0.6, zorder=4
        )
    a.set_ylim(3.45, -0.45)
    a.set_yticks(
        range(4),
        [
            "Log active duration",
            "Log spectral centroid",
            "Amplitude IQR",
            "Spectral entropy",
        ],
    )
    a.set_xlabel("Estimated change in cell standard deviations")
    legend(
        f, ["Narrower prior", "Base prior", "Wider prior"], [blue, teal, rust], 0.096
    )
    finish(f, "19_hierarchy_prior")
    s = read("hierarchy_species").query("measure=='active_s'").sort_values("mean")
    f = page(
        "Duration changes differ sharply across species",
        "The model compares mean log active duration within an animal. A ratio of 1 indicates no change between the two experimental labels.",
        "Intervals represent the fitted 95% posterior for each species. Counts show paired animals. Activity duration depends on both call production and recording preparation.",
    )
    a = chart(
        f,
        "Ratio of geometric means   /   Positive over negative",
        0.232,
        0.709,
        0.195,
        0.54,
        "x",
    )
    y = np.arange(len(s))
    a.axvline(1, c=grey, ls="--", lw=1)
    a.hlines(y, 2**s.lo, 2**s.hi, color=teal, lw=2)
    a.scatter(2 ** s["mean"], y, c=teal, s=40, zorder=4)
    a.set_yticks(y, [f"{v.species}   ({v.paired})" for v in s.itertuples()])
    for k, (_, v) in enumerate(s.iterrows()):
        a.text(
            2**v.hi + 0.022,
            k,
            f"{2 ** v['mean']:.2f}",
            color=navy,
            weight="bold",
            va="center",
            size=9,
        )
    a.set_xlim(0.36, 1.33)
    a.set_ylim(6.5, -0.5)
    a.set_xlabel("Duration ratio")
    finish(f, "20_duration")
    f = page(
        "Does the model forecast an unseen species?",
        "In each of seven refits, an entire species is held out. Ratios above 1 favour the baseline that predicts no systematic within-animal difference.",
        "The baseline uses zero shift. Errors are averaged equally across seven species with different protocols. Coverage counts include wide model-based predictive intervals.",
    )
    q = (
        read("hierarchy_prediction")
        .set_index("measure")
        .loc[["active_s", "centroid_hz", "amp_iqr_db", "entropy"]]
    )
    a = chart(
        f, "Prediction error relative to zero shift", 0.202, 0.49, 0.22, 0.49, "x"
    )
    y = np.arange(4)
    a.axvline(1, color=grey, lw=1, ls="--")
    v = q.mae / q.zero_mae
    a.barh(y, v, color=[rust if x > 1 else teal for x in v], height=0.51)
    for k, value in enumerate(v):
        a.text(value + 0.03, k, f"{value:.2f}×", va="center", weight="bold")
    a.set_xlim(0, 1.63)
    a.set_ylim(3.5, -0.5)
    a.set_yticks(
        y,
        [
            "Log active duration",
            "Log spectral centroid",
            "Amplitude IQR",
            "Spectral entropy",
        ],
    )
    a.set_xlabel("Mean absolute error ratio")
    c = chart(f, "95% coverage", 0.757, 0.188, 0.22, 0.49)
    c.set_ylim(3.5, -0.5)
    c.set_xlim(0, 8)
    c.axis("off")
    for k, num in enumerate(q.coverage):
        c.text(
            0,
            k,
            f"{int(num)} / 7 species",
            va="center",
            size=11.3,
            weight="bold",
            color=navy,
        )
    finish(f, "21_unseen_species")


def audit():
    v = read("audit_studies")
    f = page(
        "Animal counts can hide highly concentrated sampling",
        "The concentration measure is the reciprocal of the sum of squared call shares. It equals the animal count under equal contributions.",
        "This is a measure of sampling concentration in the screened collection. It is not a replacement for the number of animals in statistical tests.",
    )
    q = v[v.study.str.startswith("Screened ")].copy()
    y = np.arange(len(q))
    a = chart(
        f, "Distribution of recorded calls by species", 0.205, 0.743, 0.23, 0.492, "x"
    )
    a.hlines(y, q.inverse_concentration, q.units, color=grid, lw=3)
    a.scatter(q.units, y, color=blue, s=42, zorder=3)
    a.scatter(q.inverse_concentration, y, color=rust, s=44, zorder=4)
    for i, b in enumerate(q.itertuples()):
        a.text(
            b.units + 1,
            i,
            f"{b.inverse_concentration:.1f} of {int(b.units)}",
            va="center",
            fontsize=9.3,
        )
    a.set_yticks(y, q.study.str.removeprefix("Screened "))
    a.set_xlim(0, 41)
    a.set_ylim(6.5, -0.5)
    a.set_xlabel("Number of animals")
    legend(
        f,
        ["Recorded IDs", "Equivalent count under equal call shares"],
        [blue, rust],
        0.091,
    )
    finish(f, "22_concentration")
    f = page(
        "Different animal IDs can still share identical audio",
        "These are the supplied OpenFARM splits before screening. For all five species, the reported IDs in training and testing are disjoint.",
        "Each test file counts once. A repeated WAV digest identifies identical file contents. No matching digest does not exclude a shorter shared excerpt.",
    )
    b = v[v.study.str.startswith("Supplied split ")].copy()
    a = chart(f, "Test calls with a training digest match", 0.2, 0.693, 0.2, 0.515, "x")
    y = np.arange(len(b))
    a.set_yticks(y, b.study.str.removeprefix("Supplied split "))
    per = 100 * b.test_seen_sha256 / b.test_files
    a.barh(y, per, color=teal, height=0.46)
    a.set_xlim(0, 53)
    a.set_ylim(4.5, -0.5)
    for i, k in enumerate(b.itertuples()):
        a.text(
            100 * k.test_seen_sha256 / k.test_files + 0.72,
            i,
            f"{int(k.test_seen_sha256)} / {int(k.test_files)}",
            va="center",
            weight="bold",
        )
    a.set_xlabel("Percentage of test recordings")
    finish(f, "23_screening")
    f = page(
        "An archive audit cannot replace measured performance",
        "The left panel repeats the matched logistic comparisons with training refits. The right panel tests an earlier correction on seven held species.",
        "Left, intervals are the middle 95% of valid refits. Right, the mean comparator uses the other six species. All three estimates reuse the same assembled collection.",
    )
    g = read("audit_gaps")
    a = chart(f, "Gap in the goat context tasks", 0.094, 0.375, 0.23, 0.49, "x")
    a.axvline(0, c=grey, lw=0.9, ls="--")
    a.hlines([1, 0], g.refit_lo, g.refit_hi, color=teal, lw=2)
    a.scatter(g.gap, [1, 0], c=teal, s=44, zorder=4)
    a.set_yticks([1, 0], ["Italy", "UK"])
    a.set_ylim(-0.52, 1.52)
    a.set_xlabel("File minus held-group macro F1 (points)")
    for i, z in enumerate(g.gap):
        a.text(z, 1 - i + 0.16, f"{z:.2f}", ha="center", color=teal, weight="bold")
    q = read("audit_estimator")
    b = chart(f, "Error in the predicted valence gap", 0.585, 0.373, 0.23, 0.49)
    for i, (n, c, lab) in enumerate(
        [("Zero", grey, "None"), ("Mean", blue, "Mean"), ("Graph", rust, "Graph")]
    ):
        pos = np.arange(2) + 0.23 * (i - 1)
        b.bar(pos, q[n] * 100, color=c, width=0.215, label=lab)
        for x, val in zip(pos, q[n] * 100):
            b.text(x, val + 0.15, f"{val:.2f}", ha="center", fontsize=9)
    b.set_ylim(0, 10)
    b.set_ylabel("Mean absolute error (points)")
    b.set_xticks([0, 1], q.model)
    b.legend(ncol=3, frameon=False, loc="upper center", fontsize=9.2)
    finish(f, "24_audit_limits")


if __name__ == "__main__":
    spec()
    hierarchy()
    audit()
