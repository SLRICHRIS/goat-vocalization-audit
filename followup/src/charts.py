"""Draw the reciprocal recording experiment and held-species audit."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

T = Path("followup/tables")
P = Path("followup/figures")
P.mkdir(exist_ok=True, parents=True)
navy = "#112F47"
teal = "#007565"
blue = "#315BA6"
rust = "#B44722"
gray = "#4A6575"
grid = "#D7E5EA"
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": navy,
        "axes.labelcolor": navy,
        "xtick.color": gray,
        "ytick.color": gray,
        "axes.edgecolor": grid,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
        "ytick.major.size": 0,
        "xtick.major.size": 3,
    }
)


def canvas(title, sub, note):
    f = plt.figure(figsize=(11.25, 5.5))
    f.text(0.038, 0.91, title, size=17, weight="bold")
    f.text(0.038, 0.848, sub, size=10.7, color=gray)
    f.text(0.038, 0.038, note, size=9.3, color=gray)
    return f


def save(f, name):
    f.savefig(P / (name + ".pdf"), metadata={"CreationDate": None})
    f.savefig(P / (name + ".png"), dpi=175)
    plt.close(f)


def axis(f, left, width, main, bottom=0.18, height=0.54):
    a = f.add_axes([left, bottom, width, height])
    a.set_title(main, fontweight="bold", loc="left", pad=9, fontsize=11)
    a.grid(axis="y", color=grid, linewidth=0.7)
    return a


def read(name):
    return pd.read_csv(T / (name + ".csv"))


def exposure():
    m = read("exposure_doses")
    colors = [blue, teal]
    models = ["Logistic", "Forest"]
    names = ["Logistic regression", "Random forest"]
    f = canvas(
        "How much does a familiar recording group help?",
        "The same 754 clips appear throughout. Each step replaces training clips within the same context and keeps group counts fixed.",
        "Lines average the two reciprocal panels. Dots show allocation paths, not independent trials. The endpoints each use one allocation per panel.",
    )
    for j, (model, color) in enumerate(zip(models, colors)):
        a = axis(f, 0.084 + 0.48 * j, 0.397, names[j] + "   /   Macro F1")
        d = m[m.model == model]
        b = d.groupby("dose").mean(numeric_only=True)
        a.scatter(d.realized * 100, d.macro_f1, s=14, color=color, alpha=0.22, edgecolor="none")
        a.plot(b.realized * 100, b.macro_f1, "o-", c=color, lw=2, ms=5)
        a.set_xticks([0, 20, 40, 60, 80, 100])
        a.set_xlim(-4, 104)
        a.set_xlabel("Test groups represented in training (%)", labelpad=6)
        a.yaxis.set_major_formatter(PercentFormatter(1, 0))
        a.set_ylim(b.macro_f1.mean() - 0.085, b.macro_f1.mean() + 0.085)
        for i, ha, yy in [(0, "left", -16), (-1, "right", 9)]:
            a.annotate(
                f"{b.macro_f1.iloc[i]:.2%}",
                (b.realized.iloc[i] * 100, b.macro_f1.iloc[i]),
                ha=ha,
                xytext=(0, yy),
                textcoords="offset points",
                color=color,
                weight="bold",
            )
    save(f, "06_exposure_response")
    b = read("exposure_context")
    short = [
        "All contexts",
        "Feed distribution",
        "Heat",
        "Injury or death",
        "Reunion",
        "Mother–kid separation",
        "Parturition",
        "Unknown visitors",
        "Social isolation",
    ]
    f = canvas(
        "Swapping one recording group at a time",
        "Each mark gives the average change in probability assigned to the correct context. The two models use identical swaps.",
        "Bars show 95% pair-resampling intervals conditional on the fitted models. Social isolation contributes only seven matched pairs.",
    )
    for j, (model, color) in enumerate(zip(models, colors)):
        q = b[b.model == model].reset_index(drop=True)
        a = axis(f, 0.234 + 0.39 * j, 0.342, names[j], 0.185, 0.548)
        a.grid(False)
        a.axvline(0, c=gray, ls="--", lw=1)
        a.axhspan(-0.42, 0.42, color="#EFF6F8")
        y = np.arange(len(q))
        a.hlines(y, q.local_p_lo * 100, q.local_p_hi * 100, color=color, lw=1.8)
        a.scatter(q.local_p * 100, y, c=color, s=38, zorder=3, edgecolor="white", linewidth=0.5)
        a.set_yticks(
            y, [f"{s}   ({n})" for s, n in zip(short, q.pairs)] if j == 0 else [""] * len(y)
        )
        a.set_ylim(8.45, -0.45)
        a.set_xlim(min(-1, b.local_p_lo.min() * 100 - 0.6), b.local_p_hi.max() * 100 + 0.65)
        a.xaxis.set_major_locator(MaxNLocator(6))
        a.set_xlabel("Probability change (percentage points)")
    save(f, "07_local_swaps")
    c = read("exposure_contrasts")
    f = canvas(
        "How consistently does the effect appear across pairs?",
        "Each bar counts pairs of source groups. For each pair, only its training contribution changes. Positive values favour the seen source.",
        "The 216 comparisons share a training background. These distributions describe variation within the archive and do not imply 216 independent experiments.",
    )
    bounds = 100 * np.max(np.abs(c.local_p))
    bins = np.linspace(-np.ceil(bounds), np.ceil(bounds), 39)
    for j, (model, color) in enumerate(zip(models, colors)):
        vals = 100 * c[c.model == model].local_p
        a = axis(
            f, 0.083 + 0.48 * j, 0.397, names[j] + f"   /   {(vals > 0).sum()} of 216 positive"
        )
        h, edges = np.histogram(vals, bins)
        a.bar(
            edges[:-1],
            h,
            align="edge",
            width=np.diff(edges) * 0.92,
            color=[rust if t < 0 else color for t in edges[:-1]],
        )
        a.axvline(0, color=navy, linewidth=1)
        a.set_xlim(*((min(vals.min() - 1, -2), max(vals.max() + 1, 3))))
        a.set_xlabel("Correct-context probability change (points)")
        a.set_ylabel("Matched pairs")
    save(f, "08_pair_distribution")
    f = canvas(
        "A gain in score can depend on how calls are counted",
        "Endpoint differences compare 100% with 0% source exposure, averaged over reciprocal test panels. Each column uses the same calls.",
        "Equal group weighting gives each recording group the same influence. File weighting gives larger groups more influence. F1 is computed separately by panel.",
    )
    for j, (model, color) in enumerate(zip(models, colors)):
        z = m[m.model == model].drop(columns=["model"]).set_index("dose")
        a = axis(f, 0.081 + j * 0.48, 0.403, names[j], 0.187, 0.546)
        vals = (z.loc[100] - z.loc[0])[["macro_f1", "file_f1", "accuracy", "p_true"]].to_numpy(
            float
        ) * 100
        a.bar(range(4), vals, color=[color, gray, color, color], width=0.59)
        a.set_xticks(
            range(4),
            [
                "Macro F1\nby group",
                "Macro F1\nby file",
                "Accuracy\nby group",
                "Probability\nby group",
            ],
        )
        a.set_ylabel("Change (points)")
        a.set_ylim(min(-0.5, min(vals) - 1), max(vals) * 1.24)
        a.axhline(0, c=navy, lw=0.6)
        for x, v in enumerate(vals):
            a.text(x, v + max(vals) * 0.03, f"{v:+.2f}", ha="center", fontweight="bold")
    save(f, "09_endpoint_metrics")


def estimator():
    d = read("estimator_predictions").query("k==5")
    z = read("estimator_scores").query("k==5")
    h = read("estimator_features").query("k==5")
    models = ["Logistic", "ExtraTrees"]
    names = ["Logistic regression", "ExtraTrees"]
    keys = ["Zero", "Mean", "Exposure", "Affinity", "Concentration", "Linear", "Ridge", "Graph"]
    labels = [
        "No correction",
        "Mean of six species",
        "Caller exposure",
        "Acoustic affinity",
        "Label concentration",
        "Linear with intercept",
        "Ridge regression",
        "Proposed graph",
    ]
    f = canvas(
        "The proposed correction failed its held-species test",
        "Smaller errors are better. Each prediction uses the observed gaps of the other six species. Model families are evaluated separately.",
        "Mean absolute error in predicted macro F1 on unseen animals. Exact hash matching gives the same result as no correction after duplicate screening.",
    )
    for j, name in enumerate(names):
        a = axis(f, 0.20 + 0.405 * j, 0.353, name, 0.18, 0.56)
        a.grid(False)
        b = z[z.model == models[j]].set_index("method").loc[keys]
        a.barh(
            range(len(keys)),
            b.mae * 100,
            color=[rust if k == "Graph" else teal if k == "Mean" else blue for k in keys],
            height=0.64,
        )
        a.set_yticks(range(len(keys)), labels if j == 0 else [""] * len(keys))
        a.set_xlim(0, 9.1)
        a.invert_yaxis()
        for i, v in enumerate(b.mae):
            a.text(v * 100 + 0.14, i, f"{v * 100:.2f}", va="center", size=9.4)
        a.set_xlabel("Mean absolute error (points)")
    save(f, "21_estimator_comparison")
    f = canvas(
        "Which species defeat the correction?",
        "The observed gap is file-split macro F1 minus unseen-animal macro F1. A negative gap means that unseen animals scored higher.",
        "Each line connects the proposal to the observed result. The five fold assignments are averaged before fitting. None of the seven species is an external archive.",
    )
    for j, name in enumerate(names):
        a = axis(f, 0.205 + 0.402 * j, 0.347, name, 0.215, 0.525)
        b = d[(d.method == "Graph") & (d.model == models[j])].sort_values("species")
        a.grid(False)
        a.axvline(0, color=gray, lw=0.8, ls="--")
        y = np.arange(len(b))
        a.hlines(y, b.observed_gap * 100, b.predicted_gap * 100, color=grid, lw=3)
        a.scatter(b.observed_gap * 100, y, s=42, color=teal, label="Observed", zorder=3)
        a.scatter(
            b.predicted_gap * 100, y, s=40, marker="D", color=rust, label="Graph estimate", zorder=4
        )
        a.set_yticks(y, b.species.tolist() if j == 0 else [""] * len(b))
        a.invert_yaxis()
        a.set_xlim(-3, 18)
        a.set_xlabel("Gap (percentage points)")
    a.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(-0.08, -0.19))
    save(f, "22_estimator_species")
    f = canvas(
        "Caller overlap is high across all seven species",
        "The left panel measures caller reuse. The right panel shows how often five acoustically similar training clips belong to that same animal.",
        "The expected share uses the caller’s training frequency. Values average over test clips and five split repetitions. Similarity uses 14 standardized audio features.",
    )
    for j, main in enumerate(
        ["Test clips with a familiar caller", "Same caller among five neighbours"]
    ):
        a = axis(f, 0.204 + 0.407 * j, 0.343, main, 0.218, 0.518)
        y = np.arange(len(h))
        a.grid(False)
        a.set_yticks(y, h.species if j == 0 else [""] * len(y))
        a.invert_yaxis()
        if not j:
            a.barh(y, h.exposure, height=0.56, color=blue)
            for i, v in enumerate(h.exposure):
                a.text(
                    v - 0.02,
                    i,
                    f"{v:.1%}",
                    color="white",
                    weight="bold",
                    ha="right",
                    va="center",
                    fontsize=9,
                )
            a.set_xlim(0, 1.01)
        else:
            a.barh(y - 0.16, h.id_neighbour_fraction, height=0.31, color=teal, label="Observed")
            a.barh(
                y + 0.16,
                h.id_neighbour_fraction - h.affinity,
                height=0.31,
                color=gray,
                label="Expected by frequency",
            )
            a.legend(
                frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.105), fontsize=9
            )
        a.xaxis.set_major_formatter(PercentFormatter(1, 0))
    save(f, "23_estimator_inputs")


def blocks():
    scores = read("blocks_scores")
    f = canvas(
        "Do nearby filenames also predict acoustic performance?",
        "Each histogram shows 99 assignments with matched class, file and group counts. The vertical line holds consecutive numbers together.",
        "The models use only audio features. The comparison covers 4,142 files after removing the mixed-context group. The archive provides no recording chronology.",
    )
    for j, (model, name) in enumerate(
        [("Logistic", "Logistic regression"), ("Forest", "Random forest")]
    ):
        b = scores[scores.model == model]
        z = b.macro_f1.iloc[0] * 100
        null = b.macro_f1.iloc[1:] * 100
        a = axis(f, 0.081 + 0.48 * j, 0.40, name)
        a.hist(
            null, bins=13, color=blue, edgecolor="white", label=f"Shuffled mean {null.mean():.2f}%"
        )
        a.axvline(z, color=rust, lw=2.4, label=f"Consecutive {z:.2f}%")
        a.set_ylim(0, a.get_ylim()[1] * 1.39)
        a.set_xlabel("Out-of-fold macro F1 (%)")
        a.set_ylabel("Assignments")
        a.legend(loc="upper center", frameon=False, fontsize=9.3)
    save(f, "10_numeric_blocks")


def alignment():
    q = read("alignment_context")
    b = read("alignment_scores")
    f = canvas(
        "Which contexts lose recall when neighbours stay together?",
        "Positive values mean a higher recall after shuffling. Markers on the right show paired differences under 20 other fold alignments.",
        "Recall is specific to one context. Macro F1 averages all eight class scores. The 20 alignments reuse calls and serve as sensitivity checks.",
    )
    short = [
        "Feed distribution",
        "Heat",
        "Injury or death",
        "Reunion",
        "Mother–kid separation",
        "Parturition",
        "Unknown visitors",
        "Social isolation",
    ]
    a = axis(f, 0.191, 0.366, "Recall loss by context", 0.23, 0.487)
    g = axis(f, 0.64, 0.318, "Overall macro F1 loss", 0.23, 0.487)
    a.grid(False)
    a.axvline(0, c=gray, lw=0.8, ls="--")
    y = np.arange(8)
    for j, model in enumerate(["Logistic", "Forest"]):
        name = ["Logistic regression", "Random forest"][j]
        color = [blue, teal][j]
        a.scatter(
            100 * q[q.model == model].loss, y + 0.18 * (2 * j - 1), color=color, s=34, label=name
        )
        z = b[b.model == model].sort_values("trial")
        g.plot(z.trial, z.loss * 100, color=color, marker="o", ms=4, lw=1.2)
    a.set_yticks(y, short)
    a.invert_yaxis()
    a.set_xlabel("Shuffled minus consecutive (points)")
    a.xaxis.set_major_locator(MaxNLocator(6))
    a.set_xlim(min(0, q.loss.min() * 100) - 1, q.loss.max() * 100 + 1)
    g.set_xlabel("Alternative alignment")
    g.set_ylabel("Difference (points)")
    g.set_xticks([1, 5, 10, 15, 20])
    g.set_ylim(min(0, b.loss.min() * 100) - 0.2, b.loss.max() * 100 + 1)
    a.legend(loc="upper center", bbox_to_anchor=(0.87, -0.232), frameon=False, ncol=2)
    save(f, "24_block_sensitivity")


if __name__ == "__main__":
    alignment()
    blocks()
    exposure()
    estimator()
