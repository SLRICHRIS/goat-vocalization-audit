"""Draw figures 01–15, 30, 35 and 36 of the follow-up analysis."""

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt
from design import P, T
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
from scores import AUDIO, COMMON, read_model
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

navy = "#112f47"
teal = "#007565"
blue = "#315ba6"
rust = "#b44722"
gold = "#ae7212"
muted = "#405d73"
grid = "#d7e4ec"
sky = "#abd0e4"
cm = LinearSegmentedColormap.from_list("seq", ["#eff6fa", "#93c9d3", "#08776d", "#0b3048"])
div = LinearSegmentedColormap.from_list(
    "delta", ["#a6411c", "#fdf5f1", "#f4f8fb", "#85b9e2", "#193e83"]
)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": navy,
        "axes.labelcolor": muted,
        "axes.edgecolor": grid,
        "xtick.color": muted,
        "ytick.color": muted,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.axisbelow": True,
        "axes.titleweight": "bold",
        "axes.titlecolor": navy,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "pdf.fonttype": 42,
    }
)
names = {
    "Majority": "Majority",
    "Logistic": "Logistic",
    "SVM": "SVM",
    "Forest": "Random forest",
    "XGBoost": "XGBoost",
    "WaveCNN": "Waveform CNN",
    "ResNet18": "ResNet-18 (small)",
    "YAMNet": "YAMNet + linear",
}
short = ["Feed", "Heat", "Injury", "Reunion", "Separation", "Birth", "Visitors", "Isolation"]
cols = [teal, blue, rust, gold, "#75539f", "#b23462", "#2c889e"]


def read(n):
    return pd.read_csv(T / (n + ".csv"))


def start(title, sub, n=1, h=5.45, left=0.18, bottom=0.18, top=0.76, right=0.96, space=0.25):
    fig, ax = plt.subplots(1, n, figsize=(11.25, h), squeeze=False)
    fig.subplots_adjust(left=left, bottom=bottom, right=right, top=top, wspace=space)
    fig.text(0.036, 1 - 0.38 / h, title, fontsize=16.5, weight="bold")
    fig.text(0.036, 1 - 0.68 / h, sub, color=muted, fontsize=10.2)
    return fig, ax[0] if n > 1 else ax[0, 0]


def finish(f, n, stem, note):
    f.text(0.036, 0.033, f"{n:02d}    /    " + note, color=muted, fontsize=9.0)
    dest = P / f"{n:02d}_{stem}"
    f.savefig(str(dest) + ".pdf", metadata={"CreationDate": None})
    f.savefig(str(dest) + ".png", dpi=175)
    plt.close(f)


def pct(ax):
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="x", color=grid)


def mat(ax, z, rows, columns, hi=1, lo=0, palette=cm, delta=False, numeric=False):
    ax.imshow(z, cmap=palette, vmin=lo, vmax=hi, aspect="auto")
    ax.set_xticks(range(len(columns)), columns, fontsize=9)
    ax.set_yticks(range(len(rows)), rows, fontsize=9)
    for (i, j), v in np.ndenumerate(z):
        light = (v - lo) / (hi - lo) > (0.73 if delta else 0.55) or (delta and v < lo * 0.7)
        value = f"{v:.0f}" if numeric else (f"{v * 100:+.1f}" if delta else f"{v * 100:.1f}")
        ax.text(
            j,
            i,
            value,
            va="center",
            ha="center",
            color="white" if light else navy,
            fontsize=9.4,
            weight="bold" if light else "normal",
        )


def intervals(ax, a, group, color, y=0):
    r = a.loc[group]
    for j, row in enumerate(r.itertuples()):
        ax.plot([row.low, row.high], [j + y, j + y], color=color, lw=2)
        ax.scatter(row.macro_f1, j + y, s=38, color=color, zorder=3)


def main():
    allscores = read("scores_benchmark")
    scores = allscores.query('study=="IT" and task=="context" and seed==42')
    models = COMMON + AUDIO
    proper = [m for m in models if m != "Majority"]
    s = (
        scores[scores.protocol == "linked"]
        .sort_values("macro_f1", ascending=False)
        .set_index("model")
    )
    order = s.index.to_list()
    fig, ax = start(
        "How well do models classify eight Italian contexts?",
        "Macro F1 on 4,147 recordings. Each prediction holds out the entire linked recording group.",
        left=0.205,
        right=0.80,
    )
    intervals(ax, s, order, teal)
    for j, t in enumerate(s.itertuples()):
        ax.text(
            1.03,
            j,
            f"{t.macro_f1 * 100:4.1f}%   [{t.low * 100:.1f}, {t.high * 100:.1f}]",
            transform=ax.get_yaxis_transform(),
            va="center",
            fontsize=9,
        )
    ax.set_yticks(range(len(order)), [names[m] for m in order])
    ax.invert_yaxis()
    pct(ax)
    ax.set_xlim(0, max(0.65, s.high.max() + 0.02))
    ax.set_xlabel("Out-of-fold macro F1")
    finish(
        fig,
        1,
        "context_benchmark",
        "Lines show 95% recording-group bootstrap intervals conditional on held-out predictions. Neural seed 42.",
    )
    fig, axs = start(
        "Which Italian contexts are confused?",
        "Random forest. Each row gives the percentage assigned to each predicted class. Columns run in the same order as rows.",
        2,
        h=6.15,
        left=0.124,
        bottom=0.17,
        top=0.775,
        space=0.28,
    )
    for ax, k, t in zip(axs, ["random", "linked"], ["Random files", "Separate recording groups"]):
        df = read_model("IT", "Forest").query('task=="context" and protocol==@k')
        mat(ax, confusion_matrix(df.truth, df.pred, normalize="true"), short, list("12345678"))
        ax.set_title(t, pad=10)
        ax.set_yticklabels([f"{i + 1}  {x}" for i, x in enumerate(short)])
        ax.set_xlabel("Predicted context number")
    finish(
        fig,
        2,
        "confusion",
        "Rows are true labels. Injury includes death. Reunion and separation concern mothers and kids. Birth denotes parturition.",
    )
    binary = {}
    for name in proper:
        df = read_model("IT", name).query('task=="isolation" and protocol=="linked" and seed==42')
        binary[name] = (df.truth.to_numpy(), df.p1.to_numpy())
    for n in [3, 4]:
        roc = n == 3
        title = (
            "Detection of isolation across decision thresholds"
            if roc
            else "How often is a predicted isolation recording correct?"
        )
        fig, ax = start(
            title,
            "Italian isolation against all other contexts. Held-out recording groups. Isolation accounts for 146 of 4,147 recordings.",
            left=0.105,
            right=0.656,
            bottom=0.20,
            top=0.8,
        )
        for (key, (y, p)), col in zip(binary.items(), cols):
            if roc:
                x, v, _ = roc_curve(y, p)
                met = roc_auc_score(y, p)
            else:
                v, x, _ = precision_recall_curve(y, p)
                met = average_precision_score(y, p)
            ax.plot(x, v, color=col, lw=1.5, label=f"{names[key]}   {met:.3f}")
        if roc:
            ax.plot([0, 1], [0, 1], ls="--", color=muted)
        else:
            ax.axhline(y.mean(), ls="--", color=muted)
        ax.set_xlim(-0.005, 1.005)
        ax.set_ylim(-0.01, 1.02)
        ax.grid(color=grid)
        ax.set_xlabel("False-positive rate" if roc else "Recall")
        ax.set_ylabel("True-positive rate" if roc else "Precision")
        ax.legend(
            loc="center left",
            bbox_to_anchor=(1.02, 0.53),
            frameon=False,
            title="AUROC" if roc else "Average precision",
        )
        finish(
            fig,
            n,
            "roc" if roc else "precision_recall",
            "Dashed line shows the no-skill reference. Neural curves use the isolation probability of the context model, seed 42.",
        )
    fig, ax = start(
        "Does model confidence match observed accuracy?",
        "Italian eight-context test. Each marker summarises a confidence bin with at least ten held-out predictions.",
        left=0.105,
        right=0.68,
        bottom=0.19,
        top=0.79,
    )
    ax.plot([0, 1], [0, 1], ls="--", color=muted)
    for m, color in zip(proper, cols):
        df = read_model("IT", m).query('task=="context" and protocol=="linked" and seed==42')
        p = df[[f"p{i}" for i in range(8)]].max(axis=1)
        b = (
            pd.DataFrame(dict(conf=p, hit=df.truth == df.pred))
            .groupby(np.minimum((p * 10).astype(int), 9))
            .agg(conf=("conf", "mean"), accuracy=("hit", "mean"), n=("hit", "size"))
            .query("n>=10")
        )
        ax.plot(
            b.conf,
            b.accuracy,
            "o-",
            ms=4,
            color=color,
            label=f"{names[m]}   {s.loc[m, 'ece_top10']:.3f}",
        )
    ax.set(
        xlim=(0, 1), ylim=(0, 1), xlabel="Mean top-class probability", ylabel="Observed accuracy"
    )
    ax.legend(
        loc="center left", bbox_to_anchor=(1.03, 0.50), frameon=False, title="Calibration error"
    )
    ax.grid(color=grid)
    finish(
        fig,
        5,
        "calibration",
        "Error uses all ten equal-width bins weighted by file count. The dashed line represents perfect calibration.",
    )
    c = read("scores_by_label").query('study=="IT" and task=="context" and seed==42')
    ll = c[c.protocol == "linked"].pivot(index="model", columns="label", values="f1").loc[order]
    fig, ax = start(
        "Performance differs across contexts",
        "F1 for each class in percent, evaluated on previously unseen recording groups.",
        left=0.20,
        bottom=0.14,
        top=0.80,
    )
    mat(ax, ll.to_numpy(), [names[m] for m in order], short, 0.8)
    finish(
        fig,
        6,
        "class_scores",
        "One row per model. All classes receive the same weight in macro F1. Neural seed 42.",
    )
    q = read("italy_removal_summary")
    ab = ["Logistic", "Forest", "XGBoost"]
    rkeys = ["identical", "direct_1000", "direct_500", "direct_250", "connected", "source"]
    rlabels = ["Whole file", "≥1 s", "≥500 ms", "≥250 ms", "Connected", "All groups"]
    fig, ax = start(
        "How much does the choice of training exclusions matter?",
        "Same 837 test files in every comparison. Each rule is applied separately. The horizontal axis lists the training files retained.",
        left=0.10,
        bottom=0.21,
        top=0.76,
    )
    for m, col in zip(ab, cols):
        v = q.query('model==@m and control=="class"').set_index("removal").loc[rkeys]
        ax.plot(
            range(7),
            [v.original_f1.iloc[0], *v.right_f1],
            marker="o",
            color=col,
            lw=2,
            label=names[m],
        )
    ax.set_xticks(range(7), ["Original\n3,310"] + [f"{l}\n{n:,}" for l, n in zip(rlabels, v.train)])
    ax.set_ylabel("Macro F1")
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.grid(axis="y", color=grid)
    ax.legend(loc="lower left", frameon=False, ncol=3)
    ax.set_ylim(0.23, 0.67)
    finish(
        fig,
        7,
        "removals",
        "Connected also removes indirect links. All groups excludes every training stem linked to any test stem.",
    )
    d = read("italy_design")
    it = d.query("supplied==0").copy()
    v = it.longest_cross_s
    idx = np.select([~it.same_stem_as_train, v < 0.25, v < 0.5, v < 1], [0, 1, 2, 3], default=4)
    fig, ax = start(
        "Was a prediction correct more often when audio was shared?",
        "Original archive split. Points show the fraction of correct eight-context predictions within each exposure category.",
        left=0.22,
        bottom=0.20,
        top=0.79,
        right=0.94,
    )
    yy = np.arange(5)
    for j, (m, col) in enumerate(zip(ab, cols)):
        z = read("italy_removal_" + m)
        assert np.array_equal(z.row, it.row)
        rates = [(z.original == z.truth)[idx == i].mean() for i in yy]
        ax.scatter(rates, yy + (j - 1) * 0.16, s=53, color=col, label=names[m])
    ax.set_yticks(
        yy,
        [
            f"{t}  ({(idx == i).sum()})"
            for i, t in enumerate(
                [
                    "New group",
                    "Same stem only",
                    "250 to <500 ms",
                    "500 to <1,000 ms",
                    "At least 1 second",
                ]
            )
        ],
    )
    ax.invert_yaxis()
    pct(ax)
    ax.set_xlim(0, 1)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.09), ncol=3, frameon=False)
    finish(
        fig,
        8,
        "exposure_accuracy",
        "The context mix varies between categories. Raw accuracy differences do not measure the effect of training exposure.",
    )
    fig, axs = start(
        "The comparison changes when training size is held fixed",
        "Macro F1 after targeted removal and three removal controls. Bars show mean scores across matched training subsets.",
        2,
        left=0.145,
        top=0.745,
        bottom=0.19,
        space=0.31,
    )
    for ax, key, title in zip(
        axs,
        ["direct_250", "source"],
        ["Direct overlaps • 3,133 retained", "All linked groups • 589 retained"],
    ):
        v = q[q.removal == key].pivot(index="model", columns="control", values="left_f1").loc[ab]
        v["target"] = (
            q.query('removal==@key and control=="class"').set_index("model").loc[ab].right_f1
        )
        for j, (k, label, col) in enumerate(
            zip(
                ["random", "class", "block", "target"],
                ["Random", "Class matched", "Block sampled", "Targeted"],
                [sky, blue, gold, teal],
            )
        ):
            ax.barh(np.arange(3) + 0.17 * (j - 1.5), v[k], height=0.155, color=col, label=label)
        ax.set_yticks(range(3), [names[m] for m in ab])
        ax.invert_yaxis()
        ax.set_xlim(0, 0.7)
        pct(ax)
        ax.set_title(title, fontsize=10.5)
    fig.legend(
        *axs[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.51, 0.061),
        ncol=4,
        frameon=False,
    )
    finish(
        fig,
        9,
        "matched_controls",
        "Block sampling takes groups within class until the exact count is reached. The last group may be partial.",
    )
    fig, ax = start(
        "Sensitivity to the overlap definition",
        "Class-matched control minus targeted removal. Positive differences favour training sets that can contain shared sources.",
        left=0.16,
        right=0.95,
        bottom=0.21,
        top=0.79,
    )
    for j, (m, col) in enumerate(zip(ab, cols)):
        v = q.query('model==@m and control=="class"').set_index("removal").loc[rkeys]
        ax.barh(
            np.arange(len(v)) + 0.21 * (j - 1), 100 * v.gap, height=0.19, color=col, label=names[m]
        )
    ax.invert_yaxis()
    ax.set_yticks(range(6), rlabels)
    ax.axvline(0, color=navy, lw=0.8)
    ax.grid(axis="x", color=grid)
    ax.legend(frameon=False, loc="upper right")
    ax.set_xlabel("Macro F1 gap in percentage points")
    finish(
        fig,
        10,
        "removal_gaps",
        "Each control removes the same number of files by class. Conditions overlap and their effects cannot be added.",
    )
    fig, axs = start(
        "Direct overlap and recording-group exposure give different results",
        "Differences in eight-context macro F1, with 95% paired intervals from 10,000 resamples of the 509 test groups.",
        2,
        left=0.143,
        right=0.975,
        top=0.75,
        bottom=0.2,
        space=0.32,
    )
    for ax, k, t in zip(
        axs,
        ["direct_250", "source"],
        ["Direct overlap of at least 250 ms", "All linked recording groups"],
    ):
        v = q.query('removal==@k and control=="class"').set_index("model").loc[ab]
        ax.axvline(0, color=rust, ls="--", lw=1)
        for j, r in enumerate(v.itertuples()):
            ax.plot([100 * r.lo, 100 * r.hi], [j] * 2, color=blue, lw=2)
            ax.scatter(100 * r.gap, j, color=teal, s=54, zorder=3)
            ax.text(100 * r.gap, j - 0.18, f"{100 * r.gap:+.2f}", ha="center", fontsize=9)
        ax.set_yticks(range(3), [names[m] for m in ab])
        ax.set_xlim(-3.5, 15)
        ax.set_ylim(2.45, -0.52)
        ax.grid(axis="x", color=grid)
        ax.set_xlabel("Control minus targeted removal (points)")
        ax.set_title(t, fontsize=11)
    finish(
        fig,
        11,
        "removal_intervals",
        "Intervals condition on fitted predictions. They exclude training-sample uncertainty. Each panel keeps its training size fixed.",
    )
    fig, ax = start(
        "Holding recording groups together changes the score",
        "Each point summarises 4,147 held-out predictions. Both conditions use the same eight context labels.",
        left=0.204,
        bottom=0.21,
        top=0.79,
    )
    for j, model in enumerate(order):
        a = scores[scores.model == model].set_index("protocol").macro_f1
        ax.plot([a["random"], a["linked"]], [j] * 2, color=sky, lw=3)
        for ix, col, lab in [
            ("random", rust, "Random files"),
            ("linked", teal, "Separate recording groups"),
        ]:
            ax.scatter(a[ix], j, color=col, label=lab if not j else None, s=48, zorder=3)
    ax.set_yticks(range(len(order)), [names[m] for m in order])
    ax.invert_yaxis()
    pct(ax)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.09), ncol=2)
    finish(
        fig,
        12,
        "split_comparison",
        "Macro F1 by model, using seed 42. The majority predictions coincide. The recorded group is a filename-based proxy.",
    )
    fig, ax = start(
        "Performance varies between held-out folds",
        "Five per-fold macro F1 scores per model. Coloured diamonds give the score pooled across all out-of-fold predictions.",
        left=0.204,
        top=0.80,
        bottom=0.18,
    )
    folds = read("scores_folds").query(
        'study=="IT" and task=="context" and seed==42 and protocol=="linked"'
    )
    for j, m in enumerate(order):
        vals = folds.loc[folds.model == m, "macro_f1_fixed_labels"].to_numpy()
        ax.hlines(j, vals.min(), vals.max(), color=sky, lw=2)
        ax.scatter(vals, j + np.linspace(-0.12, 0.12, len(vals)), s=30, color=blue, alpha=0.72)
        ax.scatter(s.macro_f1[m], j, marker="D", color=rust, s=40, zorder=4)
    ax.set_yticks(range(len(order)), [names[m] for m in order])
    ax.invert_yaxis()
    pct(ax)
    ax.set_xlabel("Macro F1")
    finish(
        fig,
        13,
        "fold_variation",
        "Folds share training data. The spread of these points is descriptive and does not provide a confidence interval.",
    )
    fig, ax = start(
        "Which contexts are most sensitive to splitting?",
        "Random-file F1 minus linked-group F1 in percentage points. Negative values indicate higher performance with grouped testing.",
        left=0.20,
        bottom=0.15,
        top=0.79,
    )
    rr = c[c.protocol == "random"].pivot(index="model", columns="label", values="f1").loc[order]
    hi = max(0.05, abs((rr - ll).to_numpy()).max())
    mat(ax, (rr - ll).to_numpy(), [names[m] for m in order], short, hi, -hi, div, True)
    finish(
        fig,
        14,
        "context_gap",
        "Context scores use the same observations across the two protocols. Comparisons are exploratory.",
    )
    fig, ax = start(
        "Do model rankings depend on the evaluation split?",
        "Ranking by eight-context macro F1. The supplied test set contains 837 files. Both cross-validation designs cover all 4,147.",
        left=0.22,
        right=0.77,
        top=0.79,
        bottom=0.15,
    )
    k = (
        scores.pivot(index="model", columns="protocol", values="macro_f1")
        .loc[proper, ["supplied", "random", "linked"]]
        .rank(ascending=False)
    )
    for i, m in enumerate(proper):
        a = k.loc[m].to_numpy()
        ax.plot(range(3), a, "o-", color=cols[i], lw=2)
        ax.text(-0.05, a[0], f"{names[m]}  {int(a[0])}", va="center", ha="right", color=cols[i])
        ax.text(2.05, a[-1], f"{int(a[-1])}  {names[m]}", va="center", color=cols[i])
    ax.set(
        xticks=range(3),
        xticklabels=["Supplied split", "Random files", "Separate groups"],
        yticks=[],
        ylim=(7.5, 0.5),
        xlim=(-0.018, 2.018),
    )
    finish(
        fig,
        15,
        "model_rank",
        "Neural seed 42. Rankings are descriptive. The supplied and cross-validated scores have different denominators.",
    )
    extra()


def extra():
    t = (
        read("italy_treeshap")
        .groupby(["protocol", "feature"])
        .mean(numeric_only=True)
        .mean_absolute_shap.unstack("protocol")
        .sort_values("linked", ascending=False)
        .head(8)
    )
    fig, axs = start(
        "Which measurements and regions affect predictions?",
        "Italy, eight contexts. Left shows tree contributions. Right shows the change when a spectrogram region is masked.",
        2,
        left=0.16,
        right=0.96,
        top=0.76,
        bottom=0.21,
        space=0.51,
        h=5.6,
    )
    ax = axs[0]
    yy = np.arange(len(t))
    for k, col, l, j in [
        ("random", blue, "Random files", -0.15),
        ("linked", teal, "Separate groups", 0.15),
    ]:
        ax.barh(yy + j, t[k], color=col, label=l, height=0.28)
    ax.set_yticks(
        yy,
        [
            {
                "amp_change_db": "Level change",
                "active_s": "Activity",
                "amp_iqr_db": "Level IQR",
                "centroid_hz": "Centroid",
                "rolloff85_hz": "Rolloff",
            }.get(x, x)
            for x in t.index
        ],
    )
    ax.invert_yaxis()
    ax.set_title("XGBoost • top eight features", fontsize=11)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_xlabel("Mean absolute TreeSHAP value")
    ax.grid(axis="x", color=grid)
    ax = axs[1]
    v = read("IT_occlusion")
    loss = (v.mean_probability_loss * v.n).groupby([v.axis, v.segment]).sum() / v.n.groupby(
        [v.axis, v.segment]
    ).sum()
    vals = 100 * np.r_[loss["time"].to_numpy(), loss["mel"].to_numpy()]
    ax.barh(yy, vals, color=[blue] * 4 + [teal] * 4, height=0.66)
    ax.axvline(0, color=navy, lw=0.8)
    ax.set_yticks(
        yy,
        [
            "Time 1 (start)",
            "Time 2",
            "Time 3",
            "Time 4 (end)",
            "Mel 1 (low)",
            "Mel 2",
            "Mel 3",
            "Mel 4 (high)",
        ],
        fontsize=9,
    )
    ax.set_xlabel("Loss in true-class probability (points)")
    ax.set_title("ResNet-18 • held-out groups", fontsize=11)
    ax.invert_yaxis()
    ax.grid(axis="x", color=grid)
    finish(
        fig,
        30,
        "attribution",
        "Tree scores use logit units. The network masks one quarter of the time or mel axis at the training mean. Panels use different scales.",
    )
    u = read("stress_scores")
    fig, axs = start(
        "A controlled test of recording-group exposure",
        "Reassign fold membership within each class, preserving every fold’s label counts. Each design is repeated with five seeds.",
        2,
        left=0.1,
        right=0.96,
        top=0.75,
        bottom=0.21,
        space=0.28,
        h=5.35,
    )
    for ax, k, t, col in zip(
        axs,
        ["Logistic", "Forest40"],
        ["Logistic regression", "Random forest • 40 trees"],
        [teal, blue],
    ):
        d = u[u.model == k]
        for _, b in d.groupby("seed"):
            ax.plot(b.pct, b.f1, "o-", color=sky, ms=3, lw=1.2)
        m = d.groupby("pct").f1.mean()
        ax.plot(m.index, m.values, "o-", color=col, lw=2.4, ms=5)
        ax.set_xticks([0, 10, 25, 50, 75, 100])
        ax.set_title(t, fontsize=11)
        ax.set_xlabel("Files eligible for reassignment (%)")
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y", color=grid)
    axs[0].set_ylabel("Out-of-fold macro F1")
    finish(
        fig,
        35,
        "split_stress",
        "Dark curves average the five designs. The horizontal axis is a share of fold assignments, not a fraction of copied audio.",
    )
    q = read("species_scores")
    z = read("species_equal_id")
    fig, axs = start(
        "How much does a prolific animal influence the gap?",
        "Within-species valence classification. The gap is file-split macro F1 minus unseen-animal macro F1 in points.",
        2,
        left=0.20,
        right=0.955,
        top=0.755,
        bottom=0.19,
        space=0.15,
        h=5.35,
    )
    labels = q.query('model=="ExtraTrees"').sort_values("gap", ascending=False).species
    for i, (ax, k) in enumerate(zip(axs, ["Logistic", "ExtraTrees"])):
        x = q[q.model == k].set_index("species").loc[labels].gap * 100
        y = z[z.model == k].set_index("species").loc[labels].gap * 100
        ax.axvline(0, ls="--", lw=1, color=muted)
        ax.hlines(range(7), x, y, color=sky, lw=2.5)
        ax.scatter(x, range(7), color=rust, s=45, label="Equal files", zorder=3)
        ax.scatter(y, range(7), color=teal, s=44, marker="D", label="Equal animals", zorder=4)
        ax.set_yticks(range(7), labels if i == 0 else [""] * 7)
        ax.invert_yaxis()
        ax.set_title("Logistic regression" if i == 0 else "ExtraTrees")
        ax.grid(axis="x", color=grid)
    lim = [min(ax.get_xlim()[0] for ax in axs), max(ax.get_xlim()[1] for ax in axs)]
    for ax in axs:
        ax.set_xlim(*lim)
    fig.legend(
        *axs[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.52, 0.054),
        ncol=2,
        frameon=False,
    )
    finish(
        fig,
        36,
        "animal_weights",
        "Identical predictions receive different evaluation weights. Animals have equal total weight within each species in the teal series.",
    )


if __name__ == "__main__":
    main()
