"""Vector figures from verified measurements. Plot the actual archive waveform example."""

import matplotlib as mpl

mpl.use("Agg")
import io
import sys
import wave as wavreader
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

figdir = Path("figures")
figdir.mkdir(exist_ok=True)
ink = "#102C45"
teal = "#027669"
blue = "#315BA6"
orange = "#BD5024"
pale = "#B7CEDE"
gold = "#CA8C27"
sub = "#375568"
line = "#DBE5EB"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.edgecolor": line,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "xtick.color": sub,
        "ytick.color": sub,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def read(n):
    return pd.read_csv("results/" + n + ".csv")


def save(fig, key):
    for ext in ("pdf", "png"):
        fig.savefig(figdir / (key + "." + ext), dpi=220, facecolor="white")
    plt.close(fig)


def grid(a, axis="x"):
    a.set_axisbelow(True)
    a.grid(visible=True, axis=axis, c=line, lw=0.75)


def title(a, s):
    a.set_title(s, loc="left", pad=9)


def benchmark():
    d = read("linkage_results")
    selection = [
        ("IT", "ALL"),
        ("IT", "Social isolation"),
        ("UK", "ShortIsolation"),
        ("UK", "FoodFrustration"),
    ]
    names = [
        "Italy  •  All contexts",
        "Italy  •  Isolation",
        "UK  •  Isolation",
        "UK  •  Frustration",
    ]
    fig, ax = plt.subplots(figsize=(9.4, 3.05))
    fig.subplots_adjust(left=0.238, right=0.955, top=0.81, bottom=0.14)
    for i, (db, c) in enumerate(selection):
        row = d[(d.study == db) & (d.context == c)].set_index("window")
        a = row.loc["calls"]
        b = row.loc["peak350"]
        y = 3 - i
        ax.barh(y + 0.16, a.rate, 0.255, color=teal, label="Full recordings" if i == 0 else "")
        ax.barh(y - 0.16, b.rate, 0.255, color=blue, label="350 ms excerpts" if i == 0 else "")
        ax.vlines(
            a.expected_rate,
            y - 0.33,
            y + 0.33,
            color=orange,
            lw=3,
            label="Expected under label swaps" if i == 0 else "",
        )
        for off, v in [(0.16, a), (-0.16, b)]:
            ax.text(
                v.rate + 0.013,
                y + off,
                f"{int(v.hits)}/{int(v.n)}",
                va="center",
                fontsize=9.2,
                fontweight="bold",
            )
        if i < 3:
            ax.axhline(y - 0.5, lw=0.65, c=line)
    ax.set_yticks(range(3, -1, -1), names)
    ax.tick_params(axis="y", pad=10)
    ax.set_xlim(0, 0.88)
    ax.set_xticks(np.arange(0, 0.81, 0.2))
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    grid(ax)
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(-0.33, 1.04), frameon=False, fontsize=9.7)
    save(fig, "01_match_rates")


def wave():
    z = zipfile.ZipFile(sys.argv[1])
    p = read("IT_integrity_pairs")
    top = (
        p[(p.file_a.str.contains("Social isolation")) & (p.cross_split == 1)]
        .nlargest(1, "identical_run_s")
        .iloc[0]
    )
    fig, ax = plt.subplots(figsize=(9.4, 2.35))
    fig.subplots_adjust(left=0.135, right=0.97, top=0.84, bottom=0.23)
    total = top.identical_run_s
    ax.axvspan(0, total, color="#D7F2EB", zorder=0)
    amp = 0
    signal = []
    for label, col in [("b", teal), ("a", blue)]:
        with wavreader.open(io.BytesIO(z.read(top["file_" + label]))) as w:
            sr = w.getframerate()
            x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(float)
        t = (np.arange(len(x)) - top["run_start_" + label]) / sr
        signal.append((t, x, col))
        amp = max(amp, abs(x).max())
    for y, (t, x, col) in zip([1, 0], signal):
        ax.plot(t, 0.45 * x / amp + y, c=col, lw=0.46, rasterized=False)
    ax.text(
        total / 2,
        1.52,
        f"{int(top.identical_run_samples):,} identical samples  •  {total:.3f} s",
        color=teal,
        ha="center",
        va="bottom",
        fontsize=10,
        fontweight="bold",
    )
    ax.set_yticks([1, 0], ["Train  •  s1", "Test  •  s7"])
    ax.set_xlim(min(t.min() for t, x, c in signal), max(t.max() for t, x, c in signal))
    ax.set_ylim(-0.52, 1.5)
    ax.set_xlabel("Time relative to the start of the shared segment (s)")
    ax.spines["left"].set_visible(False)
    save(fig, "02_exact_overlap")


def distribution():
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.25))
    fig.subplots_adjust(left=0.075, bottom=0.24, top=0.83, right=0.985, wspace=0.18)
    for k, (window, a, lbl) in enumerate(
        zip(["calls", "peak350"], axes, ["A   Complete recordings", "B   Highest-energy 350 ms"])
    ):
        title(a, lbl)
        grid(a, "both")
        for db, context, col, region in [
            ("IT", "Social isolation", teal, "Italy"),
            ("UK", "ShortIsolation", blue, "UK"),
        ]:
            d = read(db + "_" + window)
            x = np.sort(d[d.context == context].centroid_hz.dropna())
            a.step(
                x,
                np.arange(1, len(x) + 1) / len(x),
                where="post",
                label=f"{region}  n = {len(x)}",
                c=col,
                lw=2.2,
            )
            a.plot(np.median(x), 0.5, "o", color=col, ms=6, mec="white")
        a.set_xscale("log")
        a.set_xlim(85, 4500)
        a.set_xticks([100, 250, 500, 1000, 2000, 4000], ["100", "250", "500", "1k", "2k", "4k"])
        a.minorticks_off()
        a.set_ylim(0, 1.01)
        a.set_yticks([0, 0.25, 0.5, 0.75, 1])
        a.yaxis.set_major_formatter(PercentFormatter(1))
        a.set_xlabel("Spectral centroid (Hz, logarithmic scale)", labelpad=6)
        if not k:
            a.legend(frameon=False, loc="lower right", fontsize=9.4)
    save(fig, "03_isolation_centroid")


def maps():
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 4.15))
    fig.subplots_adjust(left=0.07, right=0.985, top=0.9, bottom=0.085, wspace=0.095, hspace=0.32)
    for i, db in enumerate(["IT", "UK"]):
        d = read(db + "_embedding")
        mask = d.context.str.contains("isolation", case=False)
        reg = "Italy" if i == 0 else "UK"
        col = teal if i == 0 else blue
        for j, code in enumerate(["PC", "UMAP"]):
            a = axes[i, j]
            a.set_xticks([])
            a.set_yticks([])
            a.set_frame_on(False)
            for key, color, alpha, s in [
                (~mask, "#ADBFCA", 0.42, 5 if db == "IT" else 14),
                (mask, col, 0.78, 10 if db == "IT" else 13),
            ]:
                a.scatter(
                    d.loc[key, code + "1"],
                    d.loc[key, code + "2"],
                    color=color,
                    alpha=alpha,
                    s=s,
                    linewidths=0,
                )
            cap = (
                "PCA   •   " + ("54.85%" if db == "IT" else "54.43%") + " variance"
                if not j
                else "UMAP   •   15 neighbours"
            )
            a.text(
                0,
                1.005,
                f"{reg}   /   {cap}",
                transform=a.transAxes,
                fontweight="bold",
                fontsize=9.7,
                va="bottom",
            )
            a.text(
                0.97,
                -0.08,
                "PC1" if not j else "UMAP 1",
                transform=a.transAxes,
                ha="right",
                va="bottom",
                fontsize=8,
                color=sub,
            )
            a.text(
                -0.02,
                0.50,
                "PC2" if not j else "UMAP 2",
                transform=a.transAxes,
                rotation=90,
                ha="right",
                va="center",
                fontsize=8,
                color=sub,
            )
    save(fig, "04_call_maps")


def forest():
    d = read("UK_consistency")
    d = d[d["sample"] == "all"].iloc[:8].sort_values("icc_c1", ascending=False)
    labels = {
        "f0_hz": "Pitch",
        "f0_iqr_hz": "Pitch IQR",
        "active_s": "Active time",
        "amp_iqr_db": "Level IQR",
        "centroid_hz": "Centroid",
        "entropy": "Entropy",
        "rolloff85_hz": "Rolloff",
        "praat_hnr_db": "Praat HNR",
    }
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.45))
    fig.subplots_adjust(left=0.155, right=0.965, top=0.82, bottom=0.19, wspace=0.24)
    a, b = axes
    ys = np.arange(len(d))[::-1]
    a.set_yticks(ys, [labels[v] for v in d.feature])
    a.set_xlim(-0.45, 1.03)
    a.set_xticks([-0.4, 0, 0.4, 0.8, 1])
    a.axvline(0, c=orange, lw=1, ls="--")
    grid(a)
    a.set_ylim(-0.55, 7.55)
    a.errorbar(
        d.icc_c1,
        ys,
        xerr=[d.icc_c1 - d.icc_l95, d.icc_u95 - d.icc_c1],
        fmt="o",
        color=blue,
        capsize=3,
        ms=5,
        lw=1.6,
    )
    title(a, "A   Consistency across contexts")
    a.set_xlabel("ICC(C,1) with nominal 95% limits")
    left = 0
    for v, c, lbl in [
        ("caller_pct", teal, "Goat"),
        ("context_pct", orange, "Context"),
        ("resid_pct", pale, "Other"),
    ]:
        b.barh(ys, d[v], height=0.59, left=left, color=c, label=lbl)
        left = left + d[v]
    b.set_xlim(0, 100)
    b.set_yticks([])
    b.set_ylim(-0.55, 7.55)
    b.set_xticks([0, 25, 50, 75, 100])
    b.xaxis.set_major_formatter(PercentFormatter(100))
    b.legend(
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, -0.075),
        frameon=False,
        fontsize=9.3,
        handlelength=1,
        columnspacing=1.3,
    )
    title(b, "B   Variation in the 24 medians")
    save(fig, "05_caller_consistency")


def paired():
    d = read("UK_differences")
    d = d[
        (d["sample"] == "all_paired")
        & (d.left == "ShortIsolation")
        & (d.right == "FoodFrustration")
        & (d.feature == "f0_hz")
    ].sort_values("difference")
    fig, a = plt.subplots(figsize=(9.4, 3.0))
    fig.subplots_adjust(left=0.108, right=0.94, top=0.80, bottom=0.195)
    y = np.arange(len(d))[::-1]
    a.hlines(y, d.median_left, d.median_right, color="#88A3BA", lw=2)
    a.scatter(d.median_right, y, s=44, c=orange, marker="s", label="Food frustration", zorder=4)
    a.scatter(d.median_left, y, s=40, c=blue, ec="white", lw=0.6, label="Short isolation", zorder=5)
    a.set_yticks(y, d.goat.astype(str))
    a.set_xlabel("Median pitch per goat and condition (Hz)")
    a.set_xlim(65, 405)
    grid(a)
    a.legend(loc="lower left", ncol=2, bbox_to_anchor=(0, 1.015), frameon=False)
    a.text(
        1,
        1.10,
        "10 matched goats",
        ha="right",
        va="bottom",
        transform=a.transAxes,
        fontweight="bold",
    )
    save(fig, "06_paired_pitch")


def reference():
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 2.95))
    fig.subplots_adjust(left=0.08, right=0.978, top=0.83, bottom=0.24, wspace=0.23)
    for i, (s, m, a) in enumerate(zip(["", "_praat"], ["NSDF", "Praat"], axes)):
        x = read("UK_reference_permutations" + s).ranking
        mrow = read("UK_reference_tests").iloc[9 * i]
        bins = np.arange(0.48, 0.686, 0.004)
        a.hist(
            x,
            bins=bins,
            weights=np.ones(len(x)) / len(x),
            color="#ADCAD5",
            edgecolor="white",
            lw=0.3,
        )
        a.axvline(mrow.raw, color=orange, lw=2, ls="--")
        a.axvline(mrow.own, color=teal, lw=2.1)
        a.set_xlim(0.48, 0.68)
        a.set_xticks([0.48, 0.52, 0.56, 0.60, 0.64, 0.68])
        a.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        a.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        grid(a, "y")
        title(a, ("A   " if i == 0 else "B   ") + m + "   •   " + f"{mrow.gain * 100:+.2f} points")
        a.set_xlabel("Cross-goat ranking score", labelpad=5)
    save(fig, "07_reference_assignments")


if __name__ == "__main__":
    benchmark()
    wave()
    distribution()
    maps()
    forest()
    paired()
    reference()
