"""Acoustic shortcuts and transfer probes on archived recordings, phases 10 and 11.

Run from the repository root. With no arguments the script reuses the published
spectral features. Provide both --italy and --data to re-extract from recordings.
"""

import argparse
import hashlib
import io
import sys
import warnings
import zipfile
from math import gcd
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from scipy import signal
from scipy.io import wavfile
from scipy.spatial.distance import cdist, jensenshannon
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

sys.path.insert(0, str(Path("analysis").resolve()))
from acoustics import _summarize_spectrum  # noqa: E402

TAB = Path("extension/tables")
FIG = Path("extension/figures")
TAB.mkdir(exist_ok=True, parents=True)
FIG.mkdir(exist_ok=True, parents=True)
RES = Path("results")
SEED = 8843
BOOT = 10000
MEL = [f"mfcc{i:02d}" for i in range(1, 14)]
SPEC = ["centroid_hz", "rolloff85_hz", "entropy", "flatness"]
SHAPE = SPEC + MEL
LEVEL = ["rms_dbfs", "active_dbfs", "floor_gap_db", "amp_iqr_db", "amp_change_db"]
TIME = ["clip_s", "active_s", "active_frac"]
PITCH = ["praat_hz", "praat_iqr_hz"]
FULL = TIME + LEVEL + ["zcr"] + SHAPE
PREFIX = "transfer_"


def save(x, name):
    df = pd.DataFrame(x)
    df.to_csv(TAB / f"{PREFIX}{name}.csv", index=False, float_format="%.10g")
    return df


def regions(name, b, expected):
    import parselmouth as pm

    assert hashlib.sha256(b).hexdigest() == expected
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", wavfile.WavFileWarning)
        fs, x = wavfile.read(io.BytesIO(b))
    assert x.ndim == 1 and x.dtype == np.int16
    x = x.astype(float) / 32768.0
    if fs != 16000:
        ratio = gcd(fs, 16000)
        x = signal.resample_poly(x, 16000 // ratio, fs // ratio)
    n = 5600
    assert len(x) >= n
    energy = np.r_[0, np.cumsum(x * x)]
    power = energy[n:] - energy[:-n]
    a, b = power.argmin(), power.argmax()
    d = {
        "file": name,
        "low_start": a,
        "peak_start": b,
        "window_overlap_s": max(n - abs(int(a) - int(b)), 0) / 16000,
    }
    recording = pm.Sound(x, 16000)
    pitch = recording.to_pitch_ac(time_step=0.01, pitch_floor=75, pitch_ceiling=800)
    starts = np.rint(pitch.xs()[pitch.selected_array["frequency"] > 0] * 16000).astype(int) - 320
    starts = starts[(starts >= 0) & (starts + 640 <= len(x))]
    d["voiced_frames"] = len(starts)
    frames = np.lib.stride_tricks.sliding_window_view(x, 640)
    for label, ix in [
        ("low", a + np.arange(0, n - 639, 160)),
        ("peak", b + np.arange(0, n - 639, 160)),
        ("voiced", starts),
    ]:
        if len(ix) < 3:
            continue
        z = {}
        _summarize_spectrum(frames[ix], z)
        d.update({f"{label}_{k}": z[k] for k in SHAPE})
    return d


def extract(italy, data):
    import pyarrow.parquet as pq

    rec = []
    it = pd.read_csv(RES / "IT_calls.csv")
    with zipfile.ZipFile(italy) as z:
        for i, r in enumerate(it.itertuples()):
            rec.append(regions(r.file, z.read(r.file), r.sha256))
            if i % 1000 == 0:
                print("Italian positions", i, flush=True)
    uk = pd.read_csv(RES / "UK_calls.csv").set_index("file")
    for sp in ["train_raw", "test_raw"]:
        for batch in pq.ParquetFile(data / f"{sp}.parquet").iter_batches(
            batch_size=32, columns=["audio_filename", "audio", "species"]
        ):
            for r in batch.to_pylist():
                if r["species"] == "Goat":
                    k = r["audio_filename"]
                    rec.append(regions(k, r["audio"]["bytes"], uk.loc[k, "sha256"]))
    assert len(rec) == 4508
    save(rec, "regions")


def frame(tag, remove=True):
    d = pd.read_csv(RES / f"{tag}_calls.csv")
    d["row_id"] = np.arange(len(d))
    region = pd.read_csv(TAB / "transfer_regions.csv").set_index("file")
    assert region.index.nunique() == len(region) == 4508
    d = d.join(region, on="file", validate="one_to_one")
    peak = pd.read_csv(RES / f"{tag}_peak350.csv").set_index("file")
    assert (d.peak_start.to_numpy() == peak.loc[d.file, "start_sample_16k"].to_numpy()).all()
    if tag == "IT":
        g = pd.read_csv(RES / "IT_groups.csv").set_index("file")
        d["group"] = "IT_" + g.loc[d.file, "linked_group"].to_numpy()
        d["fold"] = g.loc[d.file, "group_fold"].to_numpy()
        d["isolation"] = d.context.eq("Social isolation").astype(int)
    else:
        pairs = pd.read_csv(RES / "UK_near_duplicates.csv").query("contained_flag==1")
        if remove:
            d = d[~d.file.isin(set(pairs.file_a) | set(pairs.file_b))].copy()
            assert len(d) == 357
        d["group"] = "UK_" + d.animal_id.astype(str)
        d["fold"] = d.animal_id
        d["isolation"] = d.context.eq("ShortIsolation").astype(int)
    d["source"] = tag
    return d.reset_index(drop=True)


def icond(d):
    return d.loc[d.isolation == 1].copy()


def archive(it, uk):
    out = []
    for d in (it, uk):
        a = icond(d)
        # Greedy balance by the number of recordings in the withheld group.
        load = np.zeros(5, int)
        for g, n in a.groupby("group").size().sort_values(ascending=False, kind="stable").items():
            i = load.argmin()
            a.loc[a.group == g, "fold"] = i + 1
            load[i] += n
        out.append(a)
    return pd.concat(out, ignore_index=True)


def classfit(x, y, g):
    idx, counts = np.unique(g, return_inverse=True, return_counts=True)[1:]
    w = 1 / counts[idx]
    w /= np.bincount(y, weights=w)[y]
    w /= w.mean()
    norm = StandardScaler().fit(x, sample_weight=w)
    fit = LogisticRegression(C=0.2, max_iter=3000, solver="lbfgs").fit(
        norm.transform(x), y, sample_weight=w
    )
    assert fit.n_iter_.max() < 3000
    return lambda z: fit.predict_proba(norm.transform(z))


def group_confusion(y, p, g, k):
    code = np.unique(g, return_inverse=True)[1]
    a = np.bincount(code * k * k + y * k + p, minlength=(code.max() + 1) * k * k).reshape(-1, k, k)
    return a / a.sum((1, 2), keepdims=True)


def score(cm):
    den = cm.sum(-2) + cm.sum(-1)
    return (2 * np.diagonal(cm, axis1=-2, axis2=-1) / np.maximum(den, 1e-14)).mean(-1)


def bootf(y, p, g, k, task):
    c = group_confusion(y, p, g, k)
    rng = np.random.default_rng(SEED)
    parts = [c] if not task.startswith("Archive") else [c[c[:, i, :].sum(-1) > 0] for i in range(k)]
    boot = np.zeros((BOOT, k * k))
    for z in parts:
        for s in range(0, BOOT, 500):
            n = min(500, BOOT - s)
            boot[s : s + n] += rng.multinomial(len(z), np.full(len(z), 1 / len(z)), n) @ z.reshape(
                len(z), -1
            )
    boot = boot.reshape(-1, k, k)
    valid = (boot.sum(-1) > 0).all(1)
    return score(c.sum(0)), *np.quantile(score(boot[valid]), [0.025, 0.975]), valid.sum()


def permutations(x, y, groups, fold, fit, task):
    k = len(np.unique(y))
    base = score(group_confusion(y, fit(x).argmax(1), groups, k).sum(0))
    subset = {
        "File duration": ["clip_s"],
        "Activity": ["active_s", "active_frac"],
        "Levels": LEVEL,
        "Sign changes": ["zcr"],
        "Spectrum": SPEC,
        "MFCCs": MEL,
    }
    rng = np.random.default_rng(SEED + int(fold))
    for block, names in subset.items():
        ix = [FULL.index(v) for v in names]
        p = []
        for _ in range(25):
            shuffled = x.copy()
            shuffled[:, ix] = x[rng.permutation(len(x))][:, ix]
            p.append(score(group_confusion(y, fit(shuffled).argmax(1), groups, k).sum(0)))
        yield {
            "task": task,
            "fold": fold,
            "block": block,
            "intact": base,
            "shuffled_mean": np.mean(p),
            "drop": base - np.mean(p),
            "sd_shuffled": np.std(p, ddof=1),
        }


PANELS = {
    "File duration": ["clip_s"],
    "Level": LEVEL,
    "Praat pitch": PITCH,
    "Spectrum": SPEC,
    "MFCC": MEL,
    "Spectral shape": SHAPE,
    "Full panel": FULL,
    "Peak 350 ms": ["peak_" + c for c in SHAPE],
    "Quiet 350 ms": ["low_" + c for c in SHAPE],
    "Voiced frames": ["voiced_" + c for c in SHAPE],
    "Timing": TIME,
    "Pitch matched full": FULL,
    "Voiced matched shape": SHAPE,
    "Shape and timing": TIME + SHAPE,
    "Relative levels and shape": ["floor_gap_db", "amp_iqr_db", "amp_change_db"] + SHAPE,
}


# All selected frames have unit band power before extracting the shape features.
def subset(d, name, target):
    features = PANELS[name]
    checks = features[:]
    if name == "Pitch matched full":
        checks += PITCH
    if name == "Voiced matched shape":
        checks += PANELS["Voiced frames"]
    a = d.dropna(subset=checks).copy()
    if target == "uk":
        eligible = a.groupby("group").isolation.nunique()
        a = a.loc[a.group.isin(eligible.index[eligible == 2])]
    return a.reset_index(drop=True)


def cv(d, task, target, panels=None):
    out, imp, pred = [], [], []
    for name, cols in PANELS.items():
        if panels is not None and name not in panels:
            continue
        a = subset(d, name, "uk" if task.startswith("UK") else "")
        labels, y = np.unique(a[target], return_inverse=True)
        g = a.group.to_numpy()
        k = len(labels)
        x = a[cols].to_numpy()
        prob = np.full((len(x), k), np.nan)
        for fold in sorted(a.fold.unique()):
            t = a.fold.to_numpy() == fold
            assert not (set(g[t]) & set(g[~t]))
            assert len(np.unique(y[~t])) == k
            fit = classfit(x[~t], y[~t], g[~t])
            prob[t] = fit(x[t])
            if name == "Full panel" and task in ["UK", "Italy"]:
                imp.extend(permutations(x[t], y[t], g[t], fold, fit, task))
        assert np.isfinite(prob).all() and np.allclose(prob.sum(axis=1), 1)
        p = prob.argmax(1)
        main, lo, hi, valid = bootf(y, p, g, k, task)
        call_f1 = score(np.bincount(y * k + p, minlength=k * k).reshape(k, k))
        row = dict(
            task=task,
            panel=name,
            files=len(y),
            groups=len(set(g)),
            folds=a.fold.nunique(),
            macro_f1=main,
            low95=lo,
            high95=hi,
            valid_bootstrap=valid,
            file_macro_f1=call_f1,
        )
        if k == 2:
            _, idx, counts = np.unique(g, return_inverse=True, return_counts=True)
            w = 1 / counts[idx]
            row["auc"] = roc_auc_score(y, prob[:, 1], sample_weight=w)
        out.append(row)
        pred.append(
            pd.DataFrame(
                dict(
                    panel=name,
                    source=a.source,
                    row_id=a.row_id,
                    truth=y,
                    prediction=p,
                    confidence=prob.max(1),
                    fold=a.fold,
                )
            )
        )
    return out, imp, pd.concat(pred, ignore_index=True)


def weighted_auc(y, prob, w):
    # Weighted AUC with tie handling by distinct score.
    z, index = np.unique(prob, return_inverse=True)
    shape = (len(w), len(z))
    u = np.zeros(shape)
    v = np.zeros(shape)
    for k, j in enumerate(index):
        (u if y[k] else v)[:, j] += w[:, k]
    return (u * (np.cumsum(v, axis=1) - 0.5 * v)).sum(1) / (u.sum(1) * v.sum(1))


def transfer(it, uk):
    rows = []
    rankings = []
    for source, target in [(it, uk), (uk, it)]:
        for panel in [
            "File duration",
            "Level",
            "Praat pitch",
            "Spectrum",
            "MFCC",
            "Full panel",
            "Peak 350 ms",
            "Quiet 350 ms",
            "Voiced frames",
            "Spectral shape",
        ]:
            a, b = [subset(d, panel, "") for d in [source, target]]
            cols = PANELS[panel]
            fit = classfit(a[cols].to_numpy(), a.isolation.to_numpy(), a.group.to_numpy())
            prob = fit(b[cols].to_numpy())[:, 1]
            y = b.isolation.to_numpy()
            groups, ix, ns = np.unique(b.group, return_inverse=True, return_counts=True)
            w = 1 / ns[ix]
            rng = np.random.default_rng(SEED)
            auc = roc_auc_score(y, prob, sample_weight=w)
            ap = average_precision_score(y, prob, sample_weight=w)
            assert np.isclose(weighted_auc(y, prob, w[None, :])[0], auc)
            # Exact pair-weighted group AUC statistic from observed pairwise wins.
            plus = np.where(y == 1)[0]
            minus = np.where(y == 0)[0]
            dif = prob[plus, None] - prob[minus]
            pg, pp = np.unique(ix[plus], return_inverse=True)
            ng, nn = np.unique(ix[minus], return_inverse=True)
            mat = np.zeros((len(pg), len(ng)))
            v = w[plus, None] * w[minus]
            np.add.at(mat, (pp[:, None], nn), v * ((dif > 0) + 0.5 * (dif == 0)))
            wp = np.bincount(pp, weights=w[plus])
            wn = np.bincount(nn, weights=w[minus])
            assert np.isclose(mat.sum() / (wp.sum() * wn.sum()), auc)
            # Reuse entire held-out units. No models are refitted in this interval.
            vals = []
            for start in range(0, BOOT, 500):
                times = rng.multinomial(
                    len(groups), np.full(len(groups), 1 / len(groups)), min(BOOT - start, 500)
                )
                denominator = (times[:, pg] @ wp) * (times[:, ng] @ wn)
                numerator = ((times[:, pg] @ mat) * times[:, ng]).sum(1)
                valid = denominator > 0
                vals.extend((numerator[valid] / denominator[valid]).tolist())
            lo, hi = np.quantile(vals, [0.025, 0.975])
            row = dict(
                train=a.source.iloc[0],
                test=b.source.iloc[0],
                panel=panel,
                train_n=len(a),
                test_n=len(b),
                test_groups=len(groups),
                auc=auc,
                low95=lo,
                high95=hi,
                valid_bootstrap=len(vals),
                average_precision=ap,
                prevalence=np.average(y, weights=w),
            )
            rows.append(row)
            rankings.append(
                pd.DataFrame(
                    dict(
                        panel=panel,
                        train=a.source.iloc[0],
                        test=b.source.iloc[0],
                        row_id=b.row_id,
                        isolation=y,
                        probability=prob,
                    )
                )
            )
    return save(rows, "retrieval"), save(pd.concat(rankings), "rankings")


def shift(it, uk):
    rows = []
    for panel in ["Spectral shape", "Peak 350 ms", "Quiet 350 ms", "Voiced frames"]:
        f = PANELS[panel]
        x, z = [
            subset(icond(d), panel, "").groupby("group")[f].median().to_numpy() for d in [it, uk]
        ]
        total = np.vstack([x, z])
        n, m = len(x), len(z)
        rng = np.random.default_rng(SEED)
        a = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), BOOT)]) / n
        b = np.vstack([np.ones(m), rng.multinomial(m, np.full(m, 1 / m), BOOT)]) / m
        w = np.column_stack([a, -b])

        def record(feature, metric, stats):
            lo, hi = np.quantile(stats[1:], [0.025, 0.975])
            rows.append(
                dict(
                    panel=panel,
                    feature=feature,
                    metric=metric,
                    it_groups=n,
                    uk_goats=m,
                    value=stats[0],
                    low95=lo,
                    high95=hi,
                )
            )

        zz = StandardScaler().fit_transform(total)
        dist = cdist(zz, zz, "euclidean")
        bandwidth = np.median(dist[np.triu_indices(n + m, k=1)])
        K = np.exp(-0.5 * (dist / bandwidth) ** 2)
        record("All 17", "MMD", np.sqrt(np.maximum(((w @ K) * w).sum(1), 0)))
        for j, feature in enumerate(SHAPE):
            v = total[:, j]
            order = np.argsort(v)
            cdf = np.cumsum(w[:, order], axis=1)[:, :-1]
            dt = np.diff(v[order])
            record(feature, "Wasserstein", np.abs(cdf) @ dt)
            record(feature, "Energy", np.sqrt(2 * (cdf * cdf @ dt)))
            edges = np.unique(np.quantile(v, np.linspace(0, 1, 7)))
            bin_id = np.digitize(v, edges[1:-1])
            mat = np.eye(len(edges) - 1)[bin_id]
            js = jensenshannon(a @ mat[:n], b @ mat[n:], base=2, axis=1)
            record(feature, "JS divergence", js**2)
    return save(rows, "shifts")


def compute():
    it, uk = frame("IT"), frame("UK")
    src = archive(it, uk)
    scores = []
    perm = []
    for d, task, target in [
        (it, "Italy", "context"),
        (uk[uk.context != "FoodAnticipation"], "UK", "isolation"),
        (src, "Archive", "source"),
    ]:
        print("Evaluating", task, flush=True)
        out, imp, pred = cv(d, task, target)
        scores += out
        perm += imp
        save(pred, "predictions_" + task)
    for d, task, target, panels in [
        (
            it[it.window_overlap_s == 0],
            "Italy separate windows",
            "context",
            ["Quiet 350 ms", "Peak 350 ms"],
        ),
        (
            uk[(uk.context != "FoodAnticipation") & (uk.window_overlap_s == 0)],
            "UK separate windows",
            "isolation",
            ["Quiet 350 ms", "Peak 350 ms"],
        ),
        (
            archive(it, frame("UK", False)),
            "Archive all",
            "source",
            ["File duration", "Full panel", "Peak 350 ms", "Spectral shape"],
        ),
    ]:
        out, _, _ = cv(d, task, target, panels)
        scores += out
    save(scores, "scores")
    save(perm, "permutation")
    print("Retrieval", flush=True)
    transfer(it, uk)
    print("Distances", flush=True)
    shift(it, uk)
    supplementary(it, uk)
    print("Complete", flush=True)


def supplementary(it, uk):
    r = []
    xy = []
    differences = []
    for task, d in [("Italy", it), ("UK", uk)]:
        preds = pd.read_csv(TAB / f"transfer_predictions_{task}.csv")
        pred = preds.query('panel=="Full panel"').merge(
            d, on=["row_id", "source"], validate="one_to_one"
        )
        pred["correct"] = pred.prediction == pred.truth
        pred["screen"] = np.select(
            [pred.pitch_agree_qc == 1, pred.pitch_gap_st <= 1, pred.pitch_gap_st > 1],
            ["Strict agreement", "Other agreement", "Trackers disagree"],
            default="Missing pitch",
        )
        for key, sub in pred.groupby("screen"):
            v = sub.groupby("group")[["confidence", "correct"]].mean()
            r.append(
                dict(
                    task=task,
                    screen=key,
                    files=len(sub),
                    groups=len(v),
                    confidence=v.confidence.mean(),
                    accuracy=v.correct.mean(),
                )
            )
        for left, right in [
            ("Peak 350 ms", "Quiet 350 ms"),
            ("Full panel", "Spectral shape"),
            ("Voiced frames", "Voiced matched shape"),
        ]:
            a = preds[preds.panel == left].merge(d, on=["row_id", "source"], validate="one_to_one")
            b = preds[preds.panel == right].set_index("row_id").loc[a.row_id]
            assert (a.truth.to_numpy() == b.truth.to_numpy()).all()
            k = a.truth.nunique()
            g = a.group.to_numpy()
            ca, cb = [
                group_confusion(a.truth.to_numpy(), sub.prediction.to_numpy(), g, k)
                for sub in [a, b]
            ]
            rng = np.random.default_rng(SEED)
            n = len(ca)
            bs = []
            for start in range(0, BOOT, 500):
                times = rng.multinomial(n, np.full(n, 1 / n), min(BOOT - start, 500))
                mats = [(times @ m.reshape(n, -1)).reshape(-1, k, k) for m in [ca, cb]]
                valid = (mats[0].sum(-1) > 0).all(1)
                bs.extend((score(mats[0][valid]) - score(mats[1][valid])).tolist())
            lo, hi = np.quantile(bs, [0.025, 0.975])
            differences.append(
                dict(
                    task=task,
                    left=left,
                    right=right,
                    difference=score(ca.sum(0)) - score(cb.sum(0)),
                    low95=lo,
                    high95=hi,
                    valid_bootstrap=len(bs),
                )
            )
    save(r, "quality")
    save(differences, "differences")
    for name in ["Spectral shape", "Peak 350 ms"]:
        a = pd.concat([icond(it), icond(uk)]).groupby(["source", "group"])[PANELS[name]].median()
        pcs = PCA(n_components=2, svd_solver="full")
        z = pcs.fit_transform(StandardScaler().fit_transform(a))
        p = a.reset_index()[["source", "group"]].copy()
        p["PC1"], p["PC2"] = z.T
        p["panel"] = name
        p["variance_2d"] = pcs.explained_variance_ratio_.sum()
        xy.append(p)
    save(pd.concat(xy), "pca")


INK = "#102C45"
TEAL = "#027669"
BLUE = "#315BA6"
ORANGE = "#BD5024"
SILVER = "#D9E3EC"
TEXT = "#375568"
COL = {"Italy": TEAL, "UK": BLUE}


def canvas(title, subtitle, h=5.2):
    f = plt.figure(figsize=(10.5, h), facecolor="white")
    f.text(0.033, 1 - 0.24 / h, title, va="center", fontsize=15.7, fontweight="bold", color=INK)
    f.text(0.033, 1 - 0.56 / h, subtitle, va="center", fontsize=10.4, color=TEXT)
    return f


def finish(f, stem, note):
    f.text(0.033, 0.21 / f.get_figheight(), note, fontsize=9.3, color=TEXT, va="center")
    for ext in ["png", "pdf"]:
        f.savefig(FIG / (stem + "." + ext), dpi=185, facecolor="white")
    plt.close(f)


def axes(f, box, lim, labels):
    ax = f.add_axes(box)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=SILVER, lw=0.7)
    ax.set_xlim(*lim)
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.55, -0.55)
    ax.tick_params(axis="both", length=0, pad=6)
    return ax


def read(name):
    return pd.read_csv(TAB / f"transfer_{name}.csv")


def interval(ax, df, col, offset=0, value="macro_f1", signed=False):
    y = np.arange(len(df)) + offset
    v = df[value].to_numpy()
    lo = df.low95.to_numpy()
    hi = df.high95.to_numpy()
    ax.hlines(y, lo, hi, color=col, lw=2.1)
    ax.vlines(np.r_[lo, hi], np.r_[y, y] - 0.06, np.r_[y, y] + 0.06, color=col, lw=1.1)
    ax.scatter(v, y, s=49, facecolor=col, edgecolor="white", lw=0.85, zorder=4)
    for j, num in zip(y, v):
        txt = f"{num:.3f}" if signed else f"{num:.1%}"
        ax.text(
            1.03,
            j,
            txt,
            transform=ax.get_yaxis_transform(),
            va="center",
            fontweight="bold",
            fontsize=9.2,
            color=col,
        )


def tasks_figure(df, names, titles, stem, title, subtitle, note, lim=(0, 0.8), auc=False):
    f = canvas(title, subtitle, h=5.6 if len(names) >= 7 else 4.7)
    for i, (task, t) in enumerate(titles):
        ax = axes(
            f, [0.204 + 0.4 * i, 0.159, 0.300, 0.610], lim, names if not i else [""] * len(names)
        )
        ax.set_title(t, loc="left", pad=10, color=[TEAL, BLUE][i])
        selection = df[df.task == task].set_index("panel").loc[names]
        if auc:
            ax.axvline(0.5, color=ORANGE, ls="--", lw=1.2)
            ax.set_xticks([0.2, 0.4, 0.5, 0.6, 0.8])
        else:
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
        interval(ax, selection, [TEAL, BLUE][i], value="auc" if auc else "macro_f1", signed=auc)
    finish(f, stem, note)


def plots():
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.3,
            "axes.titleweight": "bold",
            "text.color": INK,
            "axes.labelcolor": TEXT,
            "xtick.color": TEXT,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "pdf.fonttype": 42,
        }
    )
    d = read("scores")
    pair = [("Italy", "Italy   /   Eight contexts"), ("UK", "UK   /   Isolation vs frustration")]
    tasks_figure(
        d,
        [
            "Full panel",
            "Spectral shape",
            "MFCC",
            "Spectrum",
            "Level",
            "Praat pitch",
            "Timing",
            "File duration",
        ],
        pair,
        "21_feature_panels",
        "Which acoustic measurements predict context?",
        "Group-weighted macro F1 with 95% bootstrap intervals. Each panel uses the same fixed logistic model.",
        "Italy holds out recording groups. The UK holds out goats. Pitch excludes missing values. The two tasks have different class counts.",
    )
    p = read("permutation")
    names = ["MFCCs", "Spectrum", "Levels", "Sign changes", "Activity", "File duration"]
    f = canvas(
        "What happens when a feature block is shuffled?",
        "Change in held-out macro F1, in percentage points. Positive values indicate worse prediction after shuffling.",
    )
    for i, (task, title) in enumerate(pair):
        q = (
            p.query("task==@task").pivot(index="block", columns="fold", values="drop").loc[names]
            * 100
        )
        ax = axes(
            f, [0.185 + 0.410 * i, 0.175, 0.306, 0.575], (-43, 43), names if not i else [""] * 6
        )
        ax.axvline(0, color=TEXT, lw=0.9)
        ax.set_title(title, loc="left", pad=11, color=COL[task])
        for j, v in enumerate(q.to_numpy()):
            ax.hlines(j, v.min(), v.max(), color=SILVER, lw=2.4)
            ax.scatter(v, np.full(len(v), j), s=22, color=COL[task], alpha=0.47, lw=0, zorder=3)
            ax.scatter(
                [v.mean()], [j], s=59, color=COL[task], marker="D", ec="white", lw=0.8, zorder=4
            )
            ax.text(
                1.03,
                j,
                f"{v.mean():+.1f}",
                transform=ax.get_yaxis_transform(),
                color=COL[task],
                fontweight="bold",
                va="center",
            )
        ax.set_xticks([-40, -20, 0, 20, 40])
    finish(
        f,
        "22_feature_permutation",
        "Dots show 25-shuffle means for each of five Italian folds or ten UK goats. Diamonds show equal-fold averages. Correlated features share information.",
    )
    f = canvas(
        "Feature importance varies between individual goats",
        "Held-out change in macro F1 after shuffling, in percentage points. A dash marks a rounded zero.",
        h=5.9,
    )
    a = p.query('task=="UK"').pivot(index="fold", columns="block", values="drop")[names] * 100
    ax = f.add_axes([0.146, 0.16, 0.82, 0.63])
    ax.imshow(a.to_numpy(), cmap="RdBu", vmin=-40, vmax=40, aspect="auto")
    ax.set_xticks(np.arange(6), names)
    ax.set_yticks(np.arange(len(a)), ["Goat " + str(v) for v in a.index])
    ax.tick_params(length=0, top=False, labeltop=True, labelbottom=False, pad=7)
    for j, r in enumerate(a.to_numpy()):
        for i, val in enumerate(r):
            ax.text(
                i,
                j,
                f"{val:+.1f}" if abs(val) >= 0.05 else "–",
                color="white" if abs(val) > 23 else INK,
                va="center",
                ha="center",
            )
    finish(
        f,
        "23_goat_stability",
        "Blue means the score fell, red means it rose. Each cell uses 25 shuffles of the held-out files. Some goats have only two observations.",
    )
    tasks_figure(
        d,
        ["Spectral shape", "Voiced matched shape", "Voiced frames", "Peak 350 ms", "Quiet 350 ms"],
        pair,
        "24_regions",
        "How does the choice of recording interval matter?",
        "Each model uses the same 17 spectral measurements. Points show group-weighted macro F1 with 95% intervals.",
        "The matched row uses whole-file shape on calls with voiced frames. Low energy does not establish silence. Peak and quiet windows can overlap.",
    )
    q = read("quality")
    f = canvas(
        "Confidence and correctness by pitch quality",
        "The classifier uses no explicit pitch estimate. Each group has equal weight within a quality category.",
        h=4.8,
    )
    for i, (task, t) in enumerate(pair):
        v = q[q.task == task].set_index("screen")
        order = [
            label
            for label in [
                "Strict agreement",
                "Other agreement",
                "Trackers disagree",
                "Missing pitch",
            ]
            if label in v.index
        ]
        ax = axes(
            f,
            [0.206 + 0.407 * i, 0.195, 0.312, 0.49],
            (0, 1.02),
            order if i == 0 else [""] * len(order),
        )
        ax.set_title(t, loc="left", pad=13, color=COL[task])
        for j, label in enumerate(order):
            r = v.loc[label]
            ax.hlines(j, r.confidence, r.accuracy, color=SILVER, lw=3)
            ax.scatter(r.confidence, j, color=ORANGE, s=45, marker="D", zorder=4)
            ax.scatter(r.accuracy, j, color=BLUE, s=53, zorder=4, ec="white", lw=0.5)
            ax.text(
                1.02,
                j,
                f"{int(r.files):,} files",
                transform=ax.get_yaxis_transform(),
                va="center",
                fontsize=9,
            )
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    f.text(
        0.033, 0.829, "◆   Mean maximum probability", color=ORANGE, fontweight="bold", fontsize=9.5
    )
    f.text(0.387, 0.829, "●   Observed accuracy", color=BLUE, fontweight="bold", fontsize=9.5)
    finish(
        f,
        "25_quality",
        "Two pitch methods agree within one semitone. The strict category also passes voicing, pitch-jump and boundary checks. Read small groups cautiously.",
    )
    f = canvas(
        "Can isolation recordings reveal the archive?",
        "Five held-out group folds, 146 Italian and 184 UK files. Groups have equal weight in macro F1.",
        h=5.6,
    )
    labels = [
        "File duration",
        "Full panel",
        "Level",
        "Peak 350 ms",
        "Spectral shape",
        "Voiced frames",
        "Quiet 350 ms",
        "Praat pitch",
    ]
    a = d[d.task == "Archive"].set_index("panel").loc[labels]
    ax = axes(f, [0.21, 0.16, 0.64, 0.665], (0.47, 1.018), labels)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    interval(ax, a, TEAL)
    finish(
        f,
        "26_archive_identity",
        "Spectral panels use unit-power spectra. File duration is excluded from fixed windows. Bars give 95% intervals. Pitch and voiced rows exclude missing calls.",
    )
    s = read("shifts")
    f = canvas(
        "Which spectral measurements differ across archives?",
        "Jensen–Shannon divergence with base 2 and pooled quantile bins. Larger values indicate more separation.",
        h=6.5,
    )
    names = ["Spectral shape", "Peak 350 ms", "Quiet 350 ms", "Voiced frames"]
    a = (
        s[s.metric == "JS divergence"]
        .pivot(index="feature", columns="panel", values="value")
        .loc[SHAPE, names]
    )
    b = s[s.metric == "MMD"].set_index("panel").loc[names]
    ax = f.add_axes([0.182, 0.158, 0.768, 0.626])
    ax.imshow(a.to_numpy(), cmap="GnBu", vmin=0, vmax=0.75, aspect="auto")
    ax.set_xticks(np.arange(4), ["Full shape", "Peak 350 ms", "Quiet 350 ms", "Voiced frames"])
    ax.set_yticks(
        np.arange(len(a)),
        ["Centroid", "Rolloff", "Entropy", "Flatness"] + [f"MFCC {i}" for i in range(1, 14)],
    )
    ax.tick_params(length=0, top=False, labeltop=True, labelbottom=False, pad=6, labelsize=9.8)
    for j, r in enumerate(a.to_numpy()):
        for i, val in enumerate(r):
            ax.text(
                i,
                j,
                f"{val:.2f}",
                va="center",
                ha="center",
                color="white" if val > 0.5 else INK,
                fontsize=8.8,
            )
    for i, val in enumerate(b.value):
        ax.text(i, 17.55, f"{val:.3f}", va="center", ha="center", color=BLUE, fontweight="bold")
    ax.text(-0.57, 17.55, "Joint MMD", ha="right", va="center", fontweight="bold", color=BLUE)
    finish(
        f,
        "27_distribution_shift",
        "Each unit contributes one median per feature. The separate bottom row uses a Gaussian kernel on all 17 standardised measurements.",
    )
    a = read("pca")
    f = canvas(
        "The two archives occupy different acoustic regions",
        "Each marker represents one Italian recording group or one UK goat. Only isolation recordings enter the projections.",
        h=5.6,
    )
    for i, (panel, title) in enumerate(
        [("Spectral shape", "Whole recording"), ("Peak 350 ms", "Peak 350 ms")]
    ):
        t = a[a.panel == panel]
        ax = f.add_axes([0.08 + 0.485 * i, 0.185, 0.385, 0.55])
        ax.grid(color=SILVER, lw=0.8)
        ax.set_axisbelow(True)
        for tag, color, marker, label in [("IT", TEAL, "o", "Italy"), ("UK", BLUE, "D", "UK")]:
            d0 = t[t.source == tag]
            ax.scatter(
                d0.PC1,
                d0.PC2,
                s=46,
                marker=marker,
                ec="white",
                lw=0.55,
                alpha=0.92,
                color=color,
                label=f"{label}  ({len(d0)})",
            )
        ax.set_title(f"{title}    /    {t.variance_2d.iloc[0]:.1%} of variance", loc="left", pad=12)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        if not i:
            ax.legend(
                loc="lower left",
                bbox_to_anchor=(-0.05, 1.13),
                ncol=2,
                frameon=False,
                handletextpad=0.35,
                fontsize=9.3,
            )
    finish(
        f,
        "28_archive_map",
        "Each panel fits PCA jointly across both archives on 17 standardised spectral descriptors. Axes differ between the two panels. Projection is descriptive.",
    )
    a = read("retrieval").rename(columns={"train": "task"})
    tasks_figure(
        a,
        [
            "Full panel",
            "Spectral shape",
            "Peak 350 ms",
            "Quiet 350 ms",
            "Voiced frames",
            "MFCC",
            "Spectrum",
            "Level",
            "Praat pitch",
            "File duration",
        ],
        [("IT", "Train Italy   →   test UK"), ("UK", "Train UK   →   test Italy")],
        "29_transfer",
        "Does an isolation score transfer between archives?",
        "Group-weighted AUROC and 95% target-group bootstrap intervals. The dashed line marks chance ranking.",
        "The target archive retains its own comparison labels. The two directions address different tasks. Models are fitted only in the source archive.",
        (0.15, 0.85),
        True,
    )


def check():
    from scipy.stats import energy_distance, wasserstein_distance
    from sklearn.metrics import f1_score

    a = read("scores")
    sources = {name: frame(name) for name in ["IT", "UK"]}
    assert len(a) == 53
    assert len(read("regions")) == 4508
    assert len(read("shifts")) == 208
    mapping = {
        (tag, row.row_id): row.group for tag, data in sources.items() for row in data.itertuples()
    }
    classes = sorted(sources["IT"].context.unique())
    labels = {
        (tag, row.row_id): classes.index(row.context) if tag == "IT" else row.isolation
        for tag, data in sources.items()
        for row in data.itertuples()
    }
    for task in ["Italy", "UK", "Archive"]:
        p = read("predictions_" + task)
        assert p.groupby(["panel", "source", "row_id"]).size().max() == 1
        assert p.confidence.between(0, 1).all()
        for panel, d in p.groupby("panel"):
            actual = [labels[(tag, idx)] for tag, idx in zip(d.source, d.row_id)]
            if task == "Archive":
                assert np.array_equal(d.truth, d.source.eq("UK").astype(int))
            else:
                assert np.array_equal(d.truth, actual)
            ids = [mapping[(tag, idx)] for tag, idx in zip(d.source, d.row_id)]
            assert d.groupby(ids).fold.nunique().max() == 1
            weights = 1 / pd.Series(ids).map(pd.Series(ids).value_counts()).to_numpy()
            score1 = f1_score(d.truth, d.prediction, average="macro", sample_weight=weights)
            reported = a.query("task==@task and panel==@panel").iloc[0]
            assert np.isclose(score1, reported.macro_f1) and len(d) == reported.files
            assert len(set(ids)) == reported.groups
    reports = read("retrieval")
    for (train, test, panel), d in read("rankings").groupby(["train", "test", "panel"]):
        test_source = sources[test].set_index("row_id").loc[d.row_id]
        assert train != test and np.array_equal(test_source.isolation, d.isolation)
        w = 1 / test_source.groupby("group").file.transform("size").to_numpy()
        row = reports.query("train==@train and test==@test and panel==@panel").iloc[0]
        assert np.isclose(roc_auc_score(d.isolation, d.probability, sample_weight=w), row.auc)
        assert np.isclose(
            average_precision_score(d.isolation, d.probability, sample_weight=w),
            row.average_precision,
        )
    distances = read("shifts").set_index(["panel", "feature", "metric"])
    for name in ["Spectral shape", "Peak 350 ms", "Quiet 350 ms", "Voiced frames"]:
        x, z = [
            subset(icond(d), name, "").groupby("group")[PANELS[name]].median().to_numpy()
            for d in sources.values()
        ]
        for j, feature in enumerate(SHAPE):
            for metric, func in [
                ("Energy", energy_distance),
                ("Wasserstein", wasserstein_distance),
            ]:
                assert np.isclose(
                    distances.loc[(name, feature, metric), "value"], func(x[:, j], z[:, j])
                )
    print(
        "Validated 45 grouped classification results, 20 retrieval tasks and 136 marginal distances."
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--italy", type=Path)
    ap.add_argument("--data", type=Path)
    ap.add_argument("--check", action="store_true", help="Only check existing tables")
    ap.add_argument("--plots", action="store_true", help="Only rebuild figures and check tables")
    args = ap.parse_args()
    if not __debug__:
        ap.error("Enable Python assertions")
    if bool(args.italy) != bool(args.data):
        ap.error("Supply both --italy and --data, or neither")
    if not (args.check or args.plots):
        if args.italy:
            extract(args.italy, args.data)
        compute()
    check()
    if not args.check:
        plots()
