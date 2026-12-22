"""UK goat classification checks. Run from the repository root. No raw audio is required."""

import argparse
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

# ruff: noqa: E402
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

RESULTS = Path("results")
OUT = Path("extension/tables")
FIG = Path("extension/figures")
PANEL = [
    "active_s",
    "amp_iqr_db",
    "amp_change_db",
    "zcr",
    "centroid_hz",
    "rolloff85_hz",
    "entropy",
    "flatness",
    *[f"mfcc{i:02d}" for i in range(1, 7)],
]
ALL = ("majority", "id_only", "LR", "SVM", "RF", "XGB")
LABELS = ["FoodAnticipation", "FoodFrustration", "ShortIsolation"]
SEED = 42
N_BOOT = 10_000
SCORES, PRED, DETAILS, GAPS, INFLUENCE, IDENT, FOLDS = [], [], [], [], [], [], []


def save(rows, name):
    pd.DataFrame(rows).to_csv(OUT / f"callers_{name}.csv", index=False, float_format="%.10g")


def weights(y, g, scheme):
    if scheme == "call":
        return np.ones(len(y))
    unit = {"class": y, "goat": g, "cell": g * 1000 + y}[scheme]
    _, inv, n = np.unique(unit, return_inverse=True, return_counts=True)
    w = 1 / n[inv]
    return w / w.mean()


def split(y, g, partition, mode, seed):
    if mode == "supplied":
        yield np.flatnonzero(partition == "train_raw"), np.flatnonzero(partition == "test_raw")
    elif mode == "random5":
        yield from StratifiedKFold(5, shuffle=True, random_state=seed).split(y, y)
    elif mode == "logo":
        yield from LeaveOneGroupOut().split(y, y, g)
    elif mode == "matched":
        # Shuffle validation indices within label. Each fold retains the LOGO class counts.
        rng = np.random.default_rng(seed)
        ix = np.arange(len(y))
        for c in np.unique(y):
            ix[y == c] = rng.permutation(ix[y == c])
        for tr, te in LeaveOneGroupOut().split(y, y, g):
            assert np.array_equal(np.sort(y[te]), np.sort(y[ix[te]]))
            yield np.sort(ix[tr]), np.sort(ix[te])
    else:
        raise ValueError(mode)


def predict(model, x, y, g, train, test, scheme, seed):
    ncat = int(y.max()) + 1
    assert np.unique(y[train]).size == ncat

    def freq(ix):
        return np.bincount(y[ix], minlength=ncat) / len(ix)

    if model == "majority":
        return np.tile(freq(train), (len(test), 1))
    if model == "id_only":
        base = freq(train)
        known = {k: freq(train[g[train] == k]) for k in np.unique(g[train])}
        return np.array([known.get(k, base) for k in g[test]])
    # Fixed hyperparameters. Every preprocessing step is refitted on the training rows.
    w = weights(y[train], g[train], scheme)
    if model in ("LR", "SVM"):
        x = StandardScaler().fit(x[train], sample_weight=w).transform(x)
    if model == "LR":
        estimator = LogisticRegression(C=1, max_iter=2000)
    elif model == "SVM":
        estimator = SVC(kernel="rbf", C=1, gamma="scale", probability=True, random_state=seed)
    elif model == "RF":
        estimator = RandomForestClassifier(
            n_estimators=100, min_samples_leaf=2, n_jobs=1, random_state=seed
        )
    elif model == "XGB":
        estimator = XGBClassifier(
            n_estimators=80,
            max_depth=3,
            learning_rate=0.07,
            subsample=0.9,
            n_jobs=1,
            random_state=seed,
            tree_method="hist",
        )
    else:
        raise ValueError(model)
    estimator.fit(x[train], y[train], sample_weight=w)
    return estimator.predict_proba(x[test]).astype(float)


def cluster_cm(y, pred, g, w):
    _, idx = np.unique(g, return_inverse=True)
    C = int(y.max()) + 1
    mat = np.bincount((idx * C + y) * C + pred, weights=w, minlength=(idx.max() + 1) * C * C)
    return mat.reshape((-1, C * C))


def fscore(cm):
    k = int(np.sqrt(cm.shape[-1]))
    mat = cm.reshape((-1, k, k))
    den = mat.sum(axis=1) + mat.sum(axis=2)
    return (2 * mat.diagonal(axis1=1, axis2=2) / np.maximum(den, 1e-14)).mean(axis=1)


def resamples(g):
    k = len(np.unique(g))
    rng = np.random.default_rng(2212)
    # Each bootstrap draw resamples observed animals as whole groups, holding predictions fixed.
    return rng.multinomial(k, np.ones(k) / k, size=N_BOOT)


def bounds(v):
    return np.quantile(v, [0.025, 0.975])


def score(y, p, g, scheme, meta, labels, interval=True):
    assert np.isfinite(p).all() and np.allclose(p.sum(1), 1, atol=2e-6)
    assert np.unique(y).size == p.shape[1] == len(labels)
    guess = p.argmax(axis=1)
    w = weights(y, g, scheme)
    prec, rec, f1, supp = precision_recall_fscore_support(
        y, guess, sample_weight=w, zero_division=0
    )
    onehot = np.eye(len(labels))[y]
    cal = 0.0
    for b in range(10):
        use = np.minimum(9, (p.max(1) * 10).astype(int)) == b
        cal += abs(w[use] @ ((guess[use] == y[use]) - p[use].max(1))) / w.sum()
    c = cluster_cm(y, guess, g, w)
    assert np.isclose(fscore(c.sum(0))[0], f1.mean())
    lo, hi = bounds(fscore(resamples(g) @ c)) if interval else (np.nan, np.nan)
    meta = dict(meta, score_weight=scheme)
    SCORES.append(
        dict(
            **meta,
            n_files=len(y),
            n_goats=len(np.unique(g)),
            n_classes=len(labels),
            macro_f1=f1.mean(),
            f1_lo=lo,
            f1_hi=hi,
            balanced_accuracy=rec.mean(),
            precision_macro=prec.mean(),
            accuracy=np.average(guess == y, weights=w),
            mcc=matthews_corrcoef(y, guess, sample_weight=w),
            macro_auroc=roc_auc_score(onehot, p, sample_weight=w, average="macro"),
            macro_ap=average_precision_score(onehot, p, sample_weight=w, average="macro"),
            brier_sum=np.average(((p - onehot) ** 2).sum(axis=1), weights=w),
            ece_top10=cal,
        )
    )
    for k, label in enumerate(labels):
        DETAILS.append(
            dict(
                **meta,
                label=label,
                n=int((y == k).sum()),
                weighted_support=supp[k],
                precision=prec[k],
                recall=rec[k],
                f1=f1[k],
                auc=roc_auc_score(y == k, p[:, k], sample_weight=w),
                avg_precision=average_precision_score(y == k, p[:, k], sample_weight=w),
            )
        )


def run(
    d,
    task,
    mode,
    model,
    cohort="screened",
    scheme="class",
    seed=SEED,
    archive=True,
    weight_checks=False,
):
    g = d.animal_id.to_numpy()
    x = d[PANEL].to_numpy()
    labels = sorted(np.unique(g)) if task == "identity" else LABELS[-int(task[0]) :]
    y = np.searchsorted(labels, g if task == "identity" else d.context.to_numpy())
    assert np.array_equal(np.unique(y), np.arange(len(labels)))
    assert np.array_equal(np.array(labels)[y], g if task == "identity" else d.context.to_numpy())
    p = np.full((len(d), len(labels)), np.nan)
    fold = np.full(len(d), -1)
    known = np.zeros(len(d), bool)
    meta = dict(
        task=task,
        cohort=cohort,
        protocol=mode,
        model=model,
        train_weight=("call" if model in ("majority", "id_only") else scheme),
        seed=seed,
    )
    for i, (tr, te) in enumerate(split(y, g, d.split.to_numpy(), mode, seed)):
        assert not set(tr).intersection(te) and np.all(fold[te] == -1)
        fold[te] = i + 1
        known[te] = np.isin(g[te], g[tr])
        if mode in ("logo", "supplied"):
            assert not known[te].any()
        if task == "identity":
            assert known[te].all()
        p[te] = predict(model, x, y, g, tr, te, scheme, seed)
        if archive and model == "LR" and scheme == "class":
            FOLDS.append(
                dict(
                    **meta,
                    fold=i + 1,
                    train_calls=len(tr),
                    test_calls=len(te),
                    train_goats=len(np.unique(g[tr])),
                    test_goats=len(np.unique(g[te])),
                    known_caller_calls=known[te].sum(),
                    test_goat_ids=" ".join(map(str, np.unique(g[te]))),
                    test_label_counts=" ".join(map(str, np.bincount(y[te], minlength=len(labels)))),
                )
            )
    use = fold > 0
    if mode != "supplied":
        assert use.all()
    for s in ["call", "goat", "cell"] if weight_checks else ["call"]:
        score(y[use], p[use], g[use], s, meta, labels, interval=task != "identity")
    if archive:
        rows = pd.DataFrame(
            {
                "file": d.file.to_numpy()[use],
                "caller": g[use],
                "fold": fold[use],
                "seen_id": known[use].astype(int),
                "true": np.array(labels)[y[use]],
                "predicted": np.array(labels)[p[use].argmax(1)],
            }
        )
        for k, label in enumerate(labels):
            rows[f"p_{label}"] = p[use, k]
        if task == "identity":
            IDENT.append(rows.assign(**meta))
        else:
            PRED.append(rows.assign(**meta))
    return y, p.argmax(1), g


def block_swap(a, b):
    # Conditional paired diagnostic only. Complement masks yield the same absolute gap.
    diff = b - a
    limit = 2 ** (len(a) - 1)
    obs = abs(fscore(a.sum(0))[0] - fscore(b.sum(0))[0])
    n = 0
    for start in range(0, limit, 8192):
        bits = (np.arange(start, min(limit, start + 8192))[:, None] >> np.arange(len(a))) & 1
        delta = bits @ diff
        gaps = fscore(a.sum(0) + delta) - fscore(b.sum(0) - delta)
        n += np.count_nonzero(np.abs(gaps) >= obs - 1e-12)
    return n / limit


def compare(y, g, ref, disjoint, task, model, protocol, seed):
    w = np.ones(len(y))
    a = cluster_cm(y, ref, g, w)
    b = cluster_cm(y, disjoint, g, w)
    draws = resamples(g)
    gap = fscore(a.sum(0))[0] - fscore(b.sum(0))[0]
    lo, hi = bounds(fscore(draws @ a) - fscore(draws @ b))
    swap = block_swap(a, b) if model == "LR" and protocol == "random5" and seed == SEED else np.nan
    GAPS.append(
        dict(
            task=task,
            model=model,
            reference=protocol,
            seed=seed,
            goats=len(a),
            calls=len(y),
            difference=gap,
            lo=lo,
            hi=hi,
            swap_p=swap,
        )
    )


def influence(d, task, y, pred, g):
    # Refit every remaining LOGO fold. Only real files are removed.
    full = f1_score(y, pred, average="macro")
    for goat in np.unique(g):
        keep = g != goat
        yi, pi, gi = run(d.loc[keep], task, "logo", "LR", f"omit_{goat}", archive=False)
        assert np.array_equal(yi, y[keep]) and np.array_equal(gi, g[keep])
        ref = f1_score(y[keep], pred[keep], average="macro")
        refit = f1_score(yi, pi, average="macro")
        INFLUENCE.append(
            dict(
                task=task,
                omit=goat,
                n_removed=int((~keep).sum()),
                full=full,
                remove_from_evaluation=ref,
                refit_without=refit,
                training_effect=refit - ref,
                total_effect=refit - full,
            )
        )


def experiments():
    allcalls = pd.read_csv(RESULTS / "UK_calls.csv")
    overlaps = pd.read_csv(RESULTS / "UK_near_duplicates.csv").query("contained_flag==1")
    omitted = set(overlaps.file_a) | set(overlaps.file_b)
    d0 = allcalls.loc[~allcalls.file.isin(omitted)].copy()
    assert len(omitted) == 4 and len(d0) == 357 and d0.animal_id.nunique() == 19
    assert np.isfinite(d0[PANEL].to_numpy()).all() and d0.file.is_unique
    for task in ["3way", "2way"]:
        subset = allcalls.loc[allcalls.context.isin(LABELS[-int(task[0]) :])]
        d = subset.loc[~subset.file.isin(omitted)]
        assert len(d) == (357 if task == "3way" else 264)
        eligible = d.groupby("animal_id").context.nunique()
        complete = d.loc[d.animal_id.isin(eligible[eligible == int(task[0])].index)]
        assert complete.animal_id.nunique() == (8 if task == "3way" else 10)
        print(task, len(d), "calls,", d.animal_id.nunique(), "goats", flush=True)
        for model in ALL:
            for cohort, rows in [
                ("screened", d),
                ("all", subset),
                ("without_99030", d.loc[d.animal_id != 99030]),
                ("complete", complete),
            ]:
                y, a, g = run(rows, task, "random5", model, cohort)
                _, b, _ = run(rows, task, "logo", model, cohort, weight_checks=True)
                if cohort in ["screened", "all", "without_99030"]:
                    run(rows, task, "supplied", model, cohort)
                if cohort != "screened":
                    continue
                compare(y, g, a, b, task, model, "random5", SEED)
                if model == "LR":
                    influence(rows, task, y, b, g)
                if model not in ("majority", "id_only"):
                    for scheme in ["call", "goat", "cell"]:
                        run(rows, task, "logo", model, scheme=scheme, weight_checks=True)
                _, m, _ = run(rows, task, "matched", model)
                compare(y, g, m, b, task, model, "matched", SEED)
            if model == "LR":
                for seed in [17, 31, 67, 101]:
                    _, b, _ = run(d, task, "logo", model, seed=seed, archive=False)
                    for mode in ["random5", "matched"]:
                        y, a, g = run(d, task, mode, model, seed=seed, archive=False)
                        compare(y, g, a, b, task, model, mode, seed)
            if model in ("SVM", "RF", "XGB"):
                for seed in (17, 101):
                    y, a, g = run(d, task, "random5", model, seed=seed, archive=False)
                    _, b, _ = run(d, task, "logo", model, seed=seed, archive=False)
                    compare(y, g, a, b, task, model, "random5", seed)
    known = d0[d0.groupby("animal_id").file.transform("size") >= 5]
    assert len(known) == 350 and known.animal_id.nunique() == 14
    for model in ("majority", "LR", "RF", "XGB"):
        run(known, "identity", "random5", model, "five_plus")

    gap = pd.DataFrame(GAPS)
    q = gap.swap_p.dropna().sort_values()
    assert len(q) == 2
    gap.loc[q.index, "holm2"] = np.minimum(1, np.maximum.accumulate(q.to_numpy() * [2, 1]))
    scores = pd.DataFrame(SCORES)
    for table, name in [
        (scores, "scores"),
        (gap, "gaps"),
        (DETAILS, "class_metrics"),
        (INFLUENCE, "influence"),
        (pd.concat(PRED, ignore_index=True), "predictions"),
        (pd.concat(IDENT, ignore_index=True), "identity"),
        (FOLDS, "folds"),
    ]:
        save(table, name)
    print(
        scores.query(
            "task=='identity' or (cohort=='screened' and protocol=='logo' and seed==42 and score_weight=='call' and train_weight=='class')"
        )[["task", "model", "macro_f1", "f1_lo", "f1_hi"]]
    )


INK = "#102C45"
GREY = "#425E72"
TEAL = "#007565"
BLUE = "#315BA6"
ORANGE = "#B74D23"
PALE = "#E4EDF2"
NAMES = {
    "majority": "Majority",
    "id_only": "ID only",
    "LR": "Logistic",
    "SVM": "SVM",
    "RF": "Forest",
    "XGB": "XGBoost",
}
TASKS = {"3way": "Three contexts", "2way": "Isolation vs frustration"}


def setup():
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "text.color": INK,
            "axes.labelcolor": GREY,
            "ytick.color": INK,
            "xtick.color": GREY,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": PALE,
            "axes.spines.bottom": False,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
        }
    )


def page(title, subtitle, height=5.7):
    f = plt.figure(figsize=(11, height), facecolor="white")
    f.text(0.035, 1 - 0.2 / height, title, fontsize=14.4, color=INK, weight="bold", va="top")
    f.text(0.035, 1 - 0.58 / height, subtitle, color=GREY, va="top", fontsize=10.3)
    return f


def savefig(f, name, note):
    f.text(0.035, 0.035, note, fontsize=9.2, color=GREY)
    for ext in ["png", "pdf"]:
        f.savefig(
            FIG / f"{name}.{ext}", dpi=185, metadata={"CreationDate": None} if ext == "pdf" else {}
        )
    plt.close(f)


def chart16(identity):
    d = identity.query("model=='LR'")
    ids = np.sort(d.caller.unique())
    cm = confusion_matrix(d.true, d.predicted, labels=ids)
    recalls = cm.diagonal() / cm.sum(1)
    f = page(
        "How often can a call be assigned to a known goat?",
        "UK  •  350 screened recordings from 14 goats with at least five calls each. Each cell counts held-out calls.",
        7.25,
    )
    ax = f.add_axes([0.103, 0.14, 0.566, 0.694])
    color = mpl.colors.LinearSegmentedColormap.from_list("bluegreen", ["#F1F7F8", "#B4D8D8", TEAL])
    ratios = cm / cm.sum(1, keepdims=True)
    ax.imshow(ratios, cmap=color, vmin=0, vmax=1, aspect="auto")
    for i, j in zip(*np.nonzero(cm)):
        ax.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center",
            fontsize=9,
            color="white" if ratios[i, j] > 0.71 else INK,
            weight="bold" if i == j else "normal",
        )
    ax.set_xticks(range(len(ids)), ids, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(ids)), ids, fontsize=9)
    ax.set_title("Predicted goat ID", fontsize=10.8, weight="bold", pad=10, color=INK)
    ax.set_ylabel("Recorded goat ID", fontsize=10.8, labelpad=10)
    ax = f.add_axes([0.72, 0.14, 0.206, 0.694])
    ax.barh(np.arange(len(ids)), recalls, color=TEAL, height=0.45)
    for i, v in enumerate(recalls):
        ax.text(v + 0.026, i, f"{v:.0%}", va="center", fontsize=9.3)
    ax.set_ylim(len(ids) - 0.5, -0.5)
    ax.set_xlim(0, 1.16)
    ax.set_yticks([])
    ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
    ax.set_title(
        f"Recall   •   mean {recalls.mean():.1%}", color=INK, fontsize=10.8, weight="bold", pad=10
    )
    savefig(
        f,
        "16_caller_identification",
        "Class-balanced logistic regression, five random folds. Colour shows each row’s fraction. Blank cells indicate zero calls.",
    )


def chart17(main):
    f = page(
        "Separating goats changes measured context performance",
        "UK  •  19 goats. Each score pools held-out predictions across all folds. Higher macro F1 indicates better prediction.",
        5.6,
    )
    for j, (task, title) in enumerate(TASKS.items()):
        ax = f.add_axes([0.128 + 0.475 * j, 0.165, 0.337, 0.568])
        q = main[main.task == task]
        for i, (prot, color, mark, label) in enumerate(
            [
                ("random5", BLUE, "o", "Random five-fold"),
                ("logo", ORANGE, "D", "Leave one goat out"),
            ]
        ):
            z = q[q.protocol == prot].set_index("model").loc[list(ALL)]
            y = np.arange(len(ALL)) + (i - 0.5) * 0.31
            ax.hlines(y, z.f1_lo, z.f1_hi, color=color, lw=1.4)
            ax.scatter(z.macro_f1, y, color=color, s=32, marker=mark, zorder=4, label=label)
        ax.set_yticks(range(len(ALL)), list(NAMES.values()))
        ax.set_xticks(np.arange(0, 1.1, 0.2), [f"{x}%" for x in range(0, 101, 20)], fontsize=9.5)
        ax.set_ylim(len(ALL) - 0.6, -0.45)
        ax.set_xlim(-0.01, 1.01)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=PALE)
        ax.set_title(title, fontsize=11.6, pad=11, fontweight="bold", color=INK)
    f.legend(
        *ax.get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.849),
        ncol=2,
        frameon=False,
        fontsize=10,
    )
    savefig(
        f,
        "17_context_generalisation",
        "Bars show 95% goat-bootstrap intervals conditional on fitted predictions. The ID-only rule uses training prevalence for unseen goats.",
    )


def chart18(inf):
    f = page(
        "How much does one goat change the result?",
        "UK  •  Change in leave-one-goat-out macro F1 after excluding the indicated goat and fitting the model again.",
        7.25,
    )
    for j, (task, title) in enumerate(TASKS.items()):
        ax = f.add_axes([0.118 + 0.474 * j, 0.135, 0.344, 0.66])
        z = inf[inf.task == task].sort_values("omit")
        ids = z.omit.to_numpy()
        assert len(ids) == 19
        gain = z.total_effect * 100
        y = np.arange(len(ids))
        size = max(abs(inf.total_effect).max(), abs(inf.training_effect).max()) * 100
        top = np.ceil(size / 5) * 5
        ax.set_xlim(-top - 0.6, top + 0.6)
        ax.set_ylim(len(ids) - 0.5, -0.5)
        ax.axvline(0, color=GREY, lw=0.9)
        for i in range(len(ids)):
            if ids[i] == 99030:
                ax.axhspan(i - 0.46, i + 0.46, color="#D9F0EC")
        ax.hlines(y, 0, gain, color=BLUE, lw=1.2)
        ax.scatter(gain, y, color=BLUE, s=22, label="Overall change", zorder=3)
        ax.scatter(
            z.training_effect * 100,
            y,
            marker="D",
            color=ORANGE,
            s=18,
            label="Change on the same remaining test calls",
            zorder=4,
        )
        ax.set_yticks(y, ids, fontsize=9.5)
        for t in ax.get_yticklabels():
            if t.get_text() == "99030":
                t.set_color(TEAL)
                t.set_fontweight("bold")
        ax.set_xticks(
            np.linspace(-top, top, 5), [f"{x:+g}" if x else "0" for x in np.linspace(-top, top, 5)]
        )
        ax.set_xlabel("Change in percentage points", labelpad=5, fontsize=9.8)
        ax.grid(axis="x", color=PALE)
        ax.set_axisbelow(True)
        ax.set_title(title, fontsize=11.6, pad=9, fontweight="bold", color=INK)
    f.legend(
        *ax.get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.88),
        ncol=2,
        frameon=False,
        fontsize=10,
    )
    savefig(
        f,
        "18_caller_influence",
        "Class-balanced logistic regression. The highlighted goat contributes 217 of 357 screened files. The refits share training data.",
    )


def chart19():
    d = pd.read_csv(RESULTS / "UK_variance.csv")
    d = d[(d["subset"] == "all") & d.feature.isin(PANEL)].sort_values("caller_pct", ascending=False)
    assert len(d) == 14 and np.allclose(d.caller_pct + d.context_pct + d.residual_pct, 100)
    names = {
        "active_s": "Active time",
        "amp_iqr_db": "Level spread",
        "amp_change_db": "Level change",
        "zcr": "Zero crossings",
        "centroid_hz": "Centroid",
        "rolloff85_hz": "Rolloff",
        "entropy": "Entropy",
        "flatness": "Flatness",
        **{f"mfcc{i:02d}": f"MFCC {i}" for i in range(1, 7)},
    }
    f = page(
        "Goat and context contributions to acoustic variation",
        "UK  •  Original eight-goat panel, before exclusions. Each bar describes 24 goat-by-context medians.",
        6.4,
    )
    ax = f.add_axes([0.175, 0.127, 0.69, 0.646])
    y = np.arange(len(d))
    base = np.zeros(len(d))
    for col, color, desc in [
        ("caller_pct", TEAL, "Goat"),
        ("context_pct", ORANGE, "Context"),
        ("residual_pct", "#BDD3E4", "Residual"),
    ]:
        vals = d[col].to_numpy()
        ax.barh(y, vals, left=base, color=color, label=desc, height=0.63)
        base += vals
    for i, v in enumerate(d.caller_pct):
        ax.text(102, i, f"{v:.1f}%", va="center", color=TEAL, weight="bold", fontsize=9.5)
    ax.text(102, -0.95, "Goat", color=TEAL, fontsize=9.7, fontweight="bold")
    ax.set_xlim(0, 100)
    ax.set_ylim(len(d) - 0.5, -0.5)
    ax.set_yticks(y, d.feature.map(names), fontsize=9.9)
    ax.set_xticks(range(0, 101, 20), [f"{x}%" for x in range(0, 101, 20)], fontsize=9.5)
    f.legend(
        *ax.get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.855),
        ncol=3,
        frameon=False,
        fontsize=10,
    )
    savefig(
        f,
        "19_caller_variation",
        "Descriptive sums of squares from the earlier UK analysis. The residual combines interaction and sampling variation.",
    )


def chart20(scores):
    z = scores.query("model=='LR' and cohort=='screened' and protocol=='logo' and seed==42")
    f = page(
        "Training and evaluation weights change the answer",
        "UK  •  Logistic regression, leave one goat out. Cells show macro F1 for each combination of weighting rules.",
        5.4,
    )
    colors = mpl.colors.LinearSegmentedColormap.from_list("shade", ["#EAF4F6", "#92C6C8", TEAL])
    for j, (task, title) in enumerate(TASKS.items()):
        a = z[z.task == task].pivot(index="train_weight", columns="score_weight", values="macro_f1")
        a = a.loc[["class", "call", "goat", "cell"], ["call", "goat", "cell"]].to_numpy()
        ax = f.add_axes([0.145 + 0.459 * j, 0.235, 0.337, 0.488])
        ax.imshow(a, cmap=colors, vmin=0, vmax=1, aspect="auto")
        for i in range(4):
            for k in range(3):
                ax.text(
                    k,
                    i,
                    f"{a[i, k]:.1%}",
                    fontsize=11.3,
                    weight="bold",
                    color="white" if a[i, k] > 0.695 else INK,
                    ha="center",
                    va="center",
                )
        ax.set_xticks(range(3), ["Call", "Goat", "Cell"])
        ax.set_yticks(range(4), ["Class", "Call", "Goat", "Cell"])
        if j == 0:
            ax.set_ylabel("Equal weight in training", labelpad=8, fontsize=10.3)
        ax.set_xlabel("Equal weight in scoring", labelpad=6, fontsize=10.3)
        ax.set_title(title, fontsize=11.6, pad=11, fontweight="bold", color=INK)
    savefig(
        f,
        "20_caller_weighting",
        "Each observed goat–context combination is a cell. Weighting these cells equally can give a single call substantial influence.",
    )


def figures():
    setup()

    def read(name):
        return pd.read_csv(OUT / f"callers_{name}.csv")

    scores = read("scores")
    main = scores.query(
        "task!='identity' and seed==42 and cohort=='screened' and score_weight=='call' and ((model in ['id_only','majority'] and train_weight=='call') or train_weight=='class')"
    )
    chart16(read("identity"))
    chart17(main)
    chart18(read("influence"))
    chart19()
    chart20(scores)


def rank_tables():
    """Secondary descriptive check of within-animal score ordering on existing predictions."""
    d = pd.read_csv(OUT / "callers_predictions.csv")
    d = d.query(
        "task=='2way' and protocol=='logo' and cohort in ['screened','complete'] and ((train_weight=='class') or model in ['id_only','majority'])"
    )
    rows = []
    for (cohort, model, goat), a in d.groupby(["cohort", "model", "caller"]):
        if a.true.nunique() < 2:
            continue
        assert a.fold.nunique() == 1 and a.seen_id.sum() == 0
        y = a.true == "ShortIsolation"
        scores = a.p_ShortIsolation.to_numpy()
        dif = scores[y, None] - scores[None, ~y]
        auc = float(np.mean((dif > 0) + 0.5 * (dif == 0)))
        assert np.isclose(auc, roc_auc_score(y, scores))
        pred = a.predicted == "ShortIsolation"
        rows.append(
            dict(
                cohort=cohort,
                model=model,
                goat=goat,
                isolation=int(y.sum()),
                frustration=int((~y).sum()),
                within_auc=auc,
                balanced_accuracy=(pred[y].mean() + (~pred[~y]).mean()) / 2,
            )
        )
    within = pd.DataFrame(rows)
    assert len(within) == 2 * len(ALL) * 10
    summary = []
    for (cohort, model), a in within.groupby(["cohort", "model"]):
        for min_calls in [1, 3]:
            b = a.loc[(a.isolation >= min_calls) & (a.frustration >= min_calls)]
            assert len(b) == (10 if min_calls == 1 else 3)
            avg = b.within_auc.mean()
            lo, hi = (
                bounds(resamples(b.goat) @ b.within_auc / len(b))
                if min_calls == 1
                else (np.nan, np.nan)
            )
            summary.append(
                dict(
                    cohort=cohort,
                    model=model,
                    min_calls_per_context=min_calls,
                    goats=len(b),
                    mean_within_auc=avg,
                    lo=lo,
                    hi=hi,
                    above_half=int((b.within_auc > 0.5).sum()),
                    mean_balanced_accuracy=b.balanced_accuracy.mean(),
                )
            )
    return within, pd.DataFrame(summary)


def verify():
    """Trace every archived call to its context and recheck out-of-fold macro F1."""

    def check(name):
        return pd.read_csv(OUT / f"callers_{name}.csv")

    raw = pd.read_csv(RESULTS / "UK_calls.csv").set_index("file")
    scores = check("scores")
    pred = check("predictions")
    ids = check("identity")
    group_keys = ["task", "cohort", "protocol", "model", "train_weight", "seed"]
    target = scores.query(
        "score_weight=='call' and seed==42 and not cohort.str.startswith('omit_')", engine="python"
    ).set_index(group_keys)
    seen = set()
    for rows in [pred, ids]:
        for key, fold in rows.groupby(group_keys):
            assert key not in seen
            seen.add(key)
            row = target.loc[key]
            assert len(fold) == row.n_files and fold.file.is_unique
            source = raw.loc[fold.file]
            assert np.array_equal(source.animal_id, fold.caller)
            expect = source.animal_id if key[0] == "identity" else source.context
            assert np.array_equal(fold.true, expect)
            labels = np.unique(fold.true)
            p = fold[["p_" + str(i) for i in labels]].to_numpy()
            assert np.allclose(p.sum(1), 1, atol=2e-6) and np.min(p) >= 0
            chosen = np.searchsorted(labels, fold.predicted)
            assert np.allclose(p[np.arange(len(fold)), chosen], p.max(1))
            assert np.isclose(row.macro_f1, f1_score(fold.true, fold.predicted, average="macro"))
            if key[2] == "logo":
                assert fold.seen_id.sum() == 0 and fold.groupby("caller").fold.nunique().max() == 1
                assert fold.groupby("fold").caller.nunique().max() == 1
            if key[2] == "supplied":
                assert fold.seen_id.sum() == 0 and (source.split == "test_raw").all()
    assert seen == set(target.index)
    assert ids.seen_id.eq(1).all()
    for task in TASKS:
        rows = pred.query(
            "task==@task and model=='LR' and train_weight=='class' and cohort=='screened'"
        )
        for mode in ["matched", "logo"]:
            tab = rows[rows.protocol == mode]
            counts = pd.crosstab(tab.fold, tab.true)
            if mode == "matched":
                first = counts
            else:
                assert counts.equals(first)
        for rule in ["supplied", "logo"]:
            sel = pred.query("task==@task and protocol==@rule and cohort=='screened'")
            a = sel[sel.model == "majority"].set_index("file")
            b = sel[sel.model == "id_only"].set_index("file")
            assert a.predicted.equals(b.predicted)
    for name, frame in zip(["within_goat", "ranking"], rank_tables()):
        pd.testing.assert_frame_equal(check(name), frame, check_dtype=False, rtol=1e-8)
    assert check("influence").shape[0] == 38
    assert check("gaps").holm2.notna().sum() == 2
    print(
        f"Rechecked {len(seen)} out-of-fold series, labels, fold independence and identity fallback."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Verify existing tables without fitting models."
    )
    parser.add_argument(
        "--plots", action="store_true", help="Verify and render the released tables only."
    )
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    FIG.mkdir(exist_ok=True, parents=True)
    if not (args.check or args.plots):
        experiments()
        for name, frame in zip(["within_goat", "ranking"], rank_tables()):
            save(frame, name)
    verify()
    if not args.check:
        figures()
