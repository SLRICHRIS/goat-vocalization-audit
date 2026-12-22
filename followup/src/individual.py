"""Evaluate held-out goat ranking, reference calibration and a caller adversary."""

import os

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

# ruff: noqa: E402
import argparse
from itertools import product
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

T = Path("followup/tables")
F = Path("followup/figures")
SEEDS = (17, 31, 42, 67, 101)
STRENGTHS = (0.0, 0.5, 1.0)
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
REF = "FoodAnticipation"
POS = "ShortIsolation"
METRICS = ["within_auc", "balanced_accuracy", "pair_gain_bits", "single_gain_bits"]


def save(rows, name):
    pd.DataFrame(rows).to_csv(T / f"individual_{name}.csv", float_format="%.15g", index=False)


def read(name):
    return pd.read_csv(T / f"individual_{name}.csv")


def data():
    a = pd.read_csv("results/UK_calls.csv")
    q = pd.read_csv("results/UK_near_duplicates.csv").query("contained_flag==1")
    drop = set(q.file_a) | set(q.file_b)
    a = a.loc[~a.file.isin(drop)].copy()
    assert len(drop) == 4 and len(a) == 357 and a.file.is_unique
    a["y"] = (a.context == POS).astype(int)
    d = a.loc[a.context != REF].copy()
    d = d[d.groupby("animal_id").y.transform("nunique") == 2].reset_index(drop=True)
    r = a[(a.context == REF) & a.animal_id.isin(d.animal_id)].copy()
    d["counts"] = d.groupby(["animal_id", "y"]).y.transform("size")
    assert (
        d.animal_id.nunique() == 10
        and len(d) == 232
        and len(r) == 81
        and r.animal_id.nunique() == 8
    )
    assert np.isfinite(a[PANEL]).all().all() and not set(d.file) & set(r.file)
    assert not set(d.sha256) & set(r.sha256)
    return d, r


def score(y, z):
    a = z[y == 1]
    b = z[y == 0]
    delta = a[:, None] - b[None, :]

    def gain(x):
        return 1 - np.logaddexp(0.0, -x).mean() / np.log(2.0)

    return dict(
        within_auc=((delta > 0) + 0.5 * (delta == 0)).mean(),
        balanced_accuracy=((a > 0).mean() + (b <= 0).mean()) / 2,
        pair_gain_bits=gain(delta),
        single_gain_bits=(gain(a) + gain(-b)) / 2,
    )


def prep(d):
    x = d[PANEL].to_numpy()
    w = 1 / d.counts.to_numpy()
    w = w / w.mean()
    scale = StandardScaler().fit(x, sample_weight=w)
    return scale.transform(x), w, scale


def lr():
    return LogisticRegression(C=1.0, tol=1e-7, max_iter=500)


def full_exchanges(d, suffix=""):
    # Reversing the two labels for a goat preserves all inverse-cell weights.
    ids, g = np.unique(d.animal_id, return_inverse=True)
    y = d.y.to_numpy()
    folds = []
    for j in range(len(ids)):
        tr = g != j
        x, w, s = prep(d.loc[tr])
        folds.append((tr, x, w, s.transform(d.loc[~tr, PANEL].to_numpy())))
    rows = []
    for mask in product((0, 1), repeat=len(ids)):
        yi = y ^ np.array(mask)[g]
        metrics = []
        for tr, x, w, xt in folds:
            z = lr().fit(x, yi[tr], sample_weight=w).decision_function(xt)
            metrics.append(list(score(yi[~tr], z).values()))
        rows.append(
            dict(mask="g" + "".join(map(str, mask)), **dict(zip(METRICS, np.mean(metrics, axis=0))))
        )
    save(rows, "exchanges" + suffix)


def full_tests(n):
    rows = []
    for m in METRICS:
        mu = 0.5 if m in METRICS[:2] else 0.0
        # Magnitudes around chance, including every tie, on the full assignment orbit.
        v = abs(n[m] - mu)
        k = int((v >= v.iloc[0] - 1e-10).sum())
        rows.append(
            dict(
                metric=m,
                observed=n[m].iloc[0],
                baseline=mu,
                null_median=n[m].median(),
                extreme=k,
                assignments=len(n),
                p_two=k / len(n),
            )
        )
    out = pd.DataFrame(rows).sort_values("p_two")
    out["holm4"] = np.minimum(1, np.maximum.accumulate(out.p_two.to_numpy() * np.arange(4, 0, -1)))
    return out.sort_index().reset_index(drop=True)


def sensitivity(d):
    rows = []
    for h in sorted(d.animal_id.unique()) + ["three_each"]:
        if h == "three_each":
            sub = d[d.groupby("animal_id").counts.transform("min") >= 3]
            assert sub.animal_id.nunique() == 3
        else:
            sub = d[d.animal_id != h]
        stat = []
        for j in sorted(sub.animal_id.unique()):
            tr = sub[sub.animal_id != j]
            te = sub[sub.animal_id == j]
            x, w, scale = prep(tr)
            est = lr().fit(x, tr.y.to_numpy(), sample_weight=w)
            z = est.decision_function(scale.transform(te[PANEL].to_numpy()))
            stat.append(list(score(te.y.to_numpy(), z).values()))
        rows.append(
            dict(
                omit=str(h) if h != "three_each" else "restrict_min_3",
                n_goats=len(stat),
                n_calls=len(sub),
                **dict(zip(METRICS, np.mean(stat, axis=0))),
            )
        )
    return pd.DataFrame(rows)


def outputs(test, z, cohort, model, seed=0):
    return test[["file", "animal_id", "y"]].assign(
        cohort=cohort, model=model, seed=seed, logit=z, p_iso=expit(z)
    )


def linear(d, r, pred):
    folds = []
    for cohort, sel in [("paired", d), ("reference", d[d.animal_id.isin(r.animal_id)])]:
        ids = sorted(sel.animal_id.unique())
        for h in ids:
            dev = sel.loc[sel.animal_id != h]
            test = sel.loc[sel.animal_id == h]
            inner = {"global": [], "own": []}
            shifts = {}
            for j in [k for k in ids if k != h] + [h]:
                tr = dev[dev.animal_id != j]
                te = sel[sel.animal_id == j]
                x, w, s = prep(tr)
                est = lr().fit(x, tr.y.to_numpy(), sample_weight=w)
                z = est.decision_function(s.transform(te[PANEL].to_numpy()))
                ref = r[r.animal_id == j] if cohort == "reference" else r.iloc[:0]
                anchor = (
                    float(np.median(est.decision_function(s.transform(ref[PANEL].to_numpy()))))
                    if len(ref)
                    else 0.0
                )
                if j == h:
                    pred.append(outputs(test, z, cohort, "fixed"))
                for mode in ["global", "own"] if cohort == "reference" else ["global"]:
                    q = z - anchor if mode == "own" else z
                    if j == h:
                        q0, y0, w0 = np.concatenate(inner[mode], axis=1)
                        shifts[mode] = brentq(lambda b: (expit(q0 + b) - y0) @ w0, -1000.0, 1000.0)
                        pred.append(outputs(test, q + shifts[mode], cohort, mode))
                    else:
                        inner[mode].append(
                            np.vstack([q, te.y.to_numpy(), 1 / te.counts.to_numpy()])
                        )
                folds.append(
                    dict(
                        cohort=cohort,
                        outer=h,
                        scored_goat=j,
                        role="test" if j == h else "calibration",
                        fit_ids=" ".join(map(str, sorted(tr.animal_id.unique()))),
                        n_fit=len(tr),
                        n_test=len(te),
                        references=len(ref),
                        median_ref_logit=anchor if len(ref) else np.nan,
                        global_shift=shifts.get("global", np.nan),
                        own_shift=shifts.get("own", np.nan),
                    )
                )
    save(folds, "folds")


def net(d, test, seed, strength):
    import torch as t
    import torch.nn as nn
    import torch.nn.functional as fn

    t.manual_seed(seed)
    x, w, s = prep(d)
    _, g = np.unique(d.animal_id, return_inverse=True)
    xt = s.transform(test[PANEL].to_numpy())
    tx = t.tensor(x, dtype=t.float32)
    tw = t.tensor(w, dtype=t.float32)
    ty = t.tensor(d.y.to_numpy(), dtype=t.float32)
    tg = t.tensor(g, dtype=t.long)
    enc = nn.Sequential(nn.Linear(x.shape[1], 16), nn.Tanh(), nn.Linear(16, 6), nn.Tanh())
    head = nn.Linear(6, 1)
    caller = nn.Linear(6, len(np.unique(g)))
    opt = t.optim.AdamW(
        [*enc.parameters(), *head.parameters(), *caller.parameters()], lr=0.01, weight_decay=0.01
    )
    for _ in range(60):
        opt.zero_grad()
        z = enc(tx)
        context_loss = fn.binary_cross_entropy_with_logits(head(z).flatten(), ty, reduction="none")
        # Identical forward representation, reversed encoder gradient, ordinary ID head.
        rev = z.detach() - strength * (z - z.detach())
        id_loss = fn.cross_entropy(caller(rev), tg, reduction="none")
        loss = (tw * (context_loss + id_loss)).mean()
        loss.backward()
        opt.step()
    with t.no_grad():
        zt = enc(t.tensor(xt, dtype=t.float32))
        return enc(tx).numpy(), zt.numpy(), head(zt).flatten().numpy()


def neural(d, r, pred):
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    probes = []
    for seed, strength in product(SEEDS, STRENGTHS):
        model = f"GRL{strength:g}"
        for h in sorted(d.animal_id.unique()):
            tr = d[d.animal_id != h]
            te = d[d.animal_id == h]
            _, _, z = net(tr, te, seed, strength)
            pred.append(outputs(te, z, "paired", model, seed))
        # Separate task. Predict the ID of a known animal in a new recording context.
        tr = d.loc[d.animal_id.isin(r.animal_id)]
        x, xt, _ = net(tr, r, seed, strength)
        _, w, _ = prep(tr)
        s = StandardScaler().fit(x, sample_weight=w)
        probe = lr().fit(s.transform(x), tr.animal_id.to_numpy(), sample_weight=w)
        pr = probe.predict_proba(s.transform(xt))
        ids = probe.classes_
        row = r[["file", "animal_id"]].assign(model=model, seed=seed, assigned=ids[pr.argmax(1)])
        for k, i in enumerate(ids):
            row[f"p_{i}"] = pr[:, k]
        probes.append(row)
    save(pd.concat(probes), "probe")


def grouped(a):
    rows = []
    for (cohort, model, seed, goat), q in a.groupby(["cohort", "model", "seed", "animal_id"]):
        rows.append(
            dict(
                cohort=cohort,
                model=model,
                seed=seed,
                animal_id=goat,
                n_iso=q.y.sum(),
                n_frust=len(q) - q.y.sum(),
                **score(q.y.to_numpy(), q.logit.to_numpy()),
            )
        )
    return pd.DataFrame(rows)


def probe_summary(q):
    a = q.assign(correct=(q.animal_id == q.assigned).astype(float))
    return a.groupby(["model", "seed", "animal_id"], as_index=False).correct.mean()


def comparisons(a, b):
    ag = a.groupby(["cohort", "model", "animal_id"])[METRICS].mean()
    pb = b.groupby(["model", "animal_id"]).correct.mean()
    rows = []

    def calc(cohort, metric, model, base, diff):
        n = len(diff)
        signs = np.array(list(product((-1, 1), repeat=n)))
        p = (abs(signs @ diff) >= abs(diff.sum()) - 1e-10).mean()
        draw = np.random.default_rng(23142).choice(diff, size=(10000, n), replace=True).mean(axis=1)
        lo, hi = np.quantile(draw, [0.025, 0.975])
        rows.append(
            dict(
                cohort=cohort,
                metric=metric,
                model=model,
                base=base,
                n=n,
                delta=diff.mean(),
                lo=lo,
                hi=hi,
                improved=(diff > 1e-10).sum(),
                swap_p=p,
            )
        )

    for cohort, model, base in [
        ("paired", "global", "fixed"),
        ("reference", "own", "global"),
        ("paired", "GRL0.5", "GRL0"),
        ("paired", "GRL1", "GRL0"),
    ]:
        for m in (
            ["balanced_accuracy", "single_gain_bits"]
            if model in ["own", "global"]
            else ["within_auc", "balanced_accuracy"]
        ):
            calc(
                cohort,
                m,
                model,
                base,
                (ag.loc[cohort, model][m] - ag.loc[cohort, base][m]).to_numpy(),
            )
        if model.startswith("GRL"):
            calc("probe", "caller_recall", model, base, (pb.loc[model] - pb.loc[base]).to_numpy())
    out = pd.DataFrame(rows).sort_values("swap_p")
    out["holm10"] = np.minimum(
        1, np.maximum.accumulate(out.swap_p.to_numpy() * np.arange(10, 0, -1))
    )
    return out.sort_index().reset_index(drop=True)


def summary(a, b):
    avg = a.groupby(["cohort", "model", "animal_id"])[METRICS].mean().reset_index()
    avg["caller_recall"] = np.nan
    other = (
        b.groupby(["model", "animal_id"])
        .correct.mean()
        .reset_index()
        .rename(columns={"correct": "caller_recall"})
        .assign(cohort="probe")
    )
    table = pd.concat([avg, other], ignore_index=True)
    rows = []
    for (cohort, model), q in table.groupby(["cohort", "model"]):
        ix = np.random.default_rng(23142).choice(len(q), size=(10000, len(q)), replace=True)
        for m in ["caller_recall"] if cohort == "probe" else METRICS:
            v = q[m].to_numpy()
            lo, hi = np.quantile(v[ix].mean(1), [0.025, 0.975])
            rows.append(
                dict(cohort=cohort, model=model, metric=m, n=len(q), mean=v.mean(), lo=lo, hi=hi)
            )
    return pd.DataFrame(rows)


def experiment():
    d, r = data()
    pred = []
    linear(d, r, pred)
    full_exchanges(d)
    save(full_tests(read("exchanges")), "tests")
    save(sensitivity(d), "sensitivity")
    full_exchanges(d.loc[d.animal_id != 99030], "_without_99030")
    save(full_tests(read("exchanges_without_99030")), "tests_without_99030")
    neural(d, r, pred)
    save(pd.concat(pred), "predictions")
    a = grouped(read("predictions"))
    b = probe_summary(read("probe"))
    save(a, "by_goat")
    save(summary(a, b), "summary")
    save(comparisons(a, b), "comparisons")


def verify():
    d, r = data()
    a = read("predictions")
    q = read("probe")
    assert len(a) == 17 * len(d) + 3 * len(d.loc[d.animal_id.isin(r.animal_id)]) and len(
        q
    ) == 15 * len(r)
    assert np.allclose(expit(a.logit), a.p_iso)
    for (cohort, model, seed), part in a.groupby(["cohort", "model", "seed"]):
        raw = d if cohort == "paired" else d[d.animal_id.isin(r.animal_id)]
        assert part.file.is_unique and set(part.file) == set(raw.file)
        assert np.array_equal(
            raw.set_index("file").loc[part.file, ["animal_id", "y"]], part[["animal_id", "y"]]
        )
        assert seed in (SEEDS if model.startswith("GRL") else (0,))
    ids = np.sort(r.animal_id.unique())
    assert np.array_equal(ids[q[[f"p_{i}" for i in ids]].to_numpy().argmax(1)], q.assigned)
    assert np.array_equal(r.set_index("file").loc[q.file].animal_id, q.animal_id)
    for _, part in q.groupby(["model", "seed"]):
        assert part.file.is_unique and set(part.file) == set(r.file)
    folds = read("folds")
    assert len(folds) == 100 + 64
    for k in folds.itertuples():
        fit = set(map(int, k.fit_ids.split()))
        expect = set(d.animal_id if k.cohort == "paired" else r.animal_id) - {
            k.outer,
            k.scored_goat,
        }
        assert fit == expect and k.n_fit == d.animal_id.isin(fit).sum()
        assert k.references == (
            (r.animal_id == k.scored_goat).sum() if k.cohort == "reference" else 0
        )
        if k.role == "test":
            use = a[(a.cohort == k.cohort) & (a.animal_id == k.outer) & (a.seed == 0)].pivot(
                index="file", columns="model", values="logit"
            )
            assert np.allclose(use.fixed + k.global_shift, use["global"])
            if k.cohort == "reference":
                assert np.allclose(use.fixed - k.median_ref_logit + k.own_shift, use.own)
    n = read("exchanges")
    assert len(n) == 1024 and n["mask"].tolist() == [f"g{i:010b}" for i in range(1024)]
    n9 = read("exchanges_without_99030")
    assert len(n9) == 512 and n9["mask"].tolist() == [f"g{i:09b}" for i in range(512)]
    sens = read("sensitivity")
    assert np.allclose(sens.loc[sens.omit == "99030", METRICS].to_numpy()[0], n9[METRICS].iloc[0])
    assert sens.shape == (11, 7) and sens.n_goats.sum() == 93
    by = grouped(a)
    pb = probe_summary(q)
    assert np.allclose(
        by.query("cohort=='paired' and model=='fixed'")[METRICS].mean(), n[METRICS].iloc[0]
    )
    for name, expected in [
        ("by_goat", by),
        ("tests", full_tests(n)),
        ("tests_without_99030", full_tests(n9)),
        ("summary", summary(by, pb)),
        ("comparisons", comparisons(by, pb)),
    ]:
        pd.testing.assert_frame_equal(
            read(name), expected, check_dtype=False, atol=1.0e-9, rtol=1.0e-9
        )
    print(
        "Phase 17 checked file provenance, folds, offsets, 1,024 + 512 assignments, caller probes and paired metrics."
    )


INK = "#112F47"
TEAL = "#007565"
BLUE = "#315BA6"
RUST = "#b44722"
GREY = "#496176"
PALE = "#DCE7ED"


def page(title, subtitle):
    f = plt.figure(figsize=(11.25, 5.5), facecolor="white")
    f.text(0.038, 0.948, title, weight="bold", fontsize=16, va="top")
    f.text(0.038, 0.877, subtitle, color=GREY, fontsize=10.8, va="top")
    return f


def finish(f, name, note):
    f.text(0.038, 0.04, note, color=GREY, fontsize=9.35)
    for ext in ("pdf", "png"):
        f.savefig(
            F / f"{name}.{ext}", dpi=170, metadata={"CreationDate": None} if ext == "pdf" else {}
        )
    plt.close(f)


def dots(ax, a, b, names, labels, ref=0.5, xlim=(-0.02, 1.02)):
    y = np.arange(len(a))[::-1]
    if ref is not None:
        ax.axvline(ref, color=GREY, ls=":", lw=1.2)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=PALE, lw=0.75)
    ax.hlines(y, a, b, color=GREY, lw=1)
    ax.scatter(
        a, y, marker="o", facecolor="white", edgecolor=BLUE, lw=1.8, s=72, label=names[0], zorder=3
    )
    ax.scatter(b, y, marker="D", color=TEAL, s=25, label=names[1], zorder=4)
    ax.set_yticks(y, labels)
    if xlim:
        ax.set_xlim(*xlim)
    ax.set_ylim(-0.6, len(a) - 0.4)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False, ncol=2, fontsize=10)


def plots():
    F.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.3,
            "text.color": INK,
            "axes.labelcolor": GREY,
            "xtick.color": GREY,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.bottom": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "pdf.fonttype": 42,
        }
    )
    a = read("by_goat")
    b = read("summary")
    q = a.query("cohort=='paired' and model=='fixed'").sort_values(
        ["n_iso", "n_frust"], ascending=False
    )
    f = page(
        "Can the model order calls from a goat it has never heard?",
        "UK goats  •  Each row gives the ID and counts of isolation and frustration calls. Each goat has equal weight.",
    )
    ax = f.add_axes([0.228, 0.16, 0.696, 0.557])
    dots(
        ax,
        q.balanced_accuracy,
        q.within_auc,
        [
            f"Balanced accuracy at 0.5   {q.balanced_accuracy.mean():.1%}",
            f"Within-goat AUC   {q.within_auc.mean():.1%}",
        ],
        [f"{k.animal_id}     ({k.n_iso}, {k.n_frust})" for k in q.itertuples()],
    )
    ax.set_xticks(np.linspace(0, 1, 11), [f"{v}%" for v in range(0, 101, 10)])
    finish(
        f,
        "11_goat_ranking",
        "Cell-weighted logistic regression. AUC measures pair ordering. Balanced accuracy uses a common threshold. Dotted line marks chance.",
    )

    n = read("exchanges")
    t = read("tests").set_index("metric")
    f = page(
        "What happens if each goat’s two context labels are exchanged?",
        "Every one of the 1,024 assignments refits all ten leave-one-goat-out logistic models. The observed assignment is included.",
    )
    for j, (m, label) in enumerate(zip(METRICS[:2], ["Within-goat AUC", "Balanced accuracy"])):
        ax = f.add_axes([0.087 + j * 0.467, 0.195, 0.382, 0.5])
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=PALE)
        ax.hist(n[m], bins=np.linspace(0, 1, 41), color=BLUE, edgecolor="white", lw=0.5)
        ax.axvline(0.5, color=INK, lw=1.3, ls=":")
        ax.axvline(t.loc[m, "observed"], color=RUST, lw=2.7)
        ax.set_title(
            f"{label}    •    {t.loc[m, 'observed']:.1%}",
            color=INK,
            fontsize=11.4,
            weight="bold",
            pad=25,
        )
        ax.text(
            0.5,
            1.04,
            f"Two-sided p = {t.loc[m, 'p_two']:.4f}     Holm p = {t.loc[m, 'holm4']:.4f}",
            ha="center",
            transform=ax.transAxes,
            color=GREY,
        )
        ax.set(xlim=(0, 1), xlabel="Mean across goats")
        ax.set_xticks(np.linspace(0, 1, 6), [f"{v}%" for v in range(0, 101, 20)])
        if j == 0:
            ax.set_ylabel("Assignments", labelpad=8)
    finish(
        f,
        "12_goat_exchange",
        "Rust marks the observed score. Dotted line marks chance. Tests assume exchangeable context blocks within each goat. Holm covers four tests.",
    )

    f = page(
        "Can calls from a third context help set a decision threshold?",
        "Eight goats have food anticipation calls. Each fold learns the calibration offset on seven other goats using inner holdouts.",
    )
    r = a[a.cohort == "reference"]
    labels = [
        f"{row.outer}   ({row.references})"
        for row in read("folds")
        .query("cohort=='reference' and role=='test'")
        .sort_values("outer")
        .itertuples()
    ]
    for j, m in enumerate(["balanced_accuracy", "single_gain_bits"]):
        q0 = r.pivot(index="animal_id", columns="model", values=m)
        ax = f.add_axes([0.15 + j * 0.428, 0.208, 0.35, 0.512])
        dots(
            ax,
            q0["global"],
            q0.own,
            ["Group offset", "Own reference"],
            labels if not j else [""] * 8,
            ref=0 if j else 0.5,
            xlim=None if j else (-0.02, 1.02),
        )
        ax.set_xlabel(["Balanced accuracy", "Gain over even odds  (bits per call)"][j], labelpad=9)
        if not j:
            ax.set_xticks(np.linspace(0, 1, 6), [f"{v}%" for v in range(0, 101, 20)])
    finish(
        f,
        "13_goat_reference",
        "Reference counts in parentheses. Both rules score identical target calls. A constant offset within each goat preserves the ranking exactly.",
    )
    f = page(
        "The caller adversary did not consistently hide identity",
        "Same network, training schedule and five seeds. Context tests hold out goats. The separate ID probe holds out anticipation calls.",
    )
    for j, (metric, title) in enumerate(
        [
            ("within_auc", "Context ranking"),
            ("balanced_accuracy", "Balanced accuracy"),
            ("caller_recall", "Caller recall"),
        ]
    ):
        ax = f.add_axes([0.114 + 0.302 * j, 0.186, 0.238, 0.482])
        ax.grid(axis="x", color=PALE)
        ax.set_axisbelow(True)
        ax.set_title(title, fontsize=11.4, color=INK, weight="bold", pad=25)
        q = b[(b.metric == metric) & b.model.str.startswith("GRL")].sort_values("model")
        base = 0.125 if j == 2 else 0.5
        ax.axvline(base, color=GREY, lw=1.2, ls=":")
        for row, y, c in zip(q.itertuples(), [2, 1, 0], [BLUE, TEAL, RUST]):
            ax.hlines(y, row.lo, row.hi, color=c, lw=2)
            ax.scatter(row.mean, y, color=c, s=50, zorder=3)
            ax.text(row.mean, y + 0.23, f"{row.mean:.1%}", ha="center", color=c, weight="bold")
        ax.set(xlim=(0, 1), ylim=(-0.52, 2.65))
        ax.set_xticks(np.linspace(0, 1, 5), [f"{v}%" for v in range(0, 101, 25)])
        ax.set_yticks([2, 1, 0], ["Off", "0.5", "1.0"] if j == 0 else [""] * 3)
        if j == 0:
            ax.set_ylabel("Reversal strength", labelpad=10)
    finish(
        f,
        "14_goat_adversary",
        "Dotted lines mark chance for ten-goat context tests and an eight-goat ID probe. Intervals resample goats with predictions fixed.",
    )

    q = a.query("cohort=='paired' and model=='fixed'").sort_values("single_gain_bits")
    f = page(
        "A single goat can change the measured performance",
        "Left, each goat’s score with the full study group. Right, the nine-goat result after excluding that row’s goat and refitting every fold.",
    )
    ax = f.add_axes([0.112, 0.19, 0.364, 0.524])
    dots(
        ax,
        q.single_gain_bits,
        q.pair_gain_bits,
        ["Single call", "Pair of calls"],
        q.animal_id,
        ref=0,
        xlim=(-3.53, 1.1),
    )
    ax.set_xlabel("Gain over even odds  (bits per decision)", labelpad=6)
    sub = read("sensitivity")
    sub = sub[sub.omit != "restrict_min_3"].set_index("omit").loc[q.animal_id.astype(str)]
    ax = f.add_axes([0.573, 0.19, 0.364, 0.524])
    dots(
        ax,
        sub.balanced_accuracy,
        sub.within_auc,
        ["Balanced accuracy", "AUC"],
        q.animal_id,
        ref=0.5,
        xlim=(0.47, 1.02),
    )
    ax.set_xticks(np.linspace(0.5, 1, 6), [f"{v}%" for v in range(50, 101, 10)])
    ax.set_xlabel("Mean after excluding the named goat", labelpad=6)
    for ax in f.axes:
        for label in ax.get_yticklabels():
            if label.get_text() in ["99070", "99030"]:
                label.set_color(RUST)
                label.set_weight("bold")
    finish(
        f,
        "15_goat_logloss",
        "Each pair contains both contexts. Goat 99070 has one isolation call. Excluding goat 99030 leaves 69 calls and lowers balanced accuracy to 59.2%.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--plots", action="store_true")
    args = p.parse_args()
    if not (args.check or args.plots):
        T.mkdir(parents=True, exist_ok=True)
        experiment()
    verify()
    if not args.check:
        plots()
