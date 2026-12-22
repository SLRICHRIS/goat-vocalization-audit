"""Phase 18. Paired cluster refits, equivalence checks and sensitivity across species.

Run from the repository root. All inputs are published feature tables and out-of-fold
predictions. No synthetic recordings, labels or feature values are used.
"""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(Path("extension/src").resolve()))

# ruff: noqa: E402
import numpy as np
import pandas as pd
from design import PANEL, labels, source
from sklearn import config_context
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

T = Path("extension/tables")
OUT = Path("followup/tables")
FIG = Path("followup/figures")
N = 1000
SEED = 82463
TASKS = ["IT8", "UK3", "UK2"]
PROTOCOLS = ["random", "matched", "strict"]


def write(df, tag):
    pd.DataFrame(df).to_csv(OUT / f"uncertainty_{tag}.csv", index=False, float_format="%.12g")


def get_inputs(task):
    """Check fold and feature alignment with the previously released predictions."""
    if task == "IT8":
        df = source()
        frame = (
            pd.read_csv(T / "italy_predictions_Logistic.csv.gz")
            .query("task=='context' and protocol in ['random','matched','linked'] and seed==42")
            .copy()
        )
        frame["file"] = df.file.to_numpy()[frame.row]
        frame["protocol"] = frame.protocol.replace({"linked": "strict"})
    else:
        df = source("UK")
        kind = task[-1] + "way"
        if task == "UK2":
            df = df[df.context.ne("FoodAnticipation")].copy()
        frame = (
            pd.read_csv(T / "callers_predictions.csv")
            .query(
                f"task=='{kind}' and seed==42 and train_weight=='class' and cohort=='screened' and model=='LR' and protocol in ['random5','matched','logo']"
            )
            .copy()
        )
        frame["protocol"] = frame.protocol.replace({"logo": "strict", "random5": "random"})
        frame["pred"] = np.searchsorted(np.unique(df.context), frame.predicted)
        frame["truth"] = np.searchsorted(np.unique(df.context), frame.true)
    y = labels(df)
    X = np.ascontiguousarray(df[PANEL], dtype=float)
    _, g = np.unique(df.group, return_inverse=True)
    folds = []
    stored = []
    for p in PROTOCOLS:
        t = frame[frame.protocol == p].set_index("file", verify_integrity=True).loc[df.file]
        assert np.array_equal(t.truth, y)
        if task.startswith("UK"):
            assert np.array_equal(t.caller.to_numpy(), df.animal_id.to_numpy())
            assert df.animal_id.value_counts().idxmax() == 99030
            assert df.animal_id.nunique() == 19
        f = t.fold.to_numpy()
        if p == "strict":
            assert pd.DataFrame({"g": g, "f": f}).groupby("g").f.nunique().max() == 1
        folds.append(f)
        stored.append(t.pred.to_numpy())
    for k in np.unique(y):
        assert np.array_equal(np.bincount(folds[1][y == k]), np.bincount(folds[2][y == k]))
    return X, y, g, np.asarray(folds), np.asarray(stored)


def refit(X, y, folds, weights, italy):
    """Every copy keeps its original out-of-fold assignment in both protocols."""
    nclass = y.max() + 1
    pred = np.zeros_like(folds)
    estimator = LogisticRegression(C=1.0, max_iter=2000)
    active = weights > 0
    for k, f in enumerate(folds):
        for j in np.unique(f[active]):
            train = active & (f != j)
            test = active & (f == j)
            yt = y[train]
            w = weights[train]
            counts = np.bincount(yt, weights=w, minlength=nclass)
            if counts.min() == 0:
                return None
            balanced = w * (w.sum() / nclass) / counts[yt]
            # The earlier Italian pipeline used a plain scaler. The UK pipeline
            # used a class-weighted scaler. Both fit class-balanced logistic models.
            v = w if italy else balanced
            x = X[train]
            avg = v @ x / v.sum()
            x = x - avg
            sd = np.sqrt(v @ (x * x) / v.sum())
            sd[sd == 0] = 1
            estimator.fit(x / sd, yt, sample_weight=balanced)
            pred[k, test] = estimator.predict((X[test] - avg) / sd)
    return pred


def score(y, pred, w):
    k = y.max() + 1
    a = np.bincount(y * k + pred, weights=w, minlength=k * k).reshape(k, k)
    return 100 * np.mean(2 * np.diag(a) / (a.sum(axis=1) + a.sum(axis=0)))


def worker(task, indices):
    X, y, g, folds, stored = get_inputs(task)
    n = g.max() + 1
    rows = []
    with config_context(skip_parameter_validation=True):
        for b in indices:
            rng = np.random.default_rng([SEED, int(task == "IT8"), b])
            m = np.ones(n) if b == 0 else rng.multinomial(n, np.full(n, 1 / n))
            w = m[g]
            new = refit(X, y, folds, w, task == "IT8")
            if new is None:
                assert b != 0
                continue
            if b == 0:
                assert np.array_equal(new, stored), np.sum(new != stored, axis=1)
            row = dict(
                task=task,
                draw=b,
                units=int((m > 0).sum()),
                calls=int(w.sum()),
                dominant_count=int(m[np.argmax(np.bincount(g))]),
            )
            for kind, arr in [("frozen", stored), ("refit", new)]:
                for p, pred in zip(PROTOCOLS, arr):
                    val = score(y, pred, w)
                    if b == 0:
                        assert np.isclose(val, 100 * f1_score(y, pred, average="macro"))
                    row[kind + "_" + p] = val
            rows.append(row)
    return rows


def experiment(jobs=3):
    dfs = []
    for task in TASKS:
        print(task, "fitting", flush=True)
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            futures = [
                pool.submit(worker, task, range(i, min(i + 25, N + 1))) for i in range(0, N + 1, 25)
            ]
            rows = []
            for f in futures:
                rows.extend(f.result())
                if len(rows) % 200 == 0:
                    print(task, len(rows), flush=True)
        df = pd.DataFrame(rows)
        print(task, df.iloc[0].to_dict(), len(df) - 1, "eligible replicates", flush=True)
        dfs.append(df)
    write(pd.concat(dfs, ignore_index=True), "draws")


def mc_bounds(x, p):
    """95% order-statistic bounds on Monte Carlo error of a bootstrap quantile."""
    from scipy.stats import binom

    values = np.sort(x)
    i, j = binom.ppf([0.025, 0.975], len(values), p).astype(int)
    assert 0 < i < j < len(values)
    return values[i - 1], values[j]


def summary():
    d = pd.read_csv(OUT / "uncertainty_draws.csv")
    rows = []
    subsets = []
    for task, q in d.groupby("task", sort=False):
        assert q.draw.is_unique and q.draw.min() == 0 and q.draw.max() <= N
        assert np.allclose(q.iloc[0, 5:8].to_numpy(float), q.iloc[0, 8:11].to_numpy(float))
        for protocol in ["random", "matched"]:
            for kind in ["frozen", "refit"]:
                g = q[f"{kind}_{protocol}"] - q[f"{kind}_strict"]
                x = g.loc[q.draw != 0]
                lo, hi = x.quantile([0.025, 0.975])
                mc_lo = mc_bounds(x, 0.025)
                mc_hi = mc_bounds(x, 0.975)
                obs = g.loc[q.draw == 0].item()
                rows.append(
                    dict(
                        task=task,
                        protocol=protocol,
                        method=kind,
                        observed=obs,
                        valid=len(x),
                        excluded=N - len(x),
                        mean=x.mean(),
                        median=x.median(),
                        sd=x.std(),
                        lo=lo,
                        hi=hi,
                        low_mc_min=mc_lo[0],
                        low_mc_max=mc_lo[1],
                        high_mc_min=mc_hi[0],
                        high_mc_max=mc_hi[1],
                        basic_lo=2 * obs - hi,
                        basic_hi=2 * obs - lo,
                        fraction_positive=(x > 0).mean(),
                    )
                )
                if task.startswith("UK"):
                    for count, idx in [
                        ("0", q.dominant_count == 0),
                        ("1", q.dominant_count == 1),
                        ("2+", q.dominant_count >= 2),
                    ]:
                        z = g.loc[idx & q.draw.ne(0)]
                        a, b = z.quantile([0.025, 0.975])
                        subsets.append(
                            dict(
                                task=task,
                                protocol=protocol,
                                method=kind,
                                count_99030=count,
                                n=len(z),
                                mean=z.mean(),
                                median=z.median(),
                                lo=a,
                                hi=b,
                            )
                        )
    return pd.DataFrame(rows), pd.DataFrame(subsets)


def delete_one(y, pred, g, w, k):
    """Full statistic, followed by one out-of-fold statistic per omitted cluster."""
    a = np.bincount(g * k * k + y * k + pred, weights=w, minlength=(g.max() + 1) * k * k).reshape(
        -1, k, k
    )
    total = a.sum(axis=0, keepdims=True)
    samples = np.concatenate((total, total - a), axis=0)
    assert samples.sum(axis=2).min() > 0
    return 100 * (
        2 * samples.diagonal(axis1=1, axis2=2) / (samples.sum(axis=1) + samples.sum(axis=2))
    ).mean(axis=1)


def jackknife_se(values):
    x = values[1:]
    return np.sqrt((len(x) - 1) * np.mean((x - x.mean()) ** 2))


def equivalence():
    """TOST sensitivity of conditional removal contrasts across three margins."""
    from scipy.stats import norm, t

    base = pd.read_csv(T / "italy_design.csv").set_index("row")
    ref = (
        pd.read_csv(T / "italy_removal_summary.csv")
        .query("removal=='direct_250' and control=='class'")
        .set_index("model")
    )
    rows = []
    for model in ["Logistic", "Forest", "XGBoost"]:
        d = pd.read_csv(T / f"italy_removal_{model}.csv")
        assert d.row.is_unique and set(d.row) == set(base.index[base.split == "testing"])
        _, g = np.unique(base.loc[d.row, "group"], return_inverse=True)
        y = d.truth.to_numpy()
        assert np.array_equal(y, labels(source())[d.row.to_numpy()])
        w = np.ones(len(y))
        targeted = delete_one(y, d.direct_250.to_numpy(), g, w, 8)
        contrasts = np.array(
            [
                delete_one(y, d[c].to_numpy(), g, w, 8) - targeted
                for c in d
                if c.startswith("direct_250_class_")
            ]
        )
        obs = contrasts.mean(axis=0)
        gap = obs[0]
        r = len(contrasts)
        assert np.isclose(gap, 100 * ref.loc[model, "gap"], atol=2e-5)
        jack = jackknife_se(obs)
        control = contrasts[:, 0].std(ddof=1) / np.sqrt(r)
        se = np.hypot(jack, control)
        nu = se**4 / (jack**4 / g.max() + control**4 / (r - 1))
        half = t.ppf(0.95, nu) * se
        for delta in [1, 2, 3]:
            p1 = t.sf((gap + delta) / se, nu)
            p2 = t.cdf((gap - delta) / se, nu)
            rows.append(
                dict(
                    model=model,
                    clusters=g.max() + 1,
                    control_fits=r,
                    margin=delta,
                    gap=gap,
                    jackknife_se=jack,
                    control_mcse=control,
                    combined_se=se,
                    df=nu,
                    lo90=gap - half,
                    hi90=gap + half,
                    p_lower=p1,
                    p_upper=p2,
                    tost_p=max(p1, p2),
                    zero_effect_sensitivity=max(0.0, 2 * norm.cdf((delta - half) / se) - 1),
                    margin_for_80pct_at_zero=half + norm.ppf(0.90) * se,
                )
            )
    df = pd.DataFrame(rows)
    order = np.argsort(df.tost_p.to_numpy())
    df.loc[order, "holm9"] = np.minimum(
        np.maximum.accumulate((len(df) - np.arange(len(df))) * df.tost_p.to_numpy()[order]), 1.0
    )
    df["equivalent_holm"] = df.holm9 < 0.05
    return df


def units():
    """Leave-one-animal sensitivity conditional on the repeated archived predictions."""
    d = pd.read_csv(T / "species_predictions.csv")
    features = (
        pd.read_csv(T / "species_features.csv", dtype={"animal_id": str})
        .query("kept")
        .set_index("file", verify_integrity=True)
    )
    output = []
    for scheme, table in [("call", "scores"), ("animal", "equal_id")]:
        old = pd.read_csv(T / f"species_{table}.csv").set_index(["species", "model"])
        for (species, model), q in d.groupby(["species", "model"]):
            runs = []
            for _, block in q.groupby("rep"):
                assert block.file.is_unique
                meta = features.loc[block.file]
                assert meta.species.eq(species).all()
                y = block.y.to_numpy()
                assert np.array_equal(y, meta.valence.eq("Positive"))
                _, g, n = np.unique(meta.animal_id, return_inverse=True, return_counts=True)
                w = np.ones(len(g)) if scheme == "call" else 1 / n[g]
                runs.append(
                    delete_one(y, (block.file_p > 0.5).to_numpy(dtype=int), g, w, 2)
                    - delete_one(y, (block.id_p > 0.5).to_numpy(dtype=int), g, w, 2)
                )
            assert len(runs) == 5
            vals = np.mean(runs, axis=0)
            assert np.isclose(vals[0], old.loc[(species, model), "gap"] * 100)
            output.append(
                dict(
                    scheme=scheme,
                    model=model,
                    species=species,
                    individuals=len(n),
                    gap=vals[0],
                    jackknife_se=jackknife_se(vals),
                    omit_min=vals[1:].min(),
                    omit_max=vals[1:].max(),
                )
            )
    return pd.DataFrame(output)


def mixture(y, se, mu_scale, tau_scale, step=0.01):
    """Analytic conditional posterior for mu, integrated over tau by midpoint quadrature."""
    from scipy.optimize import brentq
    from scipy.special import logsumexp, ndtr

    tau = np.arange(0.5 * step, 80, step)
    v = se[None, :] ** 2 + tau[:, None] ** 2
    s2 = 1.0 / (1.0 / mu_scale**2 + (1 / v).sum(axis=1))
    mu = s2 * (y / v).sum(axis=1)
    logw = -0.5 * (
        (tau / tau_scale) ** 2
        + np.log(v).sum(axis=1)
        + (y**2 / v).sum(axis=1)
        - mu**2 / s2
        - np.log(s2)
    )
    w = np.exp(logw - logsumexp(logw))
    assert w[-50:].sum() < 1e-8
    out = {
        "mu_mean": w @ mu,
        "tau_median": np.interp(0.50, w.cumsum() - 0.5 * w, tau),
        "tau_lo": np.interp(0.025, w.cumsum() - 0.5 * w, tau),
        "tau_hi": np.interp(0.975, w.cumsum() - 0.5 * w, tau),
    }
    for name, var in [("mu", s2), ("predict", s2 + tau**2)]:
        sd = np.sqrt(var)

        def cdf(x):
            return w @ ndtr((x - mu) / sd)

        for label, p in [("lo", 0.025), ("median", 0.5), ("hi", 0.975)]:
            out[f"{name}_{label}"] = brentq(lambda z: cdf(z) - p, -200, 200)
        out[f"{name}_prob_positive"] = 1 - cdf(0)
    return out


def hierarchical(data):
    rows = []
    for (scheme, model), d in data.groupby(["scheme", "model"]):
        for spec in ["base", "narrow_tau", "wide_tau", "wide_mu", "double_se"] + [
            "omit_" + name for name in d.species
        ]:
            q = d.loc[("omit_" + d.species) != spec]
            ms = 20 if spec == "wide_mu" else 10
            ts = {"narrow_tau": 2, "wide_tau": 10}.get(spec, 5)
            inflation = 2 if spec == "double_se" else 1
            y = q.gap.to_numpy()
            se = q.jackknife_se.to_numpy() * inflation
            post = mixture(y, se, ms, ts)
            if spec == "base":
                fine = mixture(y, se, ms, ts, step=0.005)
                assert max(abs(post[x] - fine[x]) for x in post) < 0.001
            rows.append(
                dict(
                    scheme=scheme,
                    model=model,
                    spec=spec,
                    species=len(q),
                    mu_sd=ms,
                    tau_sd=ts,
                    se_multiplier=inflation,
                    **post,
                )
            )
    return pd.DataFrame(rows)


NAVY = "#112F47"
BLUE = "#315BA6"
TEAL = "#007565"
RUST = "#B44722"
FAINT = "#DCE7EF"


def page(title, subtitle, note):
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": NAVY,
            "axes.labelcolor": NAVY,
            "axes.titlecolor": NAVY,
            "xtick.color": NAVY,
            "ytick.color": NAVY,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.spines.bottom": False,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "pdf.fonttype": 42,
        }
    )
    f = plt.figure(figsize=(11.25, 5.5))
    f.text(0.037, 0.902, title, fontsize=18.8, fontweight="bold")
    f.text(0.038, 0.839, subtitle, fontsize=10.7)
    f.text(0.038, 0.045, note, fontsize=9.35)
    return f


def render(f, stem):
    import matplotlib.pyplot as plt

    f.savefig(FIG / f"{stem}.png", dpi=160)
    f.savefig(FIG / f"{stem}.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(f)


def linaxis(ax, limits, yticks, labels, xlabel):
    ax.set(xlim=limits, yticks=yticks, yticklabels=labels, xlabel=xlabel)
    ax.xaxis.labelpad = 6
    ax.tick_params(pad=4)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=FAINT)
    ax.axvline(0, color=NAVY, linewidth=0.9)


def boot_plot(s):
    f = page(
        "How much does refitting change the uncertainty?",
        "Logistic regression   •   File split minus group holdout, in macro F1 points. Both procedures use the same cluster weights.",
        "Dots show observed gaps. Bars span the central 95% across resamples. Matched folds align class counts before resampling.",
    )
    for i, (task, title) in enumerate(
        [
            ("IT8", "Italy, eight contexts"),
            ("UK3", "UK, three contexts"),
            ("UK2", "UK, two contexts"),
        ]
    ):
        ax = f.add_axes([0.121 + i * 0.305, 0.21, 0.232, 0.455])
        sub = s[s.task == task]
        lo = min(0, sub.lo.min())
        hi = sub.hi.max()
        span = hi - lo
        if i > 0:
            lo = s[s.task != "IT8"].lo.min()
            hi = s[s.task != "IT8"].hi.max()
            span = hi - lo
        linaxis(
            ax,
            [lo - 0.07 * span, hi + 0.07 * span],
            [1, 0],
            ["Random", "Matched"] if i == 0 else ["", ""],
            "Gap in points",
        )
        ax.set_ylim(-0.55, 1.55)
        ax.set_title(title, pad=8, fontweight="bold", fontsize=11.4)
        for j, (method, c, m, lab) in enumerate(
            [("frozen", BLUE, "o", "Frozen predictions"), ("refit", RUST, "D", "Training repeated")]
        ):
            q = sub[sub.method == method].set_index("protocol").loc[["random", "matched"]]
            y = np.array([1, 0]) + 0.15 - 0.3 * j
            ax.hlines(y, q.lo, q.hi, color=c, lw=2.6)
            ax.scatter(q.observed, y, marker=m, color=c, s=37, label=lab, zorder=3)
    f.legend(
        *ax.get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.816),
        ncol=2,
        frameon=False,
    )
    render(f, "16_uncertainty_refits")


def caller_plot(s):
    f = page(
        "One prolific goat changes the distribution of estimated gaps",
        "UK   •   The screened archive includes 217 calls from goat 99030. Each bootstrap sample draws 19 goats with replacement.",
        "Medians and central 95% ranges of refitted gaps, grouped by the number of times this goat was selected. These subsets describe sensitivity.",
    )
    lo, hi = min(s.lo.min(), 0), s.hi.max()
    for i, (task, title) in enumerate(
        [("UK3", "Three contexts"), ("UK2", "Isolation and frustration")]
    ):
        ax = f.add_axes([0.158 + i * 0.43, 0.20, 0.359, 0.466])
        sub = s[(s.task == task) & (s.method == "refit")]
        linaxis(
            ax,
            [lo - 2, hi + 2],
            [2, 1, 0],
            ["Absent", "Once", "Twice or more"] if i == 0 else ["", "", ""],
            "Gap in macro F1 points",
        )
        ax.set_ylim(-0.55, 2.55)
        ax.set_title(title, pad=8, fontweight="bold", fontsize=11.4)
        for j, (protocol, c, m, lab) in enumerate(
            [
                ("random", BLUE, "o", "Random minus caller holdout"),
                ("matched", TEAL, "D", "Matched minus caller holdout"),
            ]
        ):
            q = sub[sub.protocol == protocol].set_index("count_99030").loc[["0", "1", "2+"]]
            y = np.array([2, 1, 0]) + 0.17 - 0.34 * j
            ax.hlines(y, q.lo, q.hi, color=c, lw=2.4)
            ax.scatter(q["median"], y, marker=m, color=c, s=36, label=lab, zorder=3)
    f.legend(
        *ax.get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.816),
        ncol=2,
        frameon=False,
    )
    render(f, "17_uncertainty_influence")


def tost_plot(e):
    f = page(
        "Can we bound the effect of removing shared audio?",
        "Italy   •   Removing 250 ms matches versus class-matched controls on the same 837 test files. The three margins are exploratory.",
        "Left intervals are unadjusted. Right cells show Holm-adjusted equivalence p-values for nine tests. Green indicates p below 0.05.",
    )
    ax = f.add_axes([0.15, 0.208, 0.353, 0.485])
    q = e[e.margin == 1]
    y = np.array([2, 1, 0])
    linaxis(
        ax,
        [-3.9, 3.9],
        y,
        ["Logistic", "Random forest", "XGBoost"],
        "Control minus removal, macro F1 points",
    )
    ax.axvspan(-2, 2, color="#E8F4F3", zorder=-2)
    ax.set_ylim(-0.5, 2.5)
    ax.hlines(y, q.lo90, q.hi90, color=BLUE, lw=2.4)
    ax.scatter(q.gap, y, color=BLUE, s=40, zorder=3)
    ax.set_title("90% intervals and ±2-point band", fontweight="bold", fontsize=11.3, pad=13)
    a = f.add_axes([0.588, 0.208, 0.351, 0.485])
    a.set(
        xlim=(-0.5, 2.5),
        ylim=(-0.5, 2.5),
        xticks=[0, 1, 2],
        xticklabels=["±1 point", "±2 points", "±3 points"],
        yticks=[],
    )
    a.tick_params(pad=7)
    a.set_title("Evidence for equivalence", fontweight="bold", fontsize=11.3, pad=13)
    for i, row in enumerate(e.itertuples()):
        j = row.margin - 1
        k = 2 - i // 3
        c = TEAL if row.equivalent_holm else "#EAF0F7"
        a.bar(j, 0.958, bottom=k - 0.479, width=0.97, color=c)
        a.text(
            j,
            k,
            "<0.001" if row.holm9 < 0.001 else f"{row.holm9:.3f}",
            va="center",
            ha="center",
            color="white" if row.equivalent_holm else NAVY,
            fontweight="bold",
        )
    render(f, "18_uncertainty_equivalence")


def unit_plot(s):
    f = page(
        "The influence of individual animals varies across species",
        "OpenFARM   •   File split minus unseen-animal macro F1 in points. Each line spans the estimates after omitting one animal at a time.",
        "Dots mark estimates using all eligible animals. Omission affects scoring only. These ranges describe influence and do not represent confidence intervals.",
    )
    species = ["Goat", "Cow/cattle", "Sheep", "Wild boar", "Pig", "Przewalski's horse", "Horse"]
    for i, model in enumerate(["ExtraTrees", "Logistic"]):
        ax = f.add_axes([0.188 + i * 0.409, 0.192, 0.343, 0.484])
        linaxis(
            ax,
            [-5, 17],
            np.arange(7)[::-1],
            species if i == 0 else [""] * 7,
            "Gap in macro F1 points",
        )
        ax.set_ylim(-0.45, 6.45)
        ax.set_title(model, pad=6, fontweight="bold", fontsize=11.3)
        for j, (scheme, c, m, lab) in enumerate(
            [
                ("call", RUST, "o", "Equal weight per call"),
                ("animal", TEAL, "D", "Equal weight per animal"),
            ]
        ):
            q = s[(s.scheme == scheme) & (s.model == model)].set_index("species").loc[species]
            y = np.arange(7)[::-1] + 0.155 - 0.31 * j
            ax.hlines(y, q.omit_min, q.omit_max, color=c, lw=2)
            ax.scatter(q.gap, y, marker=m, color=c, s=25, label=lab, zorder=3)
    f.legend(
        *ax.get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.816),
        ncol=2,
        frameon=False,
    )
    render(f, "19_uncertainty_species")


def pooled_plot(s):
    f = page(
        "Average results leave room for a reversal in a new species",
        "Seven species   •   Bayesian estimates from call-weighted scores. Each model uses seven species estimates and their animal jackknife errors.",
        "Bars show 95% model intervals. Shared ancestry and protocols may violate exchangeability. No independent species validation was performed.",
    )
    for i, model in enumerate(["ExtraTrees", "Logistic"]):
        ax = f.add_axes([0.199 + i * 0.404, 0.192, 0.337, 0.484])
        linaxis(
            ax,
            [-9, 15],
            np.arange(5)[::-1],
            ["Base", "Less variation", "More variation", "Wider mean prior", "Double errors"]
            if i == 0
            else [""] * 5,
            "Gap in macro F1 points",
        )
        ax.set_ylim(-0.55, 4.55)
        ax.set_title(model, pad=6, fontweight="bold", fontsize=11.4)
        q = (
            s[(s.scheme == "call") & (s.model == model)]
            .set_index("spec")
            .loc[["base", "narrow_tau", "wide_tau", "wide_mu", "double_se"]]
        )
        for j, (kind, c, m, lab) in enumerate(
            [
                ("mu", TEAL, "o", "Population mean"),
                ("predict", RUST, "D", "New exchangeable species"),
            ]
        ):
            y = np.arange(5)[::-1] + 0.15 - 0.30 * j
            ax.hlines(y, q[kind + "_lo"], q[kind + "_hi"], color=c, lw=2)
            ax.scatter(
                q["mu_mean" if j == 0 else "predict_median"],
                y,
                marker=m,
                color=c,
                s=25,
                label=lab,
                zorder=3,
            )
    f.legend(
        *ax.get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.816),
        ncol=2,
        frameon=False,
    )
    render(f, "20_uncertainty_hierarchy")


def check_draws():
    d = pd.read_csv(OUT / "uncertainty_draws.csv")
    assert set(d.task) == set(TASKS)
    assert np.isfinite(d.iloc[:, 1:]).all().all()
    for task in TASKS:
        q = d.loc[d.task == task].reset_index(drop=True)
        assert q.draw.is_monotonic_increasing and q.draw.is_unique and q.draw.min() == 0
        assert ((q.iloc[:, 5:] >= 0) & (q.iloc[:, 5:] <= 100)).all().all()
        sample = pd.DataFrame(worker(task, [0, 1, N]))
        pd.testing.assert_frame_equal(
            sample,
            q[q.draw.isin([0, 1, N])].reset_index(drop=True),
            check_dtype=False,
            rtol=1e-9,
            atol=1e-9,
        )
        # Check the scoring-only columns on all resamples against released predictions.
        _, y, g, folds, stored = get_inputs(task)
        n = g.max() + 1
        # Independently verify the eligibility of every omitted bootstrap draw.
        missing = sorted(set(range(N + 1)) - set(q.draw))
        for b in missing:
            rng = np.random.default_rng([SEED, int(task == "IT8"), b])
            m = rng.multinomial(n, np.full(n, 1 / n))
            active = m[g] > 0
            absent = []
            for name, f in zip(PROTOCOLS, folds):
                for j in np.unique(f[active]):
                    counts = np.bincount(y[active & (f != j)], minlength=y.max() + 1)
                    absent.extend((name, j, k) for k in np.flatnonzero(counts == 0))
            assert absent and task == "UK2" and absent == [("matched", 10, 1)]
        print(task, len(q) - 1, "complete draws,", len(missing), "without all training classes")
        for row in q.itertuples():
            rng = np.random.default_rng([SEED, int(task == "IT8"), row.draw])
            m = np.ones(n) if row.draw == 0 else rng.multinomial(n, np.full(n, 1 / n))
            w = m[g]
            assert np.count_nonzero(m) == row.units and w.sum() == row.calls
            assert m[np.argmax(np.bincount(g))] == row.dominant_count
            for p, arr in zip(PROTOCOLS, stored):
                assert np.isclose(
                    getattr(row, "frozen_" + p), score(y, arr, w), atol=1e-9, rtol=1e-9
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        action="store_true",
        help="Check the saved tables and three retraining draws per task.",
    )
    mode.add_argument(
        "--reuse-draws",
        action="store_true",
        help="Regenerate summaries and figures from saved resamples.",
    )
    parser.add_argument("--jobs", type=int, default=3)
    a = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    if not (a.check or a.reuse_draws):
        experiment(a.jobs)
    check_draws()
    results, conditioned = summary()
    eq = equivalence()
    indiv = units()
    post = hierarchical(indiv)
    for key, frame in [
        ("intervals", results),
        ("dominance", conditioned),
        ("equivalence", eq),
        ("species", indiv),
        ("hierarchy", post),
    ]:
        if not a.check:
            write(frame, key)
        saved = pd.read_csv(OUT / f"uncertainty_{key}.csv")
        pd.testing.assert_frame_equal(saved, frame, check_dtype=False, rtol=1e-9, atol=1e-9)
    print(
        "Checked archived predictions, out-of-fold refits, paired resampling, intervals and sensitivity analyses."
    )
    if not a.check:
        boot_plot(results)
        caller_plot(conditioned)
        tost_plot(eq)
        unit_plot(indiv)
        pooled_plot(post)


if __name__ == "__main__":
    main()
