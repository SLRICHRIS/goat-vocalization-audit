"""Phase 14. Audit shortcuts from path-free names, separate fields and audio."""

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, mutual_info_score
from sklearn.metrics.cluster import contingency_matrix, expected_mutual_information
from sklearn.preprocessing import StandardScaler

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path("extension/src").resolve()))
from design import PANEL, R, designs, exclusions, labels, source  # noqa: E402

T = Path("followup/tables")
P = Path("followup/figures")
T.mkdir(parents=True, exist_ok=True)
P.mkdir(parents=True, exist_ok=True)
HEADER = ["sr", "channels", "storage_bits", "expected_samples", "header_minus_actual_bytes"]
LEVEL = ["peak_abs", "rms_dbfs", "floor_gap_db", "zero_frac", "edge_zero_frac", "clip_frac"]
SKIP = [0, 1, 2, 5, 10, 20, 40]
IDENT = {"IT": "stem", "UK": "caller ID"}
HOLD = {"IT": "linked", "UK": "caller"}
BOOT = 5000


def store(d, name):
    pd.DataFrame(d).to_csv(T / ("metadata_" + name + ".csv"), index=False, float_format="%.12g")


def read(name):
    return pd.read_csv(T / ("metadata_" + name + ".csv"))


def cohort(c):
    d = source(c)
    if c == "UK":
        d = d.loc[d.context.ne("FoodAnticipation")].reset_index(drop=True)
    return d.merge(pd.read_csv(R / f"{c}_headers.csv"), on="file", validate="1:1")


def extract_sizes(italy, data):
    """Measure actual WAV byte lengths after digest validation. Never export recordings."""
    import pyarrow.parquet as pq

    rows = []

    def measure(d, c, get):
        for i, row in enumerate(d.itertuples()):
            raw = get(row.file)
            assert hashlib.sha256(raw).hexdigest() == row.sha256
            rows.append(dict(country=c, row=i, sha256=row.sha256, wav_bytes=len(raw)))

    with zipfile.ZipFile(italy) as z:
        keys = {n.replace(chr(92), "/"): n for n in z.namelist()}
        measure(cohort("IT"), "IT", lambda f: z.read(keys[f]))
    files = {}
    for split in ("train_raw", "test_raw"):
        for block in pq.ParquetFile(data / (split + ".parquet")).iter_batches(
            batch_size=32, columns=["species", "audio", "audio_filename"]
        ):
            for r in block.to_pylist():
                if r["species"] == "Goat":
                    files[r["audio_filename"]] = r["audio"]["bytes"]
    measure(cohort("UK"), "UK", files.__getitem__)
    store(rows, "sizes")


def inputs(c):
    d = cohort(c)
    z = read("sizes").query("country==@c")
    assert np.array_equal(d.sha256, z.sha256) and np.array_equal(z.row, np.arange(len(d)))
    d["wav_bytes"] = z.wav_bytes.to_numpy()
    assert np.array_equal(d.expected_samples, d.decoded_samples)
    d["basename"] = d.file.str.replace(chr(92), "/", regex=False).str.split("/").str[-1]
    assert not d.basename.str.contains("/").any()
    if c == "IT":
        parts = d.basename.str.extract(
            r"^wav\.([a-z0-9]{8})\.ingestion-([a-z0-9]+-[a-z0-9]+)\.s(\d+)\.wav$"
        )
        assert not parts.isna().any().any()
        d["key"] = d.basename.str.rsplit(".s", n=1).str[0]
        assert np.array_equal(d.key, d.stem)
        d["token"] = parts[0]
        d["number"] = d.token.map(lambda a: int(a, 36))
        d["chunk"] = parts[2].astype(int)
        d["batch"] = parts[1]
    else:
        d["key"] = d.group
        d["token"] = d.basename.str.extract(r"^ungulate_call_(\d+)\.wav$")[0]
        d["number"] = d.token.astype(int)
    d["opaque"] = d.basename.map(lambda n: int(hashlib.sha256(n.encode()).hexdigest()[:15], 16))
    assert d.opaque.is_unique
    d["token_rank"] = pd.factorize(d.number, sort=True)[0] + 1
    return d


def mode(y, x, tr, te):
    """Use only training context counts, then the training mode on unmatched keys."""
    vals, ix = np.unique(x[tr], return_inverse=True)
    k = int(y.max()) + 1
    m = np.bincount(k * ix + y[tr], minlength=k * len(vals)).reshape(len(vals), k).argmax(1)
    j = np.searchsorted(vals, x[te]).clip(max=len(vals) - 1)
    known = vals[j] == x[te]
    return np.where(known, m[j], np.bincount(y[tr]).argmax()), known


def nearest(y, x, tr, te, skips):
    """Fit a majority per distinct training number. Stable sort breaks ties downward."""
    v, i = np.unique(x[tr], return_inverse=True)
    k = int(y.max()) + 1
    m = np.bincount(k * i + y[tr], minlength=k * len(v)).reshape(len(v), k).argmax(1)
    j = np.argsort(np.abs(x[te, None] - v), axis=1, kind="stable")[:, skips]
    return m[j], v[j]


def fit_fold(d, c, y, tr, te, include_all):
    pred, seen = mode(y, d.key.to_numpy(), tr, te)
    res = {"majority": np.repeat(np.bincount(y[tr]).argmax(), len(te)), "key": pred}
    skips = SKIP if include_all else [0]
    near, num = nearest(y, d.number.to_numpy(), tr, te, skips)
    res.update({f"number_skip{a}": p for a, p in zip(skips, near.T)})
    if not include_all:
        return res, seen, num[:, 0]
    res["opaque"] = nearest(y, d.opaque.to_numpy(), tr, te, [0])[0][:, 0]
    if c == "IT":
        for nm in ["batch", "chunk"]:
            res[nm] = mode(y, d[nm].to_numpy(), tr, te)[0]
    models = {
        "header": HEADER,
        "bytes": ["wav_bytes"],
        "duration": ["clip_s"],
        "level": LEVEL,
        "acoustic": PANEL,
    }

    def classify(train, test):
        m = LogisticRegression(C=1, class_weight="balanced", max_iter=1500)
        m.fit(train, y[tr])
        assert m.n_iter_.max() < 1500
        return m.predict(test)

    def scale(cols):
        x = d[cols].to_numpy(float)
        assert np.isfinite(x).all()
        return StandardScaler().fit(x[tr]).transform(x)

    for name, cols in models.items():
        x = scale(cols)
        res[name] = classify(x[tr], x[te])
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=False)
    train = vectorizer.fit_transform(d.basename.iloc[tr])
    test = vectorizer.transform(d.basename.iloc[te])
    res["characters"] = classify(train, test)
    xx = scale(PANEL + LEVEL + ["clip_s"])
    res["combined"] = classify(hstack([train, xx[tr]]), hstack([test, xx[te]]))
    return res, seen, num[:, 0]


def f1(mat):
    den = mat.sum(-1) + mat.sum(-2)
    return (2 * mat.diagonal(axis1=-2, axis2=-1) / np.maximum(1, den)).mean(-1)


def scores(o, c, protocol, methods):
    k = o.truth.nunique()
    g = pd.factorize(o.group, sort=True)[0]
    n = g.max() + 1
    y = o.truth.to_numpy()
    cm = np.stack(
        [
            np.bincount((g * k + y) * k + o[m], minlength=n * k * k).reshape(n, k, k)
            for m in methods
        ],
        axis=1,
    )
    point = f1(cm.sum(0))
    rg = np.random.default_rng(14014)
    draws = []
    for _ in range(BOOT // 250):
        w = rg.multinomial(n, np.full(n, 1 / n), size=250).astype(float)
        draws.append(f1((w @ cm.reshape(n, -1)).reshape(len(w), len(methods), k, k)))
    lo, hi = np.quantile(np.concatenate(draws), [0.025, 0.975], axis=0)
    for j, m in enumerate(methods):
        assert abs(point[j] - f1_score(y, o[m], average="macro")) < 1e-10
        yield dict(
            country=c,
            protocol=protocol,
            method=m,
            n_train_min=o.n_train.min(),
            n_train_max=o.n_train.max(),
            n_test=len(o),
            n_groups=n,
            known_keys=o.seen_key.sum(),
            correct=int((o[m] == y).sum()),
            accuracy=(o[m] == y).mean(),
            macro_f1=point[j],
            lo=lo[j],
            hi=hi[j],
        )


def paired(df):
    for c in ["IT", "UK"]:
        d = df[df.country == c]
        a = d[d.protocol == "random"].sort_values("row")
        b = d[d.protocol == HOLD[c]].sort_values("row")
        assert np.array_equal(a[["row", "truth", "group"]], b[["row", "truth", "group"]])
        g = pd.factorize(a.group, sort=True)[0]
        y = a.truth.to_numpy()
        k = y.max() + 1
        n = g.max() + 1
        for m in ["number_skip0", "opaque", "characters", "key", "acoustic", "combined"]:
            cm = np.stack(
                [
                    np.bincount(
                        (g * k + y) * k + part[m].to_numpy(dtype=int), minlength=n * k * k
                    ).reshape(n, k, k)
                    for part in (a, b)
                ],
                axis=1,
            )
            point = f1(cm.sum(0))
            rg = np.random.default_rng(14014)
            draws = []
            for _ in range(BOOT // 250):
                w = rg.multinomial(n, np.full(n, 1 / n), size=250).astype(float)
                score = f1((w @ cm.reshape(n, -1)).reshape(len(w), 2, k, k))
                draws.extend(score[:, 0] - score[:, 1])
            lo, hi = np.quantile(draws, [0.025, 0.975])
            yield dict(
                country=c,
                method=m,
                file_f1=point[0],
                held_f1=point[1],
                gap=point[0] - point[1],
                lo=lo,
                hi=hi,
            )


def information(d, c):
    y = labels(d)
    fields = ["key", "number", "basename", "wav_bytes", "clip_s", "header_minus_actual_bytes"]
    if c == "IT":
        fields += ["batch", "chunk", "linked_group"]
    entropy = mutual_info_score(y, y) / np.log(2)
    for field in fields:
        x = pd.factorize(d[field])[0]
        counts = contingency_matrix(x, y)
        raw = mutual_info_score(None, None, contingency=counts) / np.log(2)
        expected = expected_mutual_information(counts, len(x)) / np.log(2)
        den = entropy - expected
        yield dict(
            country=c,
            field=field,
            values=len(counts),
            context_bits=entropy,
            conditional_bits=max(0, entropy - raw),
            mutual_bits=raw,
            expected_bits=expected,
            excess_bits=raw - expected,
            adjusted_fraction=(raw - expected) / den if den > 1e-9 else np.nan,
            unique_label_values=(counts.astype(bool).sum(1) == 1).sum(),
        )


def evaluate():
    summaries = []
    predicted = []
    features = []
    infos = []
    runs = []
    for c in ["IT", "UK"]:
        d = inputs(c)
        y = labels(d)
        cols = [
            "basename",
            "token",
            "number",
            "token_rank",
            "key",
            "group",
            "context",
            "wav_bytes",
            "clip_s",
        ] + (["batch", "chunk"] if c == "IT" else [])
        features.append(d[cols].assign(country=c, row=np.arange(len(d)), truth=y))
        infos.extend(information(d, c))
        sort = d.sort_values("number")
        for j, (_, b) in enumerate(
            sort.groupby(sort.context.ne(sort.context.shift()).cumsum()), start=1
        ):
            runs.append(
                dict(
                    country=c,
                    run=j,
                    context=b.context.iloc[0],
                    files=len(b),
                    groups=b.group.nunique(),
                    tokens=b.token.nunique(),
                    rank_min=b.token_rank.min(),
                    rank_max=b.token_rank.max(),
                    first=b.token.iloc[0],
                    last=b.token.iloc[-1],
                )
            )
        folds = dict(designs(d, c))
        if c == "IT":
            rem = exclusions(d)
            # Union linked groups that also share a numeric token, including transitive joins.
            z = pd.factorize(d.group, sort=True)[0]
            for ix in d.groupby("number").indices.values():
                ids = np.unique(z[ix])
                if len(ids) > 1:
                    z[np.isin(z, ids)] = ids.min()
            assert pd.Series(z).groupby(d.number).nunique().max() == 1
            assert pd.Series(z).groupby(d.group).nunique().max() == 1
            folds["component_loo"] = z
            for key, mask in rem.items():
                folds["remove_" + key] = np.where(mask, -2, folds["supplied"])
        for protocol, v in folds.items():
            full = protocol in ["supplied", "random", HOLD[c]]
            pieces = []
            for f in np.unique(v[v >= 0]):
                tr, te = np.flatnonzero((v != f) & (v != -2)), np.flatnonzero(v == f)
                assert set(y[tr]) == set(y)
                if protocol in ["component_loo", HOLD[c]]:
                    assert set(d.group.iloc[tr]).isdisjoint(d.group.iloc[te])
                res, seen, num = fit_fold(d, c, y, tr, te, full)
                pieces.append(
                    pd.DataFrame(
                        dict(
                            country=c,
                            protocol=protocol,
                            row=te,
                            fold=f,
                            n_train=len(tr),
                            truth=y[te],
                            group=d.group.to_numpy()[te],
                            seen_key=seen,
                            nearest_number=num,
                            **res,
                        )
                    )
                )
            out = pd.concat(pieces).sort_values("row")
            assert out.row.is_unique and len(out) == sum(v >= 0)
            predicted.append(out)
            summaries.extend(scores(out, c, protocol, list(res)))
    store(pd.concat(features), "inputs")
    store(infos, "information")
    store(runs, "runs")
    store(summaries, "scores")
    df = pd.concat(predicted)
    store(paired(df), "gaps")
    for field in df.select_dtypes("float"):
        df[field] = df[field].astype("Int64")
    df.drop(columns="group").to_csv(
        T / "metadata_predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    validate()


def validate():
    """Independent two-neighbour calculation for the primary numeric-token results."""
    from bisect import bisect_left
    from collections import Counter, defaultdict

    out = pd.read_csv(T / "metadata_predictions.csv.gz")
    key = read("scores")
    for c in ["IT", "UK"]:
        d = inputs(c)
        y = labels(d)
        raw = d.file.map(lambda s: Path(s).name)
        value = [int(a.split(".")[1], 36) if c == "IT" else int(a[14:-4]) for a in raw]
        for protocol, v in designs(d, c):
            data = out.query("country==@c and protocol==@protocol").set_index("row")
            for fold in np.unique(v[v >= 0]):
                hist = defaultdict(Counter)
                for i in np.flatnonzero(v != fold):
                    hist[value[i]][y[i]] += 1
                numbers = sorted(hist)
                for i in np.flatnonzero(v == fold):
                    j = bisect_left(numbers, value[i])
                    b = min(numbers[max(0, j - 1) : j + 1], key=lambda n: (abs(value[i] - n), n))
                    assert data.at[i, "nearest_number"] == b
                    assert data.at[i, "number_skip0"] == min(
                        hist[b], key=lambda k: (-hist[b][k], k)
                    )
            if c == "IT":
                assert (data.number_skip0 == data.truth).all()
    assert (
        abs(
            key.query('country=="UK" and protocol=="random" and method=="key"').macro_f1.item()
            - 0.799834574
        )
        < 1e-8
    )
    assert (
        key.query('country=="IT" and protocol=="supplied" and method=="key"').correct.item() == 787
    )
    for r in key.itertuples():
        subset = out[(out.country == r.country) & (out.protocol == r.protocol)]
        assert subset[r.method].notna().all() and len(subset) == r.n_test
        assert (subset[r.method] == subset.truth).sum() == r.correct
        assert abs(f1_score(subset.truth, subset[r.method], average="macro") - r.macro_f1) < 1e-9
    assert len(out) == len(out.drop_duplicates(["country", "protocol", "row"]))


NAVY = "#112F47"
TEAL = "#007565"
BLUE = "#315BA6"
RUST = "#b44722"
GRID = "#d8e5ed"
NOTE = "#405d73"


def canvas(title, description):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": NAVY,
            "axes.labelcolor": NOTE,
            "axes.edgecolor": GRID,
            "xtick.color": NOTE,
            "ytick.color": NAVY,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "axes.spines.bottom": False,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "axes.axisbelow": True,
            "pdf.fonttype": 42,
        }
    )
    f = plt.figure(figsize=(11.25, 5.5))
    f.text(0.036, 0.926, title, size=16.5, weight="bold")
    f.text(0.036, 0.87, description, size=10.2, color=NOTE)
    return f


def save(f, name, foot):
    f.text(0.036, 0.031, name[:2] + "    /    " + foot, size=9, color=NOTE)
    f.savefig(P / (name + ".png"), dpi=164)
    f.savefig(P / (name + ".pdf"), metadata={"CreationDate": None})
    plt.close(f)


def graphs():
    runs = read("runs")
    s = read("scores")
    f = canvas(
        "Context labels cluster along the filename sequence",
        "Each bar marks a run of consecutive identifiers with one context. The horizontal scale gives rank among distinct numbers.",
    )
    it = [
        "Parturition",
        "Heat",
        "Feed distribution",
        "Injury or death",
        "Presence of unknown visitors",
        "Social isolation",
        "Mother-kid reunion",
        "Mother-kid separation",
    ]
    lab = [
        "Parturition",
        "Heat",
        "Feed distribution",
        "Injury or death",
        "Visitors",
        "Social isolation",
        "Reunion",
        "Separation",
    ]
    for c, rect, words, names, title in [
        (
            "IT",
            [0.175, 0.410, 0.782, 0.368],
            it,
            lab,
            "Italy    /    848 numbers in 10 runs across 4,147 recordings",
        ),
        (
            "UK",
            [0.175, 0.14, 0.782, 0.115],
            ["FoodFrustration", "ShortIsolation"],
            ["Food frustration", "Short isolation"],
            "UK    /    264 numbers in 24 runs across 264 recordings",
        ),
    ]:
        a = f.add_axes(rect)
        z = runs[runs.country == c]
        a.set_title(title, loc="left", weight="bold", size=11, pad=7)
        a.set_ylim(len(words) - 0.5, -0.5)
        a.set_yticks(range(len(names)), names, fontsize=9)
        a.set_xlim(0.5, z.rank_max.max() + 0.5)
        a.set_xticks(
            [1, 100, 200, 300, 400, 500, 600, 700, 800, 848]
            if c == "IT"
            else [1, 50, 100, 150, 200, 250, 264]
        )
        a.tick_params(axis="x", labelsize=8.5)
        a.grid(axis="x", color=GRID)
        for r in z.itertuples():
            loc = words.index(r.context)
            a.barh(
                loc,
                r.tokens,
                left=r.rank_min - 0.5,
                height=0.64,
                color=RUST if "isolat" in r.context.lower() else TEAL if loc % 2 == 0 else BLUE,
            )
    save(
        f,
        "01_filename_order",
        "Italy uses base-36 tokens. UK uses decimal indices. Spacing along the axis does not represent elapsed time.",
    )
    f = canvas(
        "Filenames, recording properties and acoustic features",
        "Pooled macro F1 in percent. Whiskers show 95% intervals from resampling linked recording groups or goats with predictions fixed.",
    )
    ways = [
        "number_skip0",
        "characters",
        "key",
        "opaque",
        "duration",
        "bytes",
        "header",
        "level",
        "acoustic",
        "combined",
    ]
    names = [
        "Nearest number",
        "Name fragments",
        "Stem or caller ID",
        "Opaque name",
        "Duration",
        "File size",
        "WAV header",
        "Level and zeros",
        "Acoustic panel",
        "Combined model",
    ]
    for j, c in enumerate(["IT", "UK"]):
        a = f.add_axes([0.181 + 0.409 * j, 0.153, 0.362, 0.532])
        a.set_title(
            "Italy    /    8 contexts" if not j else "UK    /    2 contexts",
            size=11,
            pad=11,
            loc="left",
            weight="bold",
        )
        for mode, col, offset, lab in [
            ("random", BLUE, -0.14, "By file"),
            (HOLD[c], TEAL, 0.14, "By recording group" if not j else "By caller"),
        ]:
            q = s[(s.country == c) & (s.protocol == mode)].set_index("method").loc[ways]
            a.errorbar(
                q.macro_f1 * 100,
                np.arange(len(names)) + offset,
                xerr=np.maximum(0, np.array([q.macro_f1 - q.lo, q.hi - q.macro_f1]) * 100),
                fmt="o",
                markersize=4.8,
                capsize=2,
                lw=1.25,
                color=col,
                label=lab,
            )
        a.legend(
            loc="upper left",
            bbox_to_anchor=(-0.025, 1.275),
            ncol=2,
            frameon=False,
            fontsize=9,
            handletextpad=0.25,
            columnspacing=1,
        )
        a.set_ylim(len(names) - 0.5, -0.5)
        a.set_yticks(range(len(names)), names if not j else [""] * len(names), fontsize=9.5)
        a.set_xlim(-2, 102)
        a.set_xticks(range(0, 101, 20))
        a.grid(axis="x", color=GRID)
        for y in [3.5, 6.5]:
            a.axhline(y, color=GRID, lw=0.8, ls="--")
    save(
        f,
        "02_metadata_scores",
        "Level and zeros use the waveform. The combined model uses names, duration, level, zero fractions and acoustic features.",
    )
    f = canvas(
        "The Italian filename number survives source exclusion",
        "Each training rule uses the same 837 test recordings. Only the training examples change.",
    )
    order = [
        "supplied",
        "remove_identical",
        "remove_direct_250",
        "remove_connected",
        "remove_source",
    ]
    z = s[s.country == "IT"].pivot(index="protocol", columns="method", values="macro_f1").loc[order]
    t = s[(s.country == "IT") & (s.method == "key")].set_index("protocol").loc[order]
    a = f.add_axes([0.09, 0.225, 0.85, 0.49])
    for name, col, mark, lab in [
        ("number_skip0", TEAL, "o", "Nearest filename number"),
        ("key", BLUE, "s", "Exact stem with majority fallback"),
    ]:
        a.plot(
            range(len(z)),
            z[name] * 100,
            linewidth=2.3,
            marker=mark,
            color=col,
            label=lab,
            markersize=6,
        )
    for i, v in enumerate(z.key):
        a.annotate(
            f"{100 * v:.2f}%",
            xy=(i, v * 100),
            xytext=(-16 if i == 3 else 17 if i == 4 else 0, -16 if i < 4 else 10),
            textcoords="offset points",
            ha="center",
            color=BLUE,
            weight="bold",
        )
    a.grid(axis="y", color=GRID)
    a.set_ylim(-1, 104)
    a.set_ylabel("Macro F1 (%)")
    a.set_xticks(
        range(len(z)),
        [
            f"{k}\n{n:,} train"
            for k, n in zip(
                [
                    "Original split",
                    "No identical files",
                    "No direct matches",
                    "No linked excerpts",
                    "No linked sources",
                ],
                t.n_train_min,
            )
        ],
        fontsize=9.5,
    )
    a.legend(frameon=False, bbox_to_anchor=(0.5, 1.215), loc="upper center", ncol=2, fontsize=10)
    save(
        f,
        "03_metadata_exclusions",
        "Direct matches require 250 ms of shared audio. Full source exclusion leaves 589 files and changes the training class mix.",
    )
    f = canvas(
        "How much does a nearby number matter?",
        "For each test file, skip the indicated number of closest distinct training identifiers before predicting the label.",
    )
    for j, c in enumerate(["IT", "UK"]):
        a = f.add_axes([0.09 + 0.46 * j, 0.20, 0.395, 0.50])
        a.set_title(
            "Italy    /    base 36" if not j else "UK    /    decimal",
            loc="left",
            size=11,
            pad=9,
            weight="bold",
        )
        for mode, col, mark, lab in [
            ("random", BLUE, "o", "By file"),
            (HOLD[c], TEAL, "s", "By recording group" if not j else "By caller"),
        ]:
            vals = (
                s[(s.country == c) & (s.protocol == mode)]
                .set_index("method")
                .loc[[f"number_skip{i}" for i in SKIP]]
                .macro_f1
                * 100
            )
            a.plot(
                np.arange(len(vals)),
                vals,
                linewidth=1.8,
                marker=mark,
                color=col,
                label=lab,
                markersize=7 if mode == "random" else 4,
            )
        a.set_xticks(range(len(SKIP)), SKIP)
        a.set_xlabel("Distinct training numbers skipped", labelpad=6)
        a.set_ylim(0, 104)
        a.grid(axis="y", color=GRID)
        if not j:
            a.set_ylabel("Macro F1 (%)")
        a.legend(
            loc="upper left",
            bbox_to_anchor=(-0.025, 1.275),
            ncol=2,
            frameon=False,
            fontsize=9,
            handletextpad=0.4,
            columnspacing=1,
        )
    save(
        f,
        "04_metadata_distance",
        "Each marker evaluates the same held-out files. Positions show successive settings. Numeric gaps between settings vary.",
    )
    f = canvas(
        "Unique identifiers can give misleading information scores",
        "Observed mutual information and its expected value under random allocation with both category counts fixed.",
    )
    x = read("information")
    for j, c in enumerate(["IT", "UK"]):
        a = f.add_axes([0.165 + 0.47 * j, 0.16, 0.31, 0.54])
        ways = ["key", "number", "basename", "wav_bytes", "clip_s", "header_minus_actual_bytes"]
        names = [
            "Stem" if not j else "Caller ID",
            "Number",
            "Full basename",
            "File size",
            "Duration",
            "Header offset",
        ]
        q = x[x.country == c].set_index("field").loc[ways]
        a.set_title(
            "Italy    /    8 contexts" if not j else "UK    /    2 contexts",
            size=11,
            pad=9,
            loc="left",
            weight="bold",
        )
        a.barh(
            np.arange(len(names)) - 0.175, q.mutual_bits, height=0.32, color=TEAL, label="Observed"
        )
        a.barh(
            np.arange(len(names)) + 0.175,
            q.expected_bits,
            height=0.32,
            color="#9eb8cb",
            label="Expected",
        )
        a.legend(
            loc="upper left",
            bbox_to_anchor=(-0.025, 1.24),
            ncol=2,
            frameon=False,
            fontsize=9,
            handletextpad=0.4,
            columnspacing=1,
        )
        a.set_yticks(range(len(names)), names, fontsize=9.5)
        a.invert_yaxis()
        a.grid(axis="x", color=GRID)
        a.set_xlabel("Information about context (bits)", labelpad=4)
        a.set_xlim(0, 3 if c == "IT" else 1)
    save(
        f,
        "05_metadata_information",
        "This reference accounts for the number of possible field values. It gives no significance test for repeated recordings.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--italy", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--plots", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        validate()
    elif not args.plots:
        if args.italy or args.data:
            assert args.italy and args.data
            extract_sizes(args.italy, args.data)
        evaluate()
    if not args.check:
        graphs()
