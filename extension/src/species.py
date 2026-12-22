"""Seven-species sensitivity analysis on the original prepared WAVs.

Run from the repository root. Repeated folds generate paired predictions for the
same files. Their valence counts are matched within every fold and repetition.
"""

import argparse
import hashlib
import io
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from matplotlib import pyplot as plt
from scipy.io import wavfile
from scipy.stats import binomtest
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path("analysis").resolve()))
from acoustics import analyze  # noqa: E402

TABLES = Path("extension/tables")
FIGURES = Path("extension/figures")
BASE = 91387
REPS = 5
BOOT = 10000
MODELS = ["Logistic", "ExtraTrees"]
PARAMS = [
    "active_s",
    "amp_iqr_db",
    "amp_change_db",
    "zcr",
    "centroid_hz",
    "rolloff85_hz",
    "entropy",
    "flatness",
    *[f"mfcc{i:02}" for i in range(1, 7)],
]
SPLITS = ["train_raw", "test_raw", "pig_family_heldout"]


def put(name, rows):
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / f"species_{name}.csv", index=False, float_format="%.12g")
    return df


def audit():
    d = pd.read_csv("results/Ungulate_manifest.csv", dtype={"animal_id": str})
    assert d.file.is_unique and len(d) == 3181 and d.species.nunique() == 7
    assert d.groupby("sha256").species.nunique().max() == 1
    d["repeated"] = d.duplicated("sha256", keep=False)
    d["unmatched"] = d.metadata_status.ne("matched_data_s1_group")
    near = pd.read_csv("results/UK_near_duplicates.csv").query("contained_flag==1")
    d["near_goat"] = d.file.isin(set(near.file_a) | set(near.file_b))
    d["kept"] = ~(d.repeated | d.unmatched | d.near_goat)
    assert d.kept.sum() == 2592 and d.near_goat.sum() == 4
    assert d.loc[d.kept, "sha256"].is_unique and d.loc[d.kept, "animal_id"].notna().all()
    rows = []
    for species, q in d.groupby("species"):
        hashes = q.groupby("sha256")
        unique = hashes.nunique()
        hold = q[q.split == "test_raw"]
        k = q[q.kept]
        rows.append(
            dict(
                species=species,
                files=len(q),
                ids=q.animal_id.nunique(),
                distinct_hashes=len(hashes),
                repeated_files=q.repeated.sum(),
                repeated_hashes=(hashes.size() > 1).sum(),
                cross_id_hashes=unique.animal_id.gt(1).sum(),
                cross_split_hashes=unique.split.gt(1).sum(),
                cross_valence_hashes=unique.valence.gt(1).sum(),
                test_raw=len(hold),
                test_raw_matches=hold.sha256.isin(q[q.split == "train_raw"].sha256).sum()
                if len(hold)
                else np.nan,
                unmatched=q.unmatched.sum(),
                near_goat=q.near_goat.sum(),
                kept=len(k),
                kept_ids=k.animal_id.nunique(),
                positive=k.valence.eq("Positive").sum(),
                negative=k.valence.eq("Negative").sum(),
            )
        )
    a = put("audit", rows)
    assert (a.cross_split_hashes.sum(), a.cross_valence_hashes.sum()) == (94, 11)
    return d, a


def features(data, d):
    source = d.set_index("file")
    rows = []
    seen = set()
    for split in SPLITS:
        stream = pq.ParquetFile(data / f"{split}.parquet")
        for batch in stream.iter_batches(batch_size=32, use_threads=False):
            for row in batch.to_pylist():
                name = row["audio_filename"]
                wav = row["audio"]["bytes"]
                meta = source.loc[name]
                assert name not in seen and split == meta.split
                assert hashlib.sha256(wav).hexdigest() == row["audio_sha256"] == meta.sha256
                assert (
                    row["species"],
                    str(row["animal_id"]),
                    row["context_code"],
                    row["valence"],
                    row["metadata_join_status"],
                ) == (
                    meta.species,
                    meta.animal_id,
                    meta.context,
                    meta.valence,
                    meta.metadata_status,
                )
                seen.add(name)
                sr, y = wavfile.read(io.BytesIO(wav))
                assert y.ndim == 1 and y.dtype == np.int16 and sr == meta.source_rate
                ac = analyze(y.astype(float) / 32768, sr)
                rows.append({"file": name, **{col: ac[col] for col in PARAMS}})
        print("Verified", split, "| cumulative extracted files", len(rows), flush=True)
    assert len(seen) == len(d)
    x = d[["file", "species", "animal_id", "valence", "kept"]].merge(
        pd.DataFrame(rows), on="file", validate="one_to_one"
    )
    assert len(x) == len(d) and np.isfinite(x[PARAMS]).all().all()
    goat = x[x.species == "Goat"].set_index("file")
    old = pd.read_csv("results/UK_calls.csv").set_index("file")
    np.testing.assert_allclose(goat[PARAMS], old.loc[goat.index, PARAMS], atol=1e-9)
    put("features", x)
    # Use exactly the published precision for all subsequent modelling.
    return pd.read_csv(TABLES / "species_features.csv", dtype={"animal_id": str})


def model(kind, seed, transfer=False):
    cw = None if transfer else "balanced"
    if kind == "Logistic":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1.0, max_iter=2000, class_weight=cw, random_state=seed),
        )
    assert kind == "ExtraTrees"
    return ExtraTreesClassifier(
        n_estimators=80,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight=cw,
        random_state=seed,
        n_jobs=1,
    )


def paired_folds(y, ids, seed):
    # Keep the first feasible allocation of complete IDs. Do not select by score.
    for attempt in range(200):
        id_folds = np.full(len(y), -1)
        for k, (_, ix) in enumerate(
            StratifiedGroupKFold(5, shuffle=True, random_state=seed + attempt).split(y, y, ids)
        ):
            id_folds[ix] = k
        assert (id_folds >= 0).all()
        if all(np.unique(y[id_folds == k]).size == 2 for k in range(5)):
            break
    else:
        raise ValueError("No feasible held-ID split")
    rng = np.random.default_rng(seed + 15001)
    file_folds = id_folds.copy()
    for v in [0, 1]:
        file_folds[y == v] = rng.permutation(id_folds[y == v])
        assert np.array_equal(np.bincount(file_folds[y == v]), np.bincount(id_folds[y == v]))
    return file_folds, id_folds


def oof(x, y, ids, folds, name, seed, require_separation):
    prob = np.full(len(y), np.nan)
    shared = np.zeros(len(y), bool)
    for k in range(5):
        test = folds == k
        shared[test] = np.isin(ids[test], ids[~test])
        clf = model(name, seed + k).fit(x[~test], y[~test])
        prob[test] = clf.predict_proba(x[test])[:, 1]
    assert np.isfinite(prob).all() and (not require_separation or not shared.any())
    return prob, shared


def f1_draws(y, probs, inv, draws):
    # Aggregate confusion counts by caller. Each bootstrap draw uses the
    # same animal multiplicities across repetitions, protocols and models.
    scores = []
    for p in probs:
        cm = np.bincount(
            inv * 4 + 2 * y + (p > 0.5).astype(int), minlength=4 * draws.shape[1]
        ).reshape(-1, 4)
        tn, fp, fn, tp = (draws @ cm).T
        with np.errstate(invalid="ignore", divide="ignore"):
            scores.append(tp / (2 * tp + fp + fn) + tn / (2 * tn + fp + fn))
    return np.mean(scores, axis=0)


def cluster_draws(y, inv, rng):
    n = inv.max() + 1
    counts = np.stack([np.bincount(inv[y == label], minlength=n) for label in (0, 1)], axis=1)
    # Both labels are required in a draw for binary macro F1.
    valid = []
    total = 0
    while total < BOOT:
        draws = rng.multinomial(n, np.full(n, 1 / n), size=BOOT)
        draws = draws[((draws @ counts) > 0).all(axis=1)]
        valid.append(draws)
        total += len(draws)
    return np.vstack(valid)[:BOOT]


def evaluate(x):
    scores = []
    identities = []
    transfer_scores = []
    pred = []
    transfer_pred = []
    distribution = {m: [] for m in MODELS}
    repetitions = []
    for j, (species, q) in enumerate(x.groupby("species")):
        print("Evaluating", species, flush=True)
        base = BASE + j * 1000
        X = q[PARAMS].to_numpy()
        y = q.valence.eq("Positive").astype(int).to_numpy()
        ids = q.animal_id.to_numpy()
        _, inv = np.unique(ids, return_inverse=True)
        draws = cluster_draws(y, inv, np.random.default_rng(base))
        training = x[x.species != species]
        tr_x = training[PARAMS].to_numpy()
        tr_y = training.valence.eq("Positive").astype(int).to_numpy()
        # Each species-valence cell has equal total training weight.
        w = 1 / training.groupby(["species", "valence"]).file.transform("size").to_numpy()
        w /= w.mean()
        assert training.species.nunique() == 6 and len(set(q.file) & set(training.file)) == 0
        for kind in MODELS:
            file_probs, id_probs, shares = [], [], []
            for r in range(REPS):
                seed = base + r * 100
                ff, gf = paired_folds(y, ids, seed)
                pf, sh = oof(X, y, ids, ff, kind, seed, False)
                pg, _ = oof(X, y, ids, gf, kind, seed, True)
                file_probs.append(pf)
                id_probs.append(pg)
                shares.append(sh.mean())
                pred.append(
                    pd.DataFrame(
                        dict(
                            species=species,
                            model=kind,
                            rep=r + 1,
                            file=q.file,
                            y=y,
                            file_fold=ff + 1,
                            id_fold=gf + 1,
                            shared_id_file=sh.astype(int),
                            file_p=pf,
                            id_p=pg,
                        )
                    )
                )
                for proto, p in [("file", pf), ("id", pg)]:
                    repetitions.append(
                        dict(
                            species=species,
                            model=kind,
                            rep=r + 1,
                            protocol=proto,
                            f1=f1_score(y, p > 0.5, average="macro"),
                            ba=recall_score(y, p > 0.5, average="macro"),
                            auroc=roc_auc_score(y, p),
                            accuracy=accuracy_score(y, p > 0.5),
                        )
                    )
            values = np.vstack([np.ones((1, draws.shape[1]), int), draws])
            fs = f1_draws(y, file_probs, inv, values)
            gs = f1_draws(y, id_probs, inv, values)
            diff = fs - gs
            low, high = np.quantile(diff[1:], [0.025, 0.975])
            distribution[kind].append(diff[1:])
            scores.append(
                dict(
                    species=species,
                    model=kind,
                    files=len(q),
                    ids=len(np.unique(ids)),
                    file_f1=fs[0],
                    id_f1=gs[0],
                    gap=diff[0],
                    low=low,
                    high=high,
                    share_exposed_id=np.mean(shares),
                )
            )
            cv = model(kind, base, transfer=True)
            if kind == "Logistic":
                cv.fit(
                    tr_x, tr_y, standardscaler__sample_weight=w, logisticregression__sample_weight=w
                )
            else:
                cv.fit(tr_x, tr_y, sample_weight=w)
            p = cv.predict_proba(X)[:, 1]
            transfer_pred.append(
                pd.DataFrame(dict(species=species, model=kind, file=q.file, y=y, p=p))
            )
            transfer_f1 = f1_draws(y, [p], inv, values)
            tlo, thi = np.quantile(transfer_f1[1:], [0.025, 0.975])
            transfer_scores.append(
                dict(
                    species=species,
                    model=kind,
                    files=len(q),
                    train=len(training),
                    held_f1=transfer_f1[0],
                    low=tlo,
                    high=thi,
                    auroc=roc_auc_score(y, p),
                    ba=recall_score(y, p > 0.5, average="macro"),
                    within_id_f1=gs[0],
                    majority_f1=f1_score(y, np.full(len(y), int(y.mean() > 0.5)), average="macro"),
                )
            )
            # Closed-set caller identification only. Every ID needs three file records.
            eligible = q.groupby("animal_id").file.transform("size").to_numpy() >= 3
            xs = X[eligible]
            _, ys = np.unique(ids[eligible], return_inverse=True)
            id_recall = []
            for r in range(REPS):
                fold = StratifiedKFold(n_splits=3, shuffle=True, random_state=base + r)
                o = np.full(len(ys), -1)
                for k, (tr, te) in enumerate(fold.split(xs, ys)):
                    o[te] = model(kind, base + 3 * r + k).fit(xs[tr], ys[tr]).predict(xs[te])
                assert o.min() >= 0
                id_recall.append(recall_score(ys, o, average="macro"))
            identities.append(
                dict(
                    species=species,
                    model=kind,
                    eligible=len(ys),
                    ids=ys.max() + 1,
                    balanced_accuracy=np.mean(id_recall),
                    uniform=1 / (ys.max() + 1),
                )
            )
    put("predictions", pd.concat(pred, ignore_index=True))
    put("transfer_predictions", pd.concat(transfer_pred, ignore_index=True))
    per = put("by_repeat", repetitions)
    put("identity", identities)
    transfer = put("transfer", transfer_scores)
    scores = put("scores", scores)
    for col in ["file", "id"]:
        expected = per[per.protocol == col].groupby(["species", "model"]).f1.mean()
        np.testing.assert_allclose(
            scores.set_index(["species", "model"])[col + "_f1"].sort_index(), expected
        )
    summary = []
    for kind in MODELS:
        q = scores[scores.model == kind]
        n = len(q)
        assert n == 7
        rng = np.random.default_rng(BASE)
        # Descriptive two-level resampling. Shared studies and overlapping model
        # fits limit interpretation beyond these seven species.
        ri = rng.integers(0, n, size=(BOOT, n))
        rj = rng.integers(0, BOOT, size=(BOOT, n))
        est = np.array(distribution[kind])[ri, rj].mean(axis=1)
        low, high = np.quantile(est, [0.025, 0.975])
        gap = q.gap.mean()
        omit = (q.gap.sum() - q.gap) / (n - 1)
        summary.append(
            dict(
                model=kind,
                species=n,
                file_f1=q.file_f1.mean(),
                id_f1=q.id_f1.mean(),
                gap=gap,
                low=low,
                high=high,
                n_positive=(q.gap > 0).sum(),
                omit_min=omit.min(),
                omit_max=omit.max(),
                transfer_f1=transfer[transfer.model == kind].held_f1.mean(),
            )
        )
    raw_p = [binomtest(t["n_positive"], t["species"]).pvalue for t in summary]
    for i, row in enumerate(summary):
        row["sign_p"] = raw_p[i]
        row["holm2"] = min(1.0, max(2 * min(raw_p), raw_p[i]))
    return scores, transfer, put("summary", summary)


def cattle(d, x):
    """Control removals preserve training multiplicity and exact context counts."""
    c = d[d.species == "Cow/cattle"].merge(x[["file"] + PARAMS], on="file", validate="one_to_one")
    train = c[c.split == "train_raw"].reset_index(drop=True)
    test = c[c.split == "test_raw"].reset_index(drop=True)
    exact = train.sha256.isin(test.sha256)
    exposed = test.sha256.isin(train.sha256).to_numpy()
    assert not set(train.animal_id) & set(test.animal_id)
    assert (len(train), len(test), exact.sum(), exposed.sum()) == (982, 272, 138, 109)
    assert (
        c.groupby("sha256").valence.nunique().max() == 1
        and test.loc[exposed, "valence"].eq("Negative").all()
    )
    assert not train[exact].valence.eq("Positive").any()
    # The original test has within-test repeats. Repeat scoring after keeping
    # each distinct WAV hash once, using its unique valence as the target.
    unique = ~test.sha256.duplicated().to_numpy()
    a = train.groupby("sha256").agg(
        n=("file", "size"),
        positive=("valence", lambda s: s.iloc[0] == "Positive"),
        physical=("context", lambda s: (s == "PhysicalSeparation").sum()),
    )
    contaminated = a.loc[a.index.isin(test.sha256)]
    candidates = a[~a.index.isin(test.sha256) & ~a.positive]
    hist = contaminated.n.value_counts().sort_index()
    assert len(contaminated) == 92 and len(test[unique]) == 248
    affected = train.loc[exact, "context"].value_counts().sort_index()
    y = test.valence.eq("Positive").to_numpy().astype(int)
    X = train[PARAMS].to_numpy()
    target = train.valence.eq("Positive").to_numpy().astype(int)
    z = test[PARAMS].to_numpy()
    benchmark = []
    control_logs = []

    def metrics(drop, kind, seed):
        prob = model(kind, seed).fit(X[~drop], target[~drop]).predict_proba(z)[:, 1]
        result = {}
        for label, ix in [("test", np.ones(len(y), bool)), ("distinct", unique)]:
            result[f"{label}_f1"] = f1_score(y[ix], prob[ix] > 0.5, average="macro")
            result[f"{label}_ba"] = recall_score(y[ix], prob[ix] > 0.5, average="macro")
            result[f"{label}_auroc"] = roc_auc_score(y[ix], prob[ix])
        result["exposed_recall_negative"] = np.mean(prob[exposed] <= 0.5)
        result["unexposed_f1"] = f1_score(y[~exposed], prob[~exposed] > 0.5, average="macro")
        return result

    for r in range(50):
        seed = BASE + 8000 + r
        rng = np.random.default_rng(seed)
        groups = []
        for size, count in hist.items():
            if size > 1:
                groups.extend(
                    rng.choice(candidates.index[candidates.n == size], size=count, replace=False)
                )
        n_physical = contaminated.physical.sum() - candidates.loc[groups, "physical"].sum()
        for flag, count in [(1, n_physical), (0, hist[1] - n_physical)]:
            pool = candidates.index[candidates.n.eq(1) & candidates.physical.eq(flag)]
            groups.extend(rng.choice(pool, size=count, replace=False))
        control = train.sha256.isin(groups)
        assert not (control & exact).any() and control.sum() == exact.sum()
        assert train.loc[control, "context"].value_counts().sort_index().equals(affected)
        assert candidates.loc[groups, "n"].value_counts().sort_index().equals(hist)
        control_logs.append(
            dict(
                rep=r + 1,
                seed=seed,
                removed_train_indices=" ".join(map(str, np.flatnonzero(control))),
            )
        )
        for kind in MODELS:
            scores = {}
            for arm, drop in [
                ("all", np.zeros(len(train), bool)),
                ("purged", exact.to_numpy()),
                ("control", control.to_numpy()),
            ]:
                scores[arm] = metrics(drop, kind, seed)
            scores["gap"] = {
                k: scores["control"][k] - scores["purged"][k] for k in scores["control"]
            }
            for arm, entries in scores.items():
                benchmark.append(dict(rep=r + 1, seed=seed, model=kind, arm=arm, **entries))
    put("cattle_controls", control_logs)
    tab = put("cattle_runs", benchmark)
    summary = []
    for (kind, arm), q in tab.groupby(["model", "arm"]):
        for metric in tab.columns[4:]:
            summary.append(
                dict(
                    model=kind,
                    arm=arm,
                    metric=metric,
                    mean=q[metric].mean(),
                    q025=q[metric].quantile(0.025),
                    q975=q[metric].quantile(0.975),
                )
            )
    return put("cattle_summary", summary)


def validate(x):
    """Recompute metrics and split checks directly from retained predictions."""
    p = pd.read_csv(TABLES / "species_predictions.csv")
    assert len(p) == 2 * REPS * len(x) and not p.duplicated(["file", "rep", "model"]).any()
    assert (p.groupby(["file", "rep"])[["file_fold", "id_fold"]].nunique() == 1).all().all()
    z = p.merge(
        x[["file", "species", "animal_id", "valence"]],
        on=["file", "species"],
        validate="many_to_one",
    )
    assert len(z) == len(p) and z.valence.eq("Positive").eq(z.y).all()
    assert z.groupby(["species", "model", "rep", "animal_id"]).id_fold.nunique().max() == 1
    rows = []
    for (species, kind, rep), q in z.groupby(["species", "model", "rep"]):
        np.testing.assert_array_equal(pd.crosstab(q.y, q.file_fold), pd.crosstab(q.y, q.id_fold))
        w = 1 / q.groupby("animal_id").file.transform("size")
        rows.append(
            dict(
                species=species,
                model=kind,
                rep=rep,
                file_f1=f1_score(q.y, q.file_p > 0.5, average="macro", sample_weight=w),
                id_f1=f1_score(q.y, q.id_p > 0.5, average="macro", sample_weight=w),
            )
        )
    v = pd.DataFrame(rows).groupby(["species", "model"])[["file_f1", "id_f1"]].mean().reset_index()
    v["gap"] = v.file_f1 - v.id_f1
    put("equal_id", v)
    print("Paired split, test label counts and ID separation verified", flush=True)


INK, SUB, GRID = "#102C45", "#405D72", "#D5E1E8"
TEAL, BLUE, ORANGE = "#027669", "#315BA6", "#B84920"
COLORS = [BLUE, TEAL]
NAMES = {
    "Cow/cattle": "Cattle",
    "Przewalski's horse": "Przewalski’s horse",
    "Horse": "Domestic horse",
}
ORDER = ["Goat", "Sheep", "Cow/cattle", "Wild boar", "Pig", "Horse", "Przewalski's horse"]


def canvas(title, deck, height=5.2):
    fig = plt.figure(figsize=(11, height), facecolor="white")
    fig.text(0.026, 0.971, title, size=14.8, weight="bold", va="top", color=INK)
    fig.text(0.026, 0.913, deck, size=10.1, va="top", color=SUB)
    return fig


def save(fig, name, note):
    fig.text(0.026, 0.027, note, va="bottom", color=SUB, size=9.2)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"{name}.{ext}", facecolor="white", dpi=205)
    plt.close(fig)


def label(ax, x, y, s, ha="right", color=INK, bold=False, size=10):
    ax.text(
        x,
        y,
        s,
        transform=ax.get_yaxis_transform(),
        ha=ha,
        va="center",
        fontsize=size,
        color=color,
        weight="bold" if bold else "normal",
        clip_on=False,
    )


def base(ax, rows):
    ax.set_axisbelow(True)
    ax.set_yticks([])
    ax.set_ylim(-0.55, rows - 0.45)
    ax.grid(axis="x", color=GRID, lw=0.75)
    ax.tick_params(axis="x", labelsize=9.2, length=0, pad=4, colors=SUB)
    for name, spine in ax.spines.items():
        if name != "bottom":
            spine.set_visible(False)
        else:
            spine.set_color(GRID)


def gap_graph(scores, summary):
    f = canvas(
        "How much does the score change for unfamiliar animals?",
        "Positive differences favour random file splits. Both protocols have the same numbers of positive and negative files per fold.",
        5.75,
    )
    ax = f.add_axes([0.216, 0.165, 0.53, 0.608])
    base(ax, 8)
    ax.set_xlim(-8, 22)
    ax.set_xticks([-5, 0, 5, 10, 15, 20])
    ax.set_xlabel(
        "Macro F1 difference in percentage points, file split minus held-out IDs",
        labelpad=6,
        color=SUB,
    )
    ax.axvline(0, color=ORANGE, lw=1.0)
    ax.axhspan(-0.50, 0.50, color="#EFF6F8", zorder=0)
    for m, (kind, color) in enumerate(zip(MODELS, COLORS)):
        col = 1.19 + 0.225 * m
        label(ax, col, 8.02, kind, color=color, bold=True, size=9.6)
        for i, name in enumerate(ORDER + ["Mean"]):
            row = (
                summary[summary.model == kind].iloc[0]
                if name == "Mean"
                else scores[(scores.model == kind) & (scores.species == name)].iloc[0]
            )
            y = 7 - i
            if m == 0:
                label(
                    ax,
                    -0.035,
                    y,
                    NAMES.get(name, name) if name != "Mean" else "Equal-species mean",
                    bold=name in ["Goat", "Mean"],
                )
            a = y + 0.135 - 0.27 * m
            ax.plot([100 * row.low, 100 * row.high], [a, a], color=color, lw=1.55)
            ax.scatter(
                [100 * row.gap],
                [a],
                color=color,
                s=40,
                marker=["o", "D"][m],
                edgecolor="white",
                linewidth=0.7,
                label=kind if not i else None,
                zorder=3,
            )
            label(
                ax,
                col,
                y,
                f"{row.gap * 100:+.2f}".replace("-", "−"),
                color=color,
                bold=name in ["Goat", "Mean"],
            )
    ax.legend(
        frameon=False,
        ncol=2,
        bbox_to_anchor=(-0.37, 1.129),
        loc="upper left",
        handletextpad=0.25,
        columnspacing=1.6,
    )
    save(
        f,
        "31_species_gaps",
        "Bars show 95% bootstrap limits over IDs for fixed predictions. The final row resamples species and IDs. Models are not refitted.",
    )


def model_graph(scores, identities):
    f = canvas(
        "Valence prediction and individual identification",
        "Left panels compare valence scores. The right panel tests known caller IDs with at least three files per animal.",
        5.25,
    )
    for i, (xpos, title) in enumerate(
        [(0.198, "Logistic regression"), (0.462, "ExtraTrees"), (0.739, "Known caller ID")]
    ):
        ax = f.add_axes([xpos, 0.19, 0.222, 0.545])
        base(ax, 7)
        ax.set_title(title, fontsize=10.8, color=INK, pad=11, weight="bold")
        ax.set_xlim(0, 100) if i == 2 else ax.set_xlim(44, 92)
        ax.set_xticks([0, 25, 50, 75, 100] if i == 2 else [50, 60, 70, 80, 90])
        ax.set_xlabel("Balanced accuracy (%)" if i == 2 else "Macro F1 (%)", labelpad=6, color=SUB)
        for j, name in enumerate(ORDER):
            y = 6 - j
            if i == 0:
                label(ax, -0.065, y, NAMES.get(name, name), bold=name == "Goat")
            if i < 2:
                row = scores[(scores.species == name) & (scores.model == MODELS[i])].iloc[0]
                first, second = 100 * row.file_f1, 100 * row.id_f1
                ax.plot([first, second], [y, y], lw=1.7, color="#A4BACC")
                ax.scatter(
                    first,
                    y,
                    s=40,
                    color=BLUE,
                    marker="o",
                    zorder=3,
                    label="File split" if not j else None,
                )
                ax.scatter(
                    second,
                    y,
                    s=40,
                    color=TEAL,
                    marker="D",
                    zorder=3,
                    label="Held-out IDs" if not j else None,
                )
            else:
                q = identities[identities.species == name].set_index("model")
                for k, m in enumerate(MODELS):
                    ax.scatter(
                        q.loc[m, "balanced_accuracy"] * 100,
                        y + 0.10 - 0.20 * k,
                        s=35,
                        color=COLORS[k],
                        marker=["o", "D"][k],
                        label=m if not j else None,
                    )
                ax.scatter(
                    q.uniform.iloc[0] * 100,
                    y,
                    marker="|",
                    color=ORANGE,
                    lw=1.8,
                    s=110,
                    label="Chance" if not j else None,
                )
        if i == 0:
            ax.legend(
                frameon=False,
                ncol=2,
                bbox_to_anchor=(-0.78, 1.25),
                loc="upper left",
                handletextpad=0.24,
                columnspacing=1.3,
            )
        if i == 2:
            ax.legend(
                frameon=False,
                ncol=3,
                bbox_to_anchor=(1.075, 1.25),
                loc="upper right",
                handletextpad=0.24,
                columnspacing=1.1,
            )
    save(
        f,
        "32_species_models",
        "Macro F1 averages both valence classes. Caller accuracy averages recall across eligible IDs. Context and recording cues may help identify callers.",
    )


def repeats_graph(audit, cattle_results):
    f = canvas(
        "Identical WAVs can cross an animal-disjoint partition",
        "The prepared cattle split has no shared IDs, yet 109 of 272 test WAVs exactly match training files.",
        5.9,
    )
    ax = f.add_axes([0.198, 0.347, 0.32, 0.422])
    base(ax, 7)
    ax.set_xlim(0, 45)
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_xlabel("Files belonging to repeated hashes (%)", color=SUB, labelpad=5)
    labels = [("Rows", 1.28), ("IDs¹", 1.54), ("Valence¹", 1.875), ("Matched test files", 2.427)]
    label(ax, 0.0, 7.06, "All source partitions combined", ha="left", size=9.7, bold=True)
    for title, x in labels:
        label(ax, x, 7.06, title, size=9.3, bold=True, color=SUB)
    for i, row in enumerate(audit.sort_values("repeated_files", ascending=False).itertuples()):
        y = 6 - i
        label(ax, -0.047, y, NAMES.get(row.species, row.species), bold=row.species == "Cow/cattle")
        percent = 100 * row.repeated_files / row.files
        ax.barh(y, percent, height=0.56, color=TEAL)
        if percent == 0:
            ax.scatter(0, y, color=TEAL, s=15, zorder=3, clip_on=False)
        texts = [
            f"{row.repeated_files}/{row.files}",
            str(row.cross_id_hashes),
            str(row.cross_valence_hashes),
            f"{int(row.test_raw_matches)}/{row.test_raw}" if row.test_raw else "No test split",
        ]
        for (title, x), s in zip(labels, texts):
            label(ax, x, y, s, size=9.5, bold=row.species == "Cow/cattle")
    f.text(0.027, 0.225, "Cattle holdout", size=10.3, weight="bold", color=INK)
    f.text(
        0.22,
        0.225,
        "Mean macro F1 across 50 matched removals of 138 negative training files",
        size=9.8,
        color=SUB,
    )
    for j, (kind, col) in enumerate(zip(MODELS, COLORS)):
        y = 0.165 - 0.049 * j
        t = cattle_results[
            (cattle_results.metric == "test_f1") & (cattle_results.model == kind)
        ].set_index("arm")["mean"]
        f.text(0.027, y, kind, size=10.1, weight="bold", color=col)
        f.text(0.220, y, f"Control   {t.control:.2%}", size=10, color=INK)
        f.text(0.465, y, f"Matched WAVs removed   {t.purged:.2%}", size=10, color=INK)
        f.text(
            0.80,
            y,
            f"Gap   {100 * t.gap:+.2f} pp".replace("-", "−"),
            size=10.1,
            weight="bold",
            color=col,
        )
    save(
        f,
        "33_species_repeats",
        "¹ Counts of hashes attached to multiple IDs or valences. Matched test files compare test_raw with train_raw only. No test split means unavailable.",
    )


def transfer_graph(t):
    f = canvas(
        "How well do valence models transfer across species?",
        "For each target, train on all six other species. Compare against the within-species score for unfamiliar animals.",
        5.3,
    )
    for i, (kind, color) in enumerate(zip(MODELS, [TEAL, TEAL])):
        ax = f.add_axes([0.2 + 0.4 * i, 0.184, 0.352, 0.547])
        base(ax, 7)
        ax.set_xlim(20, 90)
        ax.set_xticks(np.arange(20, 91, 10))
        ax.set_xlabel("Macro F1 (%)", color=SUB, labelpad=6)
        ax.set_title(
            "Logistic regression" if not i else kind, pad=9, color=INK, weight="bold", fontsize=10.8
        )
        for j, name in enumerate(ORDER):
            rr = t[(t.species == name) & (t.model == kind)].iloc[0]
            y = 6 - j
            if not i:
                label(ax, -0.038, y, NAMES.get(name, name), bold=name == "Goat")
            ax.plot([rr.low * 100, rr.high * 100], [y, y], color=color, lw=1.5)
            ax.scatter(
                100 * rr.held_f1,
                y,
                marker="o",
                s=48,
                color=color,
                edgecolor="white",
                lw=0.5,
                zorder=3,
                label="Species held out" if not j else None,
            )
            ax.scatter(
                100 * rr.within_id_f1,
                y,
                marker="D",
                s=43,
                facecolor="white",
                edgecolor=INK,
                lw=1.1,
                zorder=3,
                label="IDs held out" if not j else None,
            )
            ax.scatter(
                100 * rr.majority_f1,
                y,
                marker="|",
                s=116,
                color=ORANGE,
                lw=1.7,
                zorder=4,
                label="Always negative" if not j else None,
            )
        if not i:
            ax.legend(
                loc="upper left",
                ncol=3,
                bbox_to_anchor=(-0.49, 1.25),
                frameon=False,
                handletextpad=0.38,
                columnspacing=1.3,
            )
    save(
        f,
        "34_species_transfer",
        "Intervals resample held-out IDs. Training gives equal total weight to each species and valence. The behavioural contexts vary across species.",
    )


def plots():
    def get(name):
        return pd.read_csv(TABLES / f"species_{name}.csv")

    mpl.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "pdf.fonttype": 42}
    )
    gap_graph(get("scores"), get("summary"))
    model_graph(get("scores"), get("identity"))
    repeats_graph(get("audit"), get("cattle_summary"))
    transfer_graph(get("transfer"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data"),
        help="Directory containing the three prepared Parquet inputs",
    )
    parser.add_argument(
        "--from-features",
        action="store_true",
        help="Fit using the released feature table with no audio download",
    )
    parser.add_argument(
        "--plots-only", action="store_true", help="Render figures from existing tables"
    )
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without Python optimization to preserve integrity checks.")
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    if not args.plots_only:
        d, _ = audit()
        if args.from_features:
            x = pd.read_csv(TABLES / "species_features.csv", dtype={"animal_id": str})
        else:
            x = features(args.data, d)
        pd.testing.assert_frame_equal(
            x[["file", "animal_id", "species", "valence", "kept"]],
            d[["file", "animal_id", "species", "valence", "kept"]],
        )
        assert np.isfinite(x[PARAMS]).all().all()
        strict = x[x.kept].reset_index(drop=True)
        evaluate(strict)
        validate(strict)
        cattle(d, x)
    plots()


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
