"""Verify published Italian and UK model predictions without fitting models or loading audio.

Run from the repository root with Python, NumPy, pandas and scikit-learn.
The checks independently reconstruct the evaluation rows and point estimates.
For resampling outputs they check interval bounds and Holm adjustment only.
"""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "extension" / "tables"
RESULTS = ROOT / "results"
CLASSICAL = ("Majority", "Logistic", "SVM", "Forest", "XGBoost")
AUDIO = ("WaveCNN", "ResNet18", "YAMNet")
TASKS = ("context", "isolation")
DROP = ("identical", "direct_1000", "direct_500", "direct_250", "connected", "source")
KEY = ["study", "model", "task", "protocol", "seed"]


def table(name, keys):
    return pd.read_csv(TABLES / f"{name}.csv").set_index(keys, verify_integrity=True).sort_index()


def check(row, **expected):
    keys = list(expected)
    np.testing.assert_allclose(
        row[keys].to_numpy(float),
        list(expected.values()),
        rtol=2e-7,
        atol=5e-8,
        err_msg=f"{row.name} / {keys}",
    )


def make_folds(context):
    folds = np.full(len(context), -1)
    for j, (_, test) in enumerate(
        StratifiedKFold(5, shuffle=True, random_state=42).split(context, context)
    ):
        folds[test] = j
    return folds


def italy():
    """Recheck linked folds, overlap exposure and the six training masks from file-level records."""
    d = table("italy_design", "row")
    src = pd.read_csv(RESULTS / "IT_calls.csv")
    group = pd.read_csv(RESULTS / "IT_groups.csv").set_index("file").loc[src.file]
    assert len(d) == 4147 and d.index.equals(src.index)
    for key in ["file", "context", "split"]:
        assert d[key].equals(src[key])
    assert np.array_equal(d.group, group.linked_group)
    assert np.array_equal(d.linked, group.group_fold - 1)
    assert np.array_equal(d.random, make_folds(src.context))
    test = (d.split == "testing").to_numpy()
    assert test.sum() == 837 and np.array_equal(d.supplied, np.where(test, 0, -1))
    assert pd.crosstab(d.context, d.matched).equals(pd.crosstab(d.context, d.linked))
    edges = pd.read_csv(RESULTS / "IT_integrity_pairs.csv")
    assert len(edges) == 437 and edges.identical_run_s.min() >= 0.25
    idx = pd.Index(d.file)
    a, b = idx.get_indexer(edges.file_a), idx.get_indexer(edges.file_b)
    assert idx.is_unique and min(a.min(), b.min()) >= 0
    cross = test[a] != test[b]
    assert np.array_equal(cross, edges.cross_split)
    longest = np.zeros(len(d))
    for i, j, s in zip(a[cross], b[cross], edges.identical_run_s[cross]):
        longest[i] = max(longest[i], s)
        longest[j] = max(longest[j], s)
    np.testing.assert_allclose(d.longest_cross_s, longest)
    linked = test.copy()
    while True:
        before = linked.sum()
        hit = linked[a] | linked[b]
        linked[a[hit]] = True
        linked[b[hit]] = True
        if linked.sum() == before:
            break
    masks = [
        src.sha256.isin(src.sha256[test]),
        longest >= 1,
        longest >= 0.5,
        longest >= 0.25,
        linked,
        d.group.isin(d.group[test]),
    ]
    for label, mask in zip(DROP, masks, strict=True):
        np.testing.assert_array_equal(d[f"remove_{label}"], ~test & mask)
    assert np.array_equal(d.test_overlap, test & (longest >= 0.25))
    assert np.array_equal(d.exact_train_copy, test & src.sha256.isin(src.sha256[~test]))
    assert np.array_equal(
        d.same_stem_as_train, test & group.stem.isin(group.stem[~test]).to_numpy()
    )
    exp = table("italy_exposure", "protocol")
    assert len(exp) == 6
    for mode in ["supplied", "random", "exact", "excerpt", "linked", "matched"]:
        folds = d[mode].to_numpy()
        if mode != "supplied":
            assert set(folds) == set(range(5))
        across = folds[a] != folds[b]
        affected = np.unique(np.r_[a[across], b[across]])
        eval_rows = folds >= 0
        leakage = []
        for unit in [src.sha256, d.group]:
            shared = pd.crosstab(unit, folds).gt(0).sum(axis=1)
            leakage.append(unit[eval_rows].isin(shared[shared > 1].index).sum())
        check(
            exp.loc[mode],
            n=eval_rows.sum(),
            exact=leakage[0],
            excerpt=eval_rows[affected].sum(),
            group=leakage[1],
            pairs=across.sum(),
        )
        if mode in ("excerpt", "linked"):
            assert not across.any()
        if mode in ("exact", "excerpt", "linked"):
            assert leakage[0] == 0
        if mode == "linked":
            assert leakage[1] == 0
    return d


def uk():
    d = pd.read_csv(RESULTS / "UK_calls.csv")
    hits = pd.read_csv(RESULTS / "UK_near_duplicates.csv").query("contained_flag==1")
    d = d.loc[~d.file.isin(set(hits.file_a) | set(hits.file_b))].reset_index(drop=True)
    assert len(d) == 357 and d.animal_id.nunique() == 19
    d["supplied"] = np.where(d.split == "test_raw", 0, -1)
    d["group"] = d.animal_id
    d["caller"] = d.animal_id.rank(method="dense").astype(int) - 1
    d["random"] = make_folds(d.context)
    assert not set(d.group[d.supplied == 0]).intersection(d.group[d.supplied < 0])
    return d


def rates(y, z, k):
    matrix = np.bincount(y * k + z, minlength=k * k).reshape(k, k)
    hits = matrix.diagonal()
    actual = matrix.sum(1)
    called = matrix.sum(0)
    return (
        actual,
        hits / np.maximum(1, called),
        hits / np.maximum(1, actual),
        2 * hits / np.maximum(1, actual + called),
    )


def verify_series(d, frame, key, summary, by_label, by_fold):
    country, _, task, mode, _ = key
    keep = d[mode] >= 0
    if country == "UK" and task == "isolation":
        keep &= d.context != "FoodAnticipation"
    df = frame.sort_values("row")
    assert np.array_equal(df.row, d.index[keep]), key
    assert np.array_equal(df.fold, d.loc[keep, mode]), key
    labels = sorted(d.context.unique())
    y = (
        np.searchsorted(labels, d.context[keep])
        if task == "context"
        else d.context[keep].isin(["Social isolation", "ShortIsolation"]).to_numpy(int)
    )
    k = len(labels) if task == "context" else 2
    z = df.pred.to_numpy()
    p = df[[f"p{i}" for i in range(k)]].to_numpy()
    assert np.array_equal(y, df.truth) and np.isin(z, np.arange(k)).all(), key
    assert np.all((p >= 0) & (p <= 1)) and np.allclose(p.sum(1), 1, rtol=1e-6), key
    assert np.allclose(p.max(1), p[np.arange(len(z)), z], rtol=0, atol=1e-8), key
    n, precision, recall, f1 = rates(y, z, k)
    obs = np.eye(k)[y]
    auc = roc_auc_score(obs, p, average=None)
    ap = average_precision_score(obs, p, average=None)
    confidence = p.max(1)
    bins = np.minimum(9, (confidence * 10).astype(int))
    ece = np.abs(np.bincount(bins, weights=(z == y) - confidence)).sum() / len(y)
    check(
        summary.loc[key],
        n=len(y),
        groups=d.group[keep].nunique(),
        macro_f1=f1.mean(),
        accuracy=(y == z).mean(),
        precision=precision.mean(),
        balanced_accuracy=recall.mean(),
        mcc=matthews_corrcoef(y, z),
        macro_auroc=auc.mean(),
        macro_ap=ap.mean(),
        brier_sum=((obs - p) ** 2).sum() / len(y),
        ece_top10=ece,
    )
    for j in range(k):
        check(
            by_label.loc[(*key, j)],
            n=n[j],
            precision=precision[j],
            recall=recall[j],
            f1=f1[j],
            auc=auc[j],
            ap=ap[j],
        )
    for fold in df.fold.unique():
        sub = df.fold.to_numpy() == fold
        check(
            by_fold.loc[(*key, fold)],
            n=sub.sum(),
            accuracy=(y[sub] == z[sub]).mean(),
            macro_f1_fixed_labels=rates(y[sub], z[sub], k)[-1].mean(),
        )
    return k, df.fold.nunique()


def verify_intervals_and_holm(data):
    assert ((-1 <= data.lo) & (data.lo <= data.hi) & (data.hi <= 1)).all()
    raw = data.swap_p.dropna().sort_values()
    assert data.holm.notna().equals(data.swap_p.notna()) and raw.between(0, 1).all()
    expected = np.clip(np.maximum.accumulate(raw.to_numpy() * np.arange(len(raw), 0, -1)), 0, 1)
    np.testing.assert_allclose(data.holm.loc[raw.index], expected, rtol=1e-8)


def benchmarks(it, british):
    summary = table("scores_benchmark", KEY)
    by_label = table("scores_by_label", KEY + ["label"])
    by_fold = table("scores_folds", KEY + ["fold"])
    count = nlabels = nfolds = 0
    for study, d, models in [("IT", it, CLASSICAL + AUDIO), ("UK", british, AUDIO)]:
        for model in models:
            if model in CLASSICAL:
                file = f"italy_predictions_{model}.csv.gz"
                modes = ["supplied", "random", "exact", "excerpt", "linked", "matched"]
                seeds = [42]
            else:
                file = f"{study}_neural_{model}.csv.gz"
                modes = ["supplied", "random", "linked" if study == "IT" else "caller"]
                seeds = [42, 137]
            data = pd.read_csv(TABLES / file)
            panels = data.groupby(["task", "protocol", "seed"])
            assert (
                set(panels.groups) == set(product(TASKS, modes, seeds))
                and len(panels.obj) == panels.size().sum()
            )
            for subset, frame in panels:
                key = (study, model, *subset)
                nc, nf = verify_series(d, frame, key, summary, by_label, by_fold)
                count += 1
                nlabels += nc
                nfolds += nf
    assert (count, nlabels, nfolds) == (len(summary), len(by_label), len(by_fold))
    assert ((0 <= summary.low) & (summary.low <= summary.high) & (summary.high <= 1)).all()
    gaps = table("scores_gaps", KEY)
    verify_intervals_and_holm(gaps)
    refs = summary.query("seed==42 and protocol in ['random','matched']")
    assert set(gaps.index) == set(refs.index)
    for key, row in gaps.iterrows():
        study, model, task, _, seed = key
        assert row.strict == ("linked" if study == "IT" else "caller")
        left = summary.loc[key].macro_f1
        right = summary.loc[(study, model, task, row.strict, seed)].macro_f1
        check(
            row,
            gap=left - right,
            left_f1=left,
            right_f1=right,
            retention=right / left if left else np.nan,
            groups=summary.loc[key].groups,
        )
    print(
        f"Verified {count} series, {nlabels} label rows, {nfolds} fold rows and {len(gaps)} gaps."
    )


def deletions(d):
    """Use scikit-learn directly on each saved removal and control prediction column."""
    keys = ["model", "removal", "control"]
    summary = table("italy_removal_summary", keys)
    detail = table("italy_removal_by_exposure", keys + ["subset"])
    verify_intervals_and_holm(summary)
    test = d.loc[d.supplied == 0]
    y = np.searchsorted(sorted(d.context.unique()), test.context)
    subsets = {
        "all": np.ones(len(y), bool),
        "overlap": test.test_overlap.to_numpy(),
        "shared_only": (test.same_stem_as_train & ~test.test_overlap).to_numpy(),
        "unseen": ~test.same_stem_as_train.to_numpy(),
    }
    assert [mask.sum() for mask in subsets.values()] == [837, 158, 621, 58]
    assert len(summary) == 30 and len(detail) == 120
    total = 0
    for model in ("Logistic", "Forest", "XGBoost"):
        pred = pd.read_csv(TABLES / f"italy_removal_{model}.csv")
        assert np.array_equal(pred.row, test.index) and np.array_equal(pred.truth, y)
        assert np.isin(pred.drop(columns=["row"]).to_numpy(), np.arange(8)).all()
        original = pred.original.to_numpy()
        base = pd.read_csv(TABLES / f"italy_predictions_{model}.csv.gz")
        baseline = base.query("protocol=='supplied' and task=='context'").sort_values("row")
        assert np.array_equal(original, baseline.pred)
        for removal in DROP:
            target = pred[removal].to_numpy()
            controls = (
                ["class", "block", "random"] if removal in {"direct_250", "source"} else ["class"]
            )
            for control in controls:
                key = (model, removal, control)
                reps = 20 if model == "Logistic" else 5
                names = [f"{removal}_{control}_{i:02d}" for i in range(reps)]
                matrix = pred[names].to_numpy()
                control_f1 = [f1_score(y, z, average="macro") for z in matrix.T]
                targeted_f1 = f1_score(y, target, average="macro")
                check(
                    summary.loc[key],
                    original_f1=f1_score(y, original, average="macro"),
                    train=len(d) - len(test) - d[f"remove_{removal}"].sum(),
                    groups=test.group.nunique(),
                    repeats=reps,
                    between_refit_sd=np.std(control_f1),
                    left_f1=np.mean(control_f1),
                    right_f1=targeted_f1,
                    gap=np.mean(control_f1) - targeted_f1,
                )
                for name, mask in subsets.items():
                    check(
                        detail.loc[(*key, name)],
                        n=mask.sum(),
                        target_acc=(target[mask] == y[mask]).mean(),
                        matched_acc=(matrix[mask] == y[mask, None]).mean(),
                        original_acc=(original[mask] == y[mask]).mean(),
                    )
                total += reps
    print(f"Verified all 30 deletion comparisons, {total} control fits and 120 exposure rows.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable validation assertions.")
    italian = italy()
    deletions(italian)
    benchmarks(italian, uk())
