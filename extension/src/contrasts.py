"""Conditional paired resampling on observed predictions, with tests at recording-group level."""

from functools import lru_cache

import numpy as np
import pandas as pd
from design import T, exclusions, labels, source

B = 10000


@lru_cache(maxsize=2)
def weights(n):
    rng = np.random.default_rng(76014)
    a = rng.multinomial(n, np.full(n, 1 / n), size=B).astype(np.float32)
    b = rng.integers(2, size=(B, n), dtype=np.int8).astype(np.float32)
    return a, b


def records(y, p, g):
    c = int(np.max(y) + 1)
    ca = np.zeros((g.max() + 1, c * 2), np.float32)
    np.add.at(ca, (g, y), 1)
    np.add.at(ca, (g, p), 1)
    np.add.at(ca, (g, p + c), 2 * (p == y))
    return ca


def score(ca):
    denom, num = np.split(ca, 2, axis=-1)
    return (num / np.maximum(denom, 1)).mean(axis=-1, dtype=np.float64)


def cluster(y, p, g):
    a = records(y, p, g)
    sims = score(weights(len(a))[0] @ a)
    return np.quantile(sims, [0.025, 0.975])


def contrast(y, left, right, g, swap=False):
    # Left contains matched-control predictions. Each column represents one refit.
    if left.ndim == 1:
        left = left[:, None]
    a = records(y, right, g)
    boot, exchange = weights(len(a))
    bu = boot @ a
    base = a.sum(axis=0)
    delta = []
    rand = []
    control = []
    for p in left.T:
        b = records(y, p, g)
        control.append(score(b.sum(0)))
        delta.append(score(boot @ b) - score(bu))
        if swap and len(rand) == 0:
            # Only one fixed comparator (first seed) is exchangeable with one target at a time.
            s = exchange @ (b - a)
            rand.append(score(b.sum(0) - s) - score(base + s))
    point = np.mean(control) - score(base)
    low, high = np.quantile(np.mean(delta, axis=0), [0.025, 0.975])
    return dict(
        gap=point,
        lo=low,
        hi=high,
        left_f1=np.mean(control),
        right_f1=score(base),
        between_refit_sd=np.std(control),
        repeats=len(control),
        groups=len(a),
        swap_comparator_gap=control[0] - score(base) if swap else np.nan,
        swap_p=(1 + np.sum(abs(rand[0]) >= abs(control[0] - score(base)) - 1e-10)) / (B + 1)
        if swap
        else np.nan,
    )


def adjust(out):
    p = out.swap_p.dropna().sort_values()
    out.loc[p.index, "holm"] = np.minimum(
        1, np.maximum.accumulate(p.to_numpy() * np.arange(len(p), 0, -1))
    )
    return out


def removal():
    d = source()
    masks = exclusions(d)
    test = np.flatnonzero(d.split == "testing")
    g = pd.factorize(d.group[test])[0]
    y = labels(d)[test]
    results = []
    detail = []
    des = pd.read_csv(T / "italy_design.csv").iloc[test]
    masks_test = {
        "all": np.ones(len(y), bool),
        "overlap": des.test_overlap.to_numpy(),
        "shared_only": (des.same_stem_as_train & ~des.test_overlap).to_numpy(),
        "unseen": ~des.same_stem_as_train.to_numpy(),
    }
    for name in ["Logistic", "Forest", "XGBoost"]:
        pred = pd.read_csv(T / f"italy_removal_{name}.csv")
        assert np.array_equal(pred.row, test) and np.array_equal(pred.truth, y)
        for k, mask in masks.items():
            for control in ["class", "block", "random"]:
                cols = [s for s in pred if s.startswith(k + "_" + control + "_")]
                if not cols:
                    continue
                x = pred[cols].to_numpy()
                z = pred[k].to_numpy()
                stats = contrast(
                    y, x, z, g, swap=control == "class" and k in ("direct_250", "source")
                )
                results.append(
                    dict(
                        model=name,
                        removal=k,
                        control=control,
                        train=3310 - mask.sum(),
                        original_f1=score(records(y, pred.original.to_numpy(), g).sum(0)),
                        **stats,
                    )
                )
                for k2, sub in masks_test.items():
                    detail.append(
                        dict(
                            model=name,
                            removal=k,
                            control=control,
                            subset=k2,
                            n=sub.sum(),
                            target_acc=(y[sub] == z[sub]).mean(),
                            matched_acc=(y[sub, None] == x[sub]).mean(),
                            original_acc=(pred.original[sub].to_numpy() == y[sub]).mean(),
                        )
                    )
        print(name, flush=True)
    out = adjust(pd.DataFrame(results))
    out.to_csv(T / "italy_removal_summary.csv", index=False)
    pd.DataFrame(detail).to_csv(T / "italy_removal_by_exposure.csv", index=False)
    print(out[out.swap_p.notna()].to_string(index=False))


if __name__ == "__main__":
    removal()
