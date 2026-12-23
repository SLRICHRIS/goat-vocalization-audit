"""Check every Phase 39b excerpt against the regenerated deletion tables.

This reads CSVs only. Run after jackknife.py to verify retained results without
reusing the methods that wrote the full tables. Counts and identifiers must
match exactly. Each decimal may differ by half a unit in its last printed place.
"""

from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

TABLES = Path(__file__).resolve().parents[1] / "tables"
KEY = ["task", "mode", "rule", "metric"]
PAIR = "Optimized minus GroupKFold"
TIE = 1e-12


def read(name):
    suffix = ".csv.gz" if name in {"fits", "held", "estimates"} else ".csv"
    return pd.read_csv(TABLES / f"39b_{name}{suffix}", float_precision="round_trip")


def compare(name, keys, rows):
    """Compare each cell by label and retain trailing zeros in the stated precision."""
    file = TABLES / f"39b_{name}_excerpt.csv"
    old = pd.read_csv(file, dtype=str, keep_default_na=False).set_index(keys, verify_integrity=True)
    new = pd.DataFrame(rows)
    new[keys] = new[keys].astype(str)
    new = new.set_index(keys, verify_integrity=True)
    if set(old.index) != set(new.index) or set(old.columns) != set(new.columns):
        raise ValueError(
            f"{file.name} differs in keys {set(old.index) ^ set(new.index)} "
            f"or fields {set(old.columns) ^ set(new.columns)}"
        )
    for index, row in old.iterrows():
        for field, printed in row.items():
            expected = Decimal(printed)
            value = Decimal(str(new.at[index, field]))
            places = expected.as_tuple().exponent
            tolerance = Decimal(1).scaleb(places) / 2 if places < 0 else Decimal(0)
            if not value.is_finite() or abs(value - expected) > tolerance:
                raise ValueError(
                    f"{file.name}, {index}, {field}: got {value}, "
                    f"expected {printed} within {tolerance}"
                )
    return len(old), old.size


def check_refits(estimates):
    """Recover Brier loss from individual held-out totals, then check fits and pairing."""
    work = read("work")
    fits = read("fits")
    held = read("held")
    groups = ["task", "draw", "mode", "rule"]
    held["loss"] = held.sum_loss / held[["tn", "fp", "fn", "tp"]].sum(axis=1)
    by_group = held.groupby(groups).loss.mean().sort_index()
    model = fits.loc[fits.status == "ok"].set_index(groups, verify_integrity=True)
    pd.testing.assert_series_equal(
        by_group, model.unit_brier.sort_index(), check_names=False, rtol=0, atol=TIE
    )
    wide = by_group.unstack("rule")
    wide[PAIR] = wide.Optimized - wide.GroupKFold
    keys = ["task", "draw", "mode"]
    brier = estimates.loc[estimates.metric == "brier"]
    observed = brier.pivot(index=keys, columns="rule", values="refit")
    pd.testing.assert_frame_equal(
        wide.sort_index(axis=1), observed.sort_index(axis=1), rtol=0, atol=TIE
    )
    for field in ["omitted_ids", "deleted"]:
        truth = work.set_index(["task", "draw"], verify_integrity=True)[field]
        actual = brier.set_index(["task", "draw"])[field]
        pd.testing.assert_series_equal(actual, truth.reindex(actual.index))


def main():
    estimates = read("estimates")
    check_refits(estimates)
    bias = read("bias").set_index(KEY + ["deleted"], verify_integrity=True)
    coverage = read("coverage").set_index(KEY + ["procedure", "variance"], verify_integrity=True)
    intervals = read("intervals")
    interval_key = KEY + ["procedure", "variance"]
    intervals = intervals.groupby(interval_key)
    gap_rows, rule_rows, coverage_rows = [], [], []
    selected = [PAIR, "GroupKFold", "Optimized", "Fixed logistic"]
    for key, panel in estimates[estimates.rule.isin(selected)].groupby(KEY):
        task, mode, rule, metric = key
        if metric != "brier" and rule != PAIR:
            continue
        target = panel.loc[panel.deleted == 0, "refit"].item()
        n = int(panel.N.unique().item())
        common = dict(zip(KEY, key), target=target)
        entry = dict(common, N=n)
        for d, label in [(1, "one"), (2, "two")]:
            scores = panel.loc[panel.deleted == d, "refit"]
            valid = scores.dropna()
            errors = valid - target
            stats = dict(
                feasible=len(valid),
                mean_error=errors.mean(),
                rmse=np.sqrt((errors**2).mean()),
                max_abs_error=errors.abs().max(),
            )
            summary = bias.loc[(*key, d)]
            for k, value in stats.items():
                np.testing.assert_allclose(summary[k], value, rtol=0, atol=TIE, err_msg=str(key))
            if rule == PAIR and metric == "brier":
                gap_rows.append(
                    dict(
                        entry,
                        **stats,
                        deleted=d,
                        attempts=len(scores),
                        mean_refit=valid.mean(),
                        negative=(valid < -TIE).sum(),
                        tie=(valid.abs() <= TIE).sum(),
                        positive=(valid > TIE).sum(),
                    )
                )
            elif rule != PAIR:
                entry.update({f"{label}_{k}": v for k, v in stats.items()})
        summary = dict(common, parents=n)
        for method in ["refit", "all_frozen"]:
            for variance in ["finite", "ordinary"]:
                idx = (*key, method, variance)
                rows = intervals.get_group(idx)
                issued = rows.loc[rows.issued == 1]
                hits = ((issued.lower <= target + TIE) & (issued.upper >= target - TIE)).sum()
                width = (issued.upper - issued.lower).mean()
                totals = coverage.loc[idx]
                np.testing.assert_allclose(
                    [len(rows), len(issued), hits, width],
                    [n, totals.issued, totals.covered, totals.mean_width],
                    rtol=0,
                    atol=TIE,
                    err_msg=str(idx),
                )
                if method == "refit" and variance == "finite":
                    summary["issued"] = len(issued)
                    entry.update(
                        finite_issued=len(issued), finite_hits=hits, finite_mean_width=width
                    )
                prefix = ("refit" if method == "refit" else "frozen") + "_" + variance
                summary[prefix + "_hits"] = hits
                summary[prefix + "_width"] = width
        if rule == PAIR:
            coverage_rows.append(summary)
        else:
            rule_rows.append(entry)

    uk = estimates.loc[
        (estimates.task == "UK paired")
        & (estimates.rule == PAIR)
        & (estimates.metric == "brier")
        & (estimates.deleted == 1)
    ]
    uk_rows = []
    for animal_id, group in uk.groupby("omitted_ids"):
        values = group.set_index("mode", verify_integrity=True)
        np.testing.assert_allclose(values.frozen, values.frozen.iloc[0], rtol=0, atol=TIE)
        uk_rows.append(dict(animal_id=animal_id, frozen=values.frozen.iloc[0], **values.refit))

    checks = [
        compare("gap", KEY + ["deleted"], gap_rows),
        compare("rules", KEY, rule_rows),
        compare("coverage", KEY, coverage_rows),
        compare("uk", ["animal_id"], uk_rows),
    ]
    count, cells = map(sum, zip(*checks))
    print(f"Phase 39b verified {len(checks)} excerpts, {count} keyed rows, {cells} numeric values.")


if __name__ == "__main__":
    main()
