"""Deterministic posterior integration for the animal-cell Gaussian hierarchy."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import logsumexp, ndtr
from scipy.stats import binomtest

T = Path("advanced/tables")
T.mkdir(exist_ok=True, parents=True)
OUTCOMES = ["active_s", "centroid_hz", "amp_iqr_db", "entropy"]


def raw():
    f = (
        pd.read_csv("extension/tables/species_features.csv", dtype={"animal_id": str})
        .query("kept")
        .copy()
    )
    assert len(f) == 2592 and (f[["active_s", "centroid_hz"]] > 0).all(axis=None)
    f[["active_s", "centroid_hz"]] = np.log2(f[["active_s", "centroid_hz"]])
    x = f.groupby(["species", "animal_id", "valence"])[OUTCOMES].mean()
    x["count"] = f.groupby(["species", "animal_id", "valence"]).size()
    assert len(x) == 271 and x["count"].sum() == 2592
    return x.reset_index()


def cells(x, col):
    table = x.pivot(index=["species", "animal_id"], columns="valence", values=col)
    n = table.notna().sum(axis=1)
    val = table.mean(axis=1)
    d = table.Positive - table.Negative
    b = (
        table.Positive.notna().astype(float) - table.Negative.notna().astype(float)
    ) / 2
    z = pd.DataFrame(dict(size=n, mid=val, change=d, between=b)).reset_index()
    return z


def mixture(mu, sd, w):
    w = w.ravel() / w.sum()
    mu = mu.ravel()
    sd = sd.ravel()

    def cdf(x):
        return w @ ndtr((x - mu) / sd)

    def quantile(p):
        return brentq(lambda x: cdf(x) - p, np.min(mu - 11 * sd), np.max(mu + 11 * sd))

    return dict(
        mean=w @ mu, lo=quantile(0.025), hi=quantile(0.975), positive=w @ ndtr(mu / sd)
    )


def integrate(x, col, prior=0.5, dense=False, hold=None):
    """Use separate pair means and differences. Integrate fixed effects analytically."""
    data = x[x.species != hold]
    center = data[col].mean()
    scale = data[col].std()
    z = cells(data, col)
    z.mid = (z.mid - center) / scale
    z.change /= scale
    # Midpoint quadrature for species intercepts, animal intercepts and species slopes.
    # Log residual grid carries the Jacobian. Constants common to all cells cancel.
    m, r = (64, 98) if dense else (36, 62)
    sdmax = max(2.8, prior * 5)
    a = sdmax * ((np.arange(m) + 0.5) / m) ** 2
    lp = -0.5 * (a / prior) ** 2 + 0.5 * np.log(a)
    noise = np.exp(np.linspace(np.log(0.035), np.log(3.0), r))
    S = noise[:, None, None] ** 2
    A = a[None, :, None] ** 2
    I = a[None, None, :] ** 2
    # Mean likelihood conditional on residual, animal and species intercept SD.
    L0 = 0.0
    xx = xy = yy = xb = bb = by = 0.0
    # Paired differences depend only on residual SD and species slope SD.
    V = 2 * noise[:, None] ** 2
    H = a[None, :] ** 2
    L1 = prec = info = 0.0
    summaries = []
    for sp, g in z.groupby("species"):
        # Weighted sufficient statistics for the intercept and between columns.
        w0 = w1 = w2 = wy = wy2 = wyb = 0.0
        for (n, b), k in g.groupby(["size", "between"]):
            v = A + S / n
            w0 += len(k) / v
            w1 += len(k) * b / v
            w2 += len(k) * b * b / v
            wy += k.mid.sum() / v
            wy2 += (k.mid @ k.mid) / v
            wyb += k.mid.sum() * b / v
            L0 = L0 - 0.5 * len(k) * np.log(v)
        q = 1 + I * w0
        L0 = L0 - 0.5 * np.log(q)
        xx = xx + w0 / q
        xy = xy + wy / q
        xb = xb + w1 / q
        yy = yy + wy2 - I * wy**2 / q
        bb = bb + w2 - I * w1**2 / q
        by = by + wyb - I * w1 * wy / q
        d = g.change.dropna().to_numpy()
        assert len(d) > 0
        n = len(d)
        avg = d.mean()
        summaries.append((sp, n, avg))
        B = V / n + H
        L1 = L1 - 0.5 * (
            (n - 1) * np.log(V) + np.log(B) + np.sum((d - avg) ** 2) / V + avg**2 / B
        )
        prec = prec + 1 / B
        info = info + avg / B
    xx = xx + 0.25
    bb = bb + 0.25
    det = xx * bb - xb**2
    mean_b = (xx * by - xb * xy) / det
    sd_b = np.sqrt(xx / det)
    L0 = L0 - 0.5 * (np.log(det) + yy - xy * (bb * xy - xb * by) / det - by * mean_b)
    L0 = L0 + lp[None, :, None] + lp[None, None, :]
    var = 1 / (prec + 0.25)
    mean = info * var
    L1 = L1 + 0.5 * (np.log(var) + info * mean) + lp[None, :]
    # Cross-check two posterior coordinates against the unsimplified cell-level model.
    if prior == 0.5 and hold is None and not dense and len(x) == 271:
        y = (data[col].to_numpy() - center) / scale
        ids = pd.MultiIndex.from_frame(data[["species", "animal_id"]]).factorize()[0]
        group = data.species.to_numpy()
        caller = (ids[:, None] == ids[None, :]).astype(float)
        sp = (group[:, None] == group[None, :]).astype(float)
        v = data.valence.eq("Positive").to_numpy(float) - 0.5
        b0 = (caller @ v) / caller.sum(1)
        centered = v - b0
        M = np.column_stack((np.ones(len(v)), b0, centered))
        for e, g, j, k in [(29, 10, 16, 12), (41, 20, 22, 19)]:
            cov = (
                noise[e] ** 2 * np.eye(len(y))
                + a[g] ** 2 * caller
                + a[j] ** 2 * sp
                + a[k] ** 2 * sp * np.outer(centered, centered)
            )
            tmp = M.T @ np.linalg.inv(cov)
            post = np.linalg.inv(0.25 * np.eye(3) + tmp @ M)
            check = post @ tmp @ y
            assert np.allclose(
                check[1:], [mean_b[e, g, j], mean[e, k]], atol=1e-9, rtol=0
            )
            assert np.allclose(
                np.diag(post)[1:], [sd_b[e, g, j] ** 2, var[e, k]], atol=1e-9, rtol=0
            )
    rho = -(noise**2) / 2 + np.log(noise)
    w1 = L1 + rho[:, None] + logsumexp(L0, axis=(1, 2))[:, None]
    w0 = L0 + rho[:, None, None] + logsumexp(L1, axis=1)[:, None, None]
    assert np.isclose(logsumexp(w1), logsumexp(w0))
    W = np.exp(w1 - logsumexp(w1))
    U = np.exp(w0 - logsumexp(w0))
    assert np.allclose(W.sum(1), U.sum((1, 2)))
    if hold:
        dd = cells(x[x.species == hold], col).change.dropna().to_numpy()
        obs = dd.mean()
        vv = (var + H + V / len(dd)) * scale**2
        m0 = mean * scale
        pred = mixture(m0, np.sqrt(vv), W)
        lpobs = logsumexp(
            w1 - logsumexp(w1) - 0.5 * (np.log(2 * np.pi * vv) + (obs - m0) ** 2 / vv)
        )
        return dict(
            measure=col,
            held=hold,
            animals=len(dd),
            observed=obs,
            predicted=pred["mean"],
            predict_lo=pred["lo"],
            predict_hi=pred["hi"],
            covered=int(pred["lo"] <= obs <= pred["hi"]),
            error=abs(obs - pred["mean"]),
            null_error=abs(obs),
            log_density=lpobs,
        )
    ans = mixture(mean * scale, np.sqrt(var) * scale, W)
    freq = np.max(
        [W[0].sum(), W[-1].sum(), W[:, -1].sum(), U[:, -1, :].sum(), U[:, :, -1].sum()]
    )
    ans.update(
        measure=col,
        paired=z.change.count(),
        animals=len(z),
        scale=scale,
        prior=prior,
        edge_mass=freq,
        animal_sd=np.sum(U * np.sqrt(A)) * scale,
        species_sd=np.sum(U * np.sqrt(I)) * scale,
        residual_sd=np.sum(U * np.sqrt(S)) * scale,
        slope_sd=np.sum(W * np.sqrt(H)) * scale,
        icc_animal=np.sum(U * A / (A + S + I)),
        icc_species=np.sum(U * I / (A + S + I)),
    )
    if z.between.abs().sum() > 0:
        ans.update(
            {
                "between_" + k: v
                for k, v in mixture(mean_b * scale, sd_b * scale, U).items()
            }
        )
    species = []
    for sp, n, d in summaries:
        shrink = H / (H + V / n)
        mm = shrink * d + (1 - shrink) * mean
        vv = (1 - shrink) ** 2 * var + shrink * (V / n)
        species.append(
            dict(
                measure=col,
                species=sp,
                paired=n,
                raw=d * scale,
                **mixture(mm * scale, np.sqrt(vv) * scale, W),
            )
        )
    return ans, species


def pitch():
    q = pd.read_csv("results/UK_calls.csv").merge(
        pd.read_csv("extension/tables/species_features.csv").query(
            "kept and species=='Goat'"
        )[["file", "valence"]],
        on="file",
        validate="1:1",
    )
    assert len(q) == 357
    out = []
    for cohort, v in [
        ("Both", q.dropna(subset=["f0_hz", "praat_hz"])),
        ("Strict", q[q.pitch_agree_qc.eq(1)]),
    ]:
        for col in ["f0_hz", "praat_hz"]:
            b = (
                v.assign(st=12 * np.log2(v[col]))
                .groupby(["animal_id", "valence"])
                .st.mean()
                .unstack()
                .dropna()
            )
            d = b.Positive - b.Negative
            t = binomtest(int((d > 0).sum()), int((d != 0).sum()))
            out.append(
                dict(
                    cohort=cohort,
                    measure=col,
                    paired=len(d),
                    increase=(d > 0).sum(),
                    mean_semitones=d.mean(),
                    median_semitones=d.median(),
                    sign_p=t.pvalue,
                )
            )
    o = pd.DataFrame(out)
    order = o.sign_p.sort_values().index
    o.loc[order, "holm4"] = np.maximum.accumulate(
        o.sign_p[order].to_numpy() * np.arange(4, 0, -1)
    ).clip(max=1)
    return o


def run(check):
    x = raw()
    ids = x.groupby(["species", "animal_id"])["count"].transform("min")
    eligible = (x.groupby(["species", "animal_id"]).valence.transform("size") == 2) & (
        ids >= 3
    )
    out = []
    spe = []
    held = []
    for col in OUTCOMES:
        for spec, data, prior in [
            ("base", x, 0.5),
            ("narrow", x, 0.25),
            ("wide", x, 1.0),
            ("omit99030", x[~((x.animal_id == "99030") & (x.species == "Goat"))], 0.5),
            ("three", x[eligible], 0.5),
            ("fine_grid", x, 0.5),
        ]:
            a, v = integrate(data, col, prior, spec == "fine_grid")
            out.append(dict(design=spec, **a))
            if spec == "base":
                spe.extend(v)
        for s in sorted(x.species.unique()):
            held.append(integrate(x, col, hold=s))
    b = pd.DataFrame(out)
    delta = (
        b[b.design == "fine_grid"][["mean", "lo", "hi"]].to_numpy()
        - b[b.design == "base"][["mean", "lo", "hi"]].to_numpy()
    )
    err = np.abs(delta) / b[b.design == "base"].scale.to_numpy()[:, None]
    print("Maximum quadrature change (SD)", np.max(err), "edge", b.edge_mass.max())
    assert err.max() < 0.01 and b.edge_mass.max() < 0.002
    h = pd.DataFrame(held)
    z = (
        h.groupby("measure")
        .agg(
            mae=("error", "mean"),
            zero_mae=("null_error", "mean"),
            coverage=("covered", "sum"),
        )
        .reset_index()
    )
    for key, df in [
        ("cells", x),
        ("posterior", b),
        ("species", pd.DataFrame(spe)),
        ("held", h),
        ("prediction", z),
        ("pitch", pitch()),
    ]:
        f = T / ("hierarchy_" + key + ".csv")
        if not check:
            df.to_csv(f, index=False, float_format="%.12g")
        pd.testing.assert_frame_equal(
            df,
            pd.read_csv(f, dtype={"animal_id": str}),
            check_dtype=False,
            rtol=1e-8,
            atol=1e-9,
        )
    print(b[b.design == "base"].round(4).T.to_string())
    print(z.round(4))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    run(ap.parse_args().check)
