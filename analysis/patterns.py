"""Exploratory structure of real goat calls. Run from the repository root.

    python analysis/patterns.py --dataset UK --directory results

The only input is <directory>/<dataset>_calls.csv. Use dataset UK for the
OpenFARM goat subset. Other datasets use call-level analysis only. PCA and
UMAP are refit separately, so their axes cannot be compared across archives.
No synthetic observations, interpolation of missing features or call labels
enter the embedding. Distances reflect the chosen acoustic feature panel.
"""

# Set thread counts before importing numerical libraries.
# ruff: noqa: E402
import os

for key in ("NUMBA_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import trustworthiness
from sklearn.preprocessing import StandardScaler

PANEL = [
    "active_s",
    "amp_iqr_db",
    "amp_change_db",
    "zcr",
    "centroid_hz",
    "rolloff85_hz",
    "entropy",
    "flatness",
] + [f"mfcc{i:02d}" for i in range(1, 7)]
DESCRIPTORS = (
    PANEL
    + [
        "clip_s",
        "support_s",
        "edge_zero_frac",
        "active_frac",
        "rms_dbfs",
        "active_dbfs",
        "floor_gap_db",
        "voiced_frac",
        "f0_hz",
        "praat_hz",
        "f0_iqr_hz",
        "f0_span_st",
        "f0_change_st",
        "hnr_db",
        "periodicity",
    ]
    + [f"mfcc{i:02d}" for i in range(7, 14)]
)
CONDITIONS = ["ShortIsolation", "FoodFrustration", "FoodAnticipation"]
UMAP_SETTINGS = dict(
    n_neighbors=15,
    min_dist=0.1,
    n_components=2,
    metric="euclidean",
    n_jobs=1,
    init="spectral",
    random_state=42,
    n_epochs=500,
)


def embed(df):
    """Z-score each complete case within a dataset, fit two descriptive maps.

    Caller and condition never enter either fit. We omit pitch, because
    unreliable pitch tracking can be associated with the recording context.
    The first six non-energy cepstral coefficients summarize broad shape.
    No clip-level test of visual separation: callers contribute unevenly.
    """
    import umap

    values = df[PANEL].replace([np.inf, -np.inf], np.nan).dropna()
    if len(values) < 32 or (values.std() == 0).any():
        raise ValueError("Too few complete calls or a constant embedding variable")
    scaler = StandardScaler()
    x = scaler.fit_transform(values.to_numpy())
    pca = PCA(n_components=2, svd_solver="full")
    axes = pca.fit_transform(x)
    coords = umap.UMAP(**UMAP_SETTINGS).fit_transform(x)
    if not (np.isfinite(axes).all() and np.isfinite(coords).all()):
        raise ValueError("Nonfinite embedding")
    ids = df.loc[values.index, ["file", "animal_id", "context"]].copy()
    ids.insert(0, "row_index", values.index)
    ids[["PC1", "PC2", "UMAP1", "UMAP2"]] = np.column_stack([axes, coords])
    info = dict(
        n_calls=len(df),
        n_embedded=len(ids),
        incomplete_excluded=len(df) - len(ids),
        features=PANEL,
        z_means=scaler.mean_.tolist(),
        z_sd=scaler.scale_.tolist(),
        pca_variance_pct=(pca.explained_variance_ratio_ * 100).tolist(),
        pca_axes=pca.components_.tolist(),
        umap_settings=UMAP_SETTINGS,
        pca_trustworthiness_k15=float(trustworthiness(x, axes, n_neighbors=15)),
        umap_trustworthiness_k15=float(trustworthiness(x, coords, n_neighbors=15)),
        embedding_unit="One point per complete recording, standardized within dataset.",
        caution="Maps and correlations are descriptive. Many calls share a caller. "
        "UMAP geometry does not establish biological clusters or predictive accuracy.",
        versions={
            k: version(k)
            for k in [
                "numpy",
                "pandas",
                "scipy",
                "scikit-learn",
                "umap-learn",
                "pynndescent",
                "numba",
                "llvmlite",
            ]
        },
    )
    return ids, info


def correlations(d, scope="calls"):
    """Pairwise-complete Spearman estimates and denominators, no IID p-values."""
    variables = [col for col in DESCRIPTORS if col in d]
    x = d[variables].replace([np.inf, -np.inf], np.nan)
    ranks = x.corr(method="spearman", min_periods=3)
    valid = x.notna().astype(int)
    counts = valid.T @ valid
    return pd.DataFrame(
        dict(
            feature_x=np.repeat(variables, len(variables)),
            feature_y=np.tile(variables, len(variables)),
            scope=scope,
            n=counts.to_numpy().ravel(),
            rho=ranks.to_numpy().ravel(),
        )
    )


def matched_cells(df):
    """One median per caller and condition. Retain IDs with all three conditions."""
    variables = [c for c in DESCRIPTORS if c in df]
    d = df.loc[df.context.isin(CONDITIONS)].dropna(subset=["animal_id"]).copy()
    d["animal_id"] = d["animal_id"].astype(str)
    d = d.groupby(["animal_id", "context"], observed=True)[variables].median()
    valid = d.groupby(level=0).size()
    return d.loc[d.index.get_level_values(0).isin(valid[valid == 3].index)]


def variance(cells):
    """Descriptive sums of squares on a balanced caller x context grid.

    This is an orthogonal decomposition of the observed cell medians. Caller
    and context terms have g-1 and 2 df. The residual has 2(g-1) df and
    conflates interactions, within-cell variability and sampling error.
    Percentages describe this panel only. They are not ICC estimates.
    """
    rows = []
    for col in cells:
        table = cells[col].unstack("context").reindex(columns=CONDITIONS).dropna()
        for label in ("all", "without_99030"):
            use = table if label == "all" else table.drop("99030", errors="ignore")
            x = use.to_numpy(dtype=float)
            if len(x) < 2:
                continue
            y = x - x.mean()
            caller = y.mean(axis=1, keepdims=True)
            condition = y.mean(axis=0, keepdims=True)
            residual = y - caller - condition
            ss = np.array(
                [(caller**2).sum() * x.shape[1], (condition**2).sum() * len(x), (residual**2).sum()]
            )
            np.testing.assert_allclose(ss.sum(), (y**2).sum(), rtol=1e-9, atol=1e-12)
            shares = 100 * ss / ss.sum() if ss.sum() > 0 else np.full(3, np.nan)
            rows.append(
                dict(
                    feature=col,
                    subset=label,
                    n_goats=len(x),
                    n_cells=x.size,
                    caller_pct=shares[0],
                    context_pct=shares[1],
                    residual_pct=shares[2],
                    caller_ss=ss[0],
                    context_ss=ss[1],
                    residual_ss=ss[2],
                    df_caller=len(x) - 1,
                    df_context=2,
                    df_residual=2 * (len(x) - 1),
                )
            )
    return pd.DataFrame(rows)


def run(directory="results", dataset="UK"):
    base = Path(directory)
    df = pd.read_csv(base / f"{dataset}_calls.csv", dtype={"animal_id": str})
    if "animal_id" not in df:
        df["animal_id"] = pd.NA
    out, info = embed(df)
    out.to_csv(base / f"{dataset}_embedding.csv", index=False)
    stats = [correlations(df)]
    if dataset == "UK":
        cells = matched_cells(df)
        if cells.empty:
            raise ValueError("No three-condition panel. Verify the context codes.")
        stats.append(correlations(cells, "cell_medians"))
        variance(cells).to_csv(base / f"{dataset}_variance.csv", index=False)
        info.update(
            n_three_context_goats=len(cells) // 3,
            contexts=CONDITIONS,
            ss_method="Unweighted two-way additive decomposition of caller by context "
            "medians. Exclude an ID per feature if any cell median is missing.",
            ss_caution="Identity and context have different degrees of freedom. Residuals "
            "include interactions and sampling noise. No causal inference.",
        )
    pd.concat(stats, ignore_index=True).to_csv(base / f"{dataset}_correlations.csv", index=False)
    with (base / f"{dataset}_patterns.json").open("w") as stream:
        json.dump(info, stream, indent=2, allow_nan=False)
    print(dataset, info["n_embedded"], info["pca_variance_pct"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--directory", default="results")
    ap.add_argument("--dataset", default="UK")
    run(**vars(ap.parse_args()))
