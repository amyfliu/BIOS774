"""cluster.py — unsupervised structure discovery: graph clustering + how trustworthy the clusters are.

  python tools/cluster.py --data D --out O/<label> --inputs rna:log1p_hvg2000_pca50 --resolutions 0.4,0.8,1.2
  python tools/cluster.py --data D --out O/<label> --embedding O/clip_mlp_d32 --resolutions 0.8

Clusters ALL samples (no labels are used to form clusters). Method: symmetric
15-NN cosine graph + Leiden (igraph + leidenalg) at each resolution; falls back
to k-means (k = number of classes of the primary label) if leidenalg is missing.
The 2-D map is UMAP (umap-learn), PCA if umap-learn is missing.

For every resolution, writes to O/<label>/cluster_metrics.json:
  n_clusters, smallest cluster size
  agreement with every label column: ARI, NMI (labels as a yardstick only)
  silhouette (cosine, 5,000-sample subsample)
  stability: re-cluster three random 80% subsamples; ARI with the full
             clustering on the shared samples (mean, min). < 0.7 = fragile
  technical drive: for each numeric obs covariate, eta^2 (share of its variance
             explained by cluster membership) and clusters whose median covariate
             is > 1.5 SD from the overall median ("covariate-driven" candidates)
  composition: per cluster size, majority label, purity, and the second label
Also writes clusters.csv (sample_id + one column per resolution), and
cluster.png (2-D UMAP coloured by cluster at --plot-resolution, by the primary
label, and by the covariate with the largest eta^2). --plot-resolution defaults
to the middle resolution given.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Dataset, rounded, save_json, set_seed  # noqa: E402
from inputs import describe, load_blocks  # noqa: E402

RNG = np.random.default_rng(0)


_GRAPH = {}


def knn_graph(X):
    """Symmetric 15-NN graph (cosine), as an igraph Graph; cached per matrix."""
    import igraph as ig
    from sklearn.neighbors import NearestNeighbors

    key = (X.shape, float(X[:5].sum()))
    if key not in _GRAPH:
        nbr = NearestNeighbors(n_neighbors=16, metric="cosine").fit(X).kneighbors(X, return_distance=False)[:, 1:]
        src = np.repeat(np.arange(len(X)), nbr.shape[1])
        e = np.unique(np.sort(np.stack([src, nbr.ravel()], 1), 1), axis=0)
        _GRAPH.clear()
        _GRAPH[key] = ig.Graph(n=len(X), edges=e.tolist())
    return _GRAPH[key]


def leiden(X, res, seed=0):
    import leidenalg

    g = knn_graph(X)
    p = leidenalg.find_partition(g, leidenalg.RBConfigurationVertexPartition, resolution_parameter=res,
                                 seed=seed, n_iterations=2)
    lab = np.array(p.membership)
    o = np.argsort(-np.bincount(lab))  # relabel by size: 0 = largest
    return np.argsort(o)[lab], None


def kmeans(X, k, seed=0):
    from sklearn.cluster import KMeans

    return KMeans(n_clusters=k, n_init=5, random_state=seed).fit_predict(X), None


def eta2(y, g):
    ok = np.isfinite(y)
    y, g = y[ok], g[ok]
    tot = ((y - y.mean()) ** 2).sum()
    if tot == 0:
        return 0.0
    between = sum(((g == c).sum()) * (y[g == c].mean() - y.mean()) ** 2 for c in np.unique(g))
    return float(between / tot)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True, help="O/<label> (features are read from its parent O/features)")
    ap.add_argument("--inputs", default=None)
    ap.add_argument("--embedding", default=None)
    ap.add_argument("--resolutions", default="0.5,1.0")
    ap.add_argument("--plot-resolution", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    set_seed(a.seed)

    from sklearn.metrics import adjusted_rand_score as ari, normalized_mutual_info_score as nmi, silhouette_score

    ds = Dataset(a.data)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tr = ds.idx("train")
    X, names = load_blocks(out.parent, a.inputs, a.embedding, tr)
    try:
        import igraph  # noqa: F401
        import leidenalg  # noqa: F401
        method = "leiden"
    except ImportError:
        method = "kmeans"
    ress = [float(r) for r in a.resolutions.split(",")]
    k0 = len(np.unique(ds.obs[ds.primary_label])) if ds.primary_label else 8
    skip = {ds.meta.get("id_column", "sample_id"), ds.meta.get("split_column", "split")}
    lab_cols = set(ds.label_columns) | {f"{c}_conf" for c in ds.label_columns}
    covs = {c: ds.obs[c].astype(float).values for c in ds.obs.columns
            if c not in skip and c not in lab_cols and ds.obs[c].dtype.kind in "if"}
    for m, info in ds.modalities.items():
        if info["kind"] == "text":
            covs[f"{m}_length_words"] = np.array([len(t.split()) for t in ds.texts(m)], dtype=float)

    results, table, adata = {}, {"sample_id": ds.ids}, None
    sil_idx = RNG.choice(len(X), min(5000, len(X)), replace=False)
    for r in ress:
        if method == "leiden":
            g, A = leiden(X, r, a.seed)
            if adata is None:
                adata = A
        else:
            g, _ = kmeans(X, k0, a.seed)
        table[f"res_{r}"] = g
        m = {"n_clusters": int(len(np.unique(g))), "smallest_cluster": int(np.bincount(g).min())}
        for col in ds.label_columns:
            y = ds.obs[col].astype(str).values
            m[f"ari_{col}"], m[f"nmi_{col}"] = float(ari(y, g)), float(nmi(y, g))
        m["silhouette"] = float(silhouette_score(X[sil_idx], g[sil_idx], metric="cosine")) \
            if len(np.unique(g[sil_idx])) > 1 else None
        stab = []
        for s in range(3):
            sub = np.sort(RNG.choice(len(X), int(0.8 * len(X)), replace=False))
            gs = leiden(X[sub], r, a.seed + s + 1)[0] if method == "leiden" else kmeans(X[sub], k0, s + 1)[0]
            stab.append(ari(g[sub], gs))
        m["stability_ari_mean"], m["stability_ari_min"] = float(np.mean(stab)), float(np.min(stab))
        tech = {}
        for c, y in covs.items():
            e = eta2(y, g)
            med, sd = np.nanmedian(y), np.nanstd(y)
            dev = [int(cl) for cl in np.unique(g)
                   if sd > 0 and abs(np.nanmedian(y[g == cl]) - med) > 1.5 * sd]
            tech[c] = {"eta2": e, "clusters_far_from_median": dev}
        m["technical"] = tech
        comp = []
        y = ds.obs[ds.primary_label].astype(str).values if ds.primary_label else None
        for cl in np.unique(g):
            row = {"cluster": int(cl), "size": int((g == cl).sum())}
            if y is not None:
                vals, cnt = np.unique(y[g == cl], return_counts=True)
                o = np.argsort(cnt)[::-1]
                row.update(majority=str(vals[o[0]]), purity=float(cnt[o[0]] / cnt.sum()),
                           second=str(vals[o[1]]) if len(o) > 1 else None)
            comp.append(row)
        m["composition"] = comp
        results[str(r)] = m
        print(f"res {r}: {m['n_clusters']} clusters, ARI({ds.primary_label}) "
              f"{m.get(f'ari_{ds.primary_label}', float('nan')):.3f}, stability {m['stability_ari_mean']:.2f}, "
              f"silhouette {m['silhouette']}")

    import pandas as pd

    pd.DataFrame(table).to_csv(out / "clusters.csv", index=False)
    pr = a.plot_resolution if a.plot_resolution is not None else ress[len(ress) // 2]
    save_json(rounded({"inputs": names, "description": describe(a.inputs, a.embedding), "method": method,
                       "resolutions": results, "plot_resolution": pr}), out / "cluster_metrics.json")
    plot(X, table[f"res_{pr}"], ds, covs, results[str(pr)], adata, out, pr)
    print(f"wrote {out}/cluster_metrics.json, clusters.csv, cluster.png")


def embed2d(X, adata):
    try:
        import umap

        return umap.UMAP(n_neighbors=15, min_dist=0.3, metric="cosine", random_state=0).fit_transform(X), "UMAP"
    except ImportError:
        from sklearn.decomposition import PCA

        return PCA(n_components=2, random_state=0).fit_transform(X), "PCA"


def plot(X, g, ds, covs, m, adata, out, r):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    E, kind = embed2d(X, adata)
    np.save(out / "umap.npy", E.astype(np.float32))
    top = max(m["technical"], key=lambda c: m["technical"][c]["eta2"]) if m["technical"] else None
    n = 3 if top else 2
    fig, ax = plt.subplots(1, n, figsize=(6 * n, 5.2))
    cm = plt.get_cmap("tab20")
    for cl in np.unique(g):
        s = g == cl
        ax[0].scatter(E[s, 0], E[s, 1], s=2, color=cm(cl % 20), rasterized=True)
        ax[0].text(np.median(E[s, 0]), np.median(E[s, 1]), str(cl), fontsize=8, weight="bold")
    ax[0].set_title(f"Clusters (resolution {r}, n={len(np.unique(g))})")
    if ds.primary_label:
        y = ds.obs[ds.primary_label].astype(str).values
        for i, v in enumerate(np.unique(y)):
            s = y == v
            ax[1].scatter(E[s, 0], E[s, 1], s=2, color=cm(i % 20), label=v, rasterized=True)
        ax[1].legend(markerscale=4, fontsize=6, loc="best", frameon=False)
        ax[1].set_title(f"Reference label: {ds.primary_label}")
    if top:
        v = covs[top]
        sc_ = ax[2].scatter(E[:, 0], E[:, 1], s=2, c=v, cmap="viridis", rasterized=True,
                            vmin=np.nanpercentile(v, 2), vmax=np.nanpercentile(v, 98))
        plt.colorbar(sc_, ax=ax[2], fraction=0.04)
        ax[2].set_title(f"{top} (eta² across clusters {m['technical'][top]['eta2']:.2f})")
    for x in ax:
        x.set_xticks([]), x.set_yticks([])
        x.set_xlabel(f"{kind} 1"), x.set_ylabel(f"{kind} 2")
    fig.tight_layout()
    fig.savefig(out / "cluster.png", dpi=130)


if __name__ == "__main__":
    main()
