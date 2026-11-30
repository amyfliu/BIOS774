"""differential.py — what distinguishes each group: marker features per group (one-vs-rest).

  python tools/differential.py --data D --out O/<label> --modality rna --groups label
  python tools/differential.py --data D --out O/<label> --modality rna --groups O/<cluster run>/clusters.csv:res_0.8
  python tools/differential.py --data D --out O/<label> --modality text --groups label

--groups is a label column of obs.csv, or a clusters.csv written by cluster.py
plus the column to use. Groups smaller than --min-size are skipped.

counts modalities: counts normalised to 10,000 per sample + log1p; Wilcoxon
  rank-sum test of each group vs all other samples (scanpy rank_genes_groups;
  Benjamini-Hochberg adjusted p), features detected in < 1% of samples dropped.
  Reported per marker: log2 fold change, fraction of samples expressing it in /
  out of the group, adjusted p. Feature names come from the modality's feature
  table (a 'gene_name' / 'name' / 'nearest_genes' column if present).
text modalities: words (1-2 grams, in >= 5 texts) ranked by smoothed log-odds
  ratio of appearing in the group's texts vs all others, with the fraction of
  the group's texts containing it.

Writes O/<label>/markers.csv (all groups, top --top each), markers.md (top 5
per group, one row per group), markers.png (heatmap: mean z-scored value of the
top 3 markers of each group, across groups).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Dataset, rounded, save_json  # noqa: E402


def groups_from(ds: Dataset, spec: str) -> np.ndarray:
    if spec in ds.obs.columns:
        return ds.obs[spec].astype(str).values
    path, _, col = spec.rpartition(":")
    t = pd.read_csv(path)
    if not np.array_equal(t["sample_id"].astype(str).values, ds.ids):
        raise SystemExit("clusters.csv rows do not match obs.csv")
    return np.array([f"c{v}" for v in t[col].values])


def names_for(ds, mod):
    fe = ds.features(mod)
    for c in ("gene_name", "name", "nearest_genes"):
        if c in fe:
            if c == "nearest_genes":
                return (fe.iloc[:, 0].astype(str) + " (" + fe[c].astype(str) + ")").values
            return fe[c].astype(str).values
    return fe.iloc[:, 0].astype(str).values


def counts_markers(ds, mod, g, keep, top):
    import anndata as ad
    import scanpy as sc

    X = ds.counts(mod)[keep]
    det = np.asarray((X > 0).mean(0)).ravel()
    cols = np.flatnonzero(det >= 0.01)
    names = names_for(ds, mod)[cols]
    A = ad.AnnData(X=X[:, cols].astype(np.float32))
    A.var_names = pd.Index(names).astype(str)
    A.var_names_make_unique()
    A.obs["g"] = pd.Categorical(g[keep])
    sc.pp.normalize_total(A, target_sum=1e4)
    sc.pp.log1p(A)
    sc.tl.rank_genes_groups(A, "g", method="wilcoxon", pts=True, n_genes=top)
    rg = A.uns["rank_genes_groups"]
    rows = []
    for grp in A.obs["g"].cat.categories:
        pts = rg["pts"][grp] if "pts" in rg else None
        pts_r = rg["pts_rest"][grp] if "pts_rest" in rg else None
        for r in range(top):
            f = rg["names"][grp][r]
            rows.append({"group": grp, "rank": r + 1, "feature": f, "score": float(rg["scores"][grp][r]),
                         "log2fc": float(rg["logfoldchanges"][grp][r]), "padj": float(rg["pvals_adj"][grp][r]),
                         "frac_in": float(pts[f]) if pts is not None else None,
                         "frac_out": float(pts_r[f]) if pts_r is not None else None})
    return pd.DataFrame(rows), A


def text_markers(ds, mod, g, keep, top):
    from sklearn.feature_extraction.text import CountVectorizer

    texts = [ds.texts(mod)[i] for i in keep]
    vec = CountVectorizer(ngram_range=(1, 2), min_df=5, binary=True,
                          token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9\-]+\b", stop_words="english")
    M = vec.fit_transform(texts).tocsc()
    vocab = np.array(vec.get_feature_names_out())
    gg = g[keep]
    rows = []
    for grp in np.unique(gg):
        s = gg == grp
        a = np.asarray(M[s].sum(0)).ravel() + 0.5
        b = np.asarray(M[~s].sum(0)).ravel() + 0.5
        lo = np.log(a / (s.sum() - a + 1)) - np.log(b / ((~s).sum() - b + 1))
        o = np.argsort(lo)[::-1][:top]
        for r, j in enumerate(o):
            rows.append({"group": grp, "rank": r + 1, "feature": vocab[j], "score": float(lo[j]),
                         "frac_in": float((a[j] - 0.5) / s.sum()), "frac_out": float((b[j] - 0.5) / (~s).sum())})
    return pd.DataFrame(rows), None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--modality", required=True)
    ap.add_argument("--groups", required=True)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--min-size", type=int, default=10)
    a = ap.parse_args()

    ds = Dataset(a.data)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    g = groups_from(ds, a.groups)
    vals, cnt = np.unique(g, return_counts=True)
    ok = set(vals[cnt >= a.min_size])
    keep = np.flatnonzero(np.isin(g, list(ok)))
    kind = ds.kind(a.modality)
    if kind == "counts":
        df, A = counts_markers(ds, a.modality, g, keep, a.top)
    elif kind == "text":
        df, A = text_markers(ds, a.modality, g, keep, a.top)
    else:
        raise SystemExit("differential.py supports counts and text modalities")
    df.to_csv(out / "markers.csv", index=False)
    lines = ["| group | n | top markers |", "|---|---:|---|"]
    for grp in sorted(ok):
        t = df[df.group == grp].head(5)
        lines.append(f"| {grp} | {int((g == grp).sum())} | " + ", ".join(t.feature.astype(str)) + " |")
    (out / "markers.md").write_text("\n".join(lines) + "\n")
    skipped = {str(v): int(c) for v, c in zip(vals, cnt) if c < a.min_size}
    save_json(rounded({"modality": a.modality, "groups": a.groups, "n_groups": len(ok), "skipped_small_groups":
                       skipped, "method": "wilcoxon one-vs-rest (scanpy)" if kind == "counts" else
                       "smoothed log-odds of word presence"}), out / "markers.json")
    if A is not None:
        heat(A, df, out)
    print("\n".join(lines))
    print(f"wrote {out}/markers.csv, markers.md" + (", markers.png" if A is not None else ""))


def heat(A, df, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grps = list(A.obs["g"].cat.categories)
    feats = []
    for grp in grps:
        for f in df[df.group == grp].feature.head(3):
            if f not in feats:
                feats.append(f)
    X = A[:, feats].X
    X = X.toarray() if hasattr(X, "toarray") else X
    M = np.vstack([X[(A.obs["g"] == grp).values].mean(0) for grp in grps])
    Z = (M - M.mean(0)) / np.where(M.std(0) > 0, M.std(0), 1)
    fig, ax = plt.subplots(figsize=(max(8, 0.28 * len(feats) + 3), max(3.5, 0.35 * len(grps) + 1.5)))
    im = ax.imshow(Z, aspect="auto", cmap="RdBu_r", vmin=-2.5, vmax=2.5)
    ax.set_xticks(range(len(feats))), ax.set_xticklabels(feats, rotation=90, fontsize=6)
    ax.set_yticks(range(len(grps))), ax.set_yticklabels(grps, fontsize=7)
    plt.colorbar(im, ax=ax, fraction=0.025, label="mean expression, z-scored across groups")
    ax.set_title("Top 3 markers per group")
    fig.tight_layout()
    fig.savefig(out / "markers.png", dpi=130)


if __name__ == "__main__":
    main()
