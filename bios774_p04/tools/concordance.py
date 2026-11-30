"""concordance.py — do two partitions of the same samples agree? (e.g. RNA-only vs ATAC-only clusters,
clusters vs reference labels, joint clusters vs one modality's clusters)

  python tools/concordance.py --data D --out O/<label> \
      --a O/rna_clusters/clusters.csv:res_0.8 --b O/atac_clusters/clusters.csv:res_0.8 \
      [--names "RNA clusters,ATAC clusters"]

Each of --a / --b is a clusters.csv (from cluster.py) + column, or a label
column of obs.csv. Writes O/<label>/
  concordance.json   ARI, NMI; for every group of A: its best-matching group of B,
                     the Jaccard overlap, and whether the match is 'supported'
                     (Jaccard >= 0.5), 'partial' (0.2-0.5) or 'not supported' (< 0.2)
  concordance.png    contingency heatmap (row-normalised), rows = A, columns = B
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Dataset, rounded, save_json  # noqa: E402
from differential import groups_from  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--names", default="A,B")
    a = ap.parse_args()
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    ds = Dataset(a.data)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    A, B = groups_from(ds, a.a), groups_from(ds, a.b)
    na, nb = a.names.split(",")
    ua, ub = np.unique(A), np.unique(B)
    C = np.array([[np.sum((A == x) & (B == y)) for y in ub] for x in ua])
    rows = []
    for i, x in enumerate(ua):
        jac = [C[i, j] / (C[i].sum() + C[:, j].sum() - C[i, j]) for j in range(len(ub))]
        j = int(np.argmax(jac))
        s = "supported" if jac[j] >= 0.5 else "partial" if jac[j] >= 0.2 else "not supported"
        rows.append({"group": str(x), "size": int(C[i].sum()), "best_match": str(ub[j]),
                     "jaccard": float(jac[j]), "fraction_in_best_match": float(C[i, j] / C[i].sum()),
                     "status": s})
    res = {"a": a.a, "b": a.b, "names": [na, nb], "ari": float(adjusted_rand_score(A, B)),
           "nmi": float(normalized_mutual_info_score(A, B)), "groups_a": rows,
           "summary": {s: int(sum(r["status"] == s for r in rows)) for s in ("supported", "partial", "not supported")}}
    save_json(rounded(res), out / "concordance.json")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Cn = C / np.maximum(C.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(max(6, 0.35 * len(ub) + 3), max(4, 0.3 * len(ua) + 2)))
    im = ax.imshow(Cn, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(ub))), ax.set_xticklabels(ub, rotation=90, fontsize=6)
    ax.set_yticks(range(len(ua))), ax.set_yticklabels([f"{x} ({r['status'][0].upper()})" for x, r in zip(ua, rows)],
                                                       fontsize=6)
    ax.set_xlabel(nb), ax.set_ylabel(f"{na}   (S = supported, P = partial, N = not supported)")
    ax.set_title(f"{na} vs {nb}: ARI {res['ari']:.2f}, NMI {res['nmi']:.2f}")
    plt.colorbar(im, ax=ax, fraction=0.03, label=f"fraction of {na} group")
    fig.tight_layout()
    fig.savefig(out / "concordance.png", dpi=130)
    print(f"{na} vs {nb}: ARI {res['ari']:.3f}  NMI {res['nmi']:.3f}  {res['summary']}")


if __name__ == "__main__":
    main()
