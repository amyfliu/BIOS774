"""diagnose.py — detect the analytical CHALLENGES of a prepared dataset (facts + flags, no decisions).

  python tools/diagnose.py --data D --out O --features rna:log1p_hvg2000_pca50,atac:tfidf_lsi50_drop1

Run after inspect_data.py and after preprocess.py has written at least one
feature matrix per modality (O/features/<mod>__<spec>.npz). Writes
  O/challenges.json   every check with its evidence numbers and a flag
  O/challenges.md     one table: challenge | evidence | severity  (paste into the plan)
  O/challenges.png    panels: class sizes, technical-covariate association, signal per modality

Checks (each is generic; nothing here knows which dataset it is looking at):
  size              samples, features per modality, features/samples ratio
  missing           missing values per obs column; empty texts, all-zero count rows,
                    missing image files
  duplicates        duplicated sample ids; exactly duplicated texts
  imbalance         per label column: largest/smallest class ratio (train), classes
                    with < 30 train samples, test samples in the rarest class
  label_quality     columns named <something>_conf: fraction of samples below 0.5 / 0.8;
                    kNN label disagreement (fraction of samples whose 15 nearest
                    neighbours mostly carry another label) in the best modality
  split_shift       label distribution train vs test (total-variation distance)
  technical         every numeric obs column that is not a label/confidence column
                    (+ derived: words per text for text modalities): R^2 of a linear fit of the
                    covariate on the top-10 PCs of each feature matrix (train), and
                    |corr| with PC1. High R^2 = the covariate shapes the main structure.
                    With a primary label: also R^2 beyond the label (PCs + label vs label
                    alone), which separates "covariate differs between cell types / classes"
                    (biology) from "covariate shapes structure within a class" (technical);
                    the flag severity uses the beyond-label part
  batch             categorical obs columns with 2-50 levels that are not labels:
                    kNN batch mixing (observed / expected same-batch neighbours)
  signal            per modality and label column: validation balanced accuracy of a
                    logistic regression on that modality's features (how much label
                    information each modality carries), next to chance
  shortcut          text modalities: fraction of texts naming their own label and words-
                    alone accuracy (read from profile.json) -> can a label be read off
                    the text instead of learned from the other modality?
  modality_agreement for each modality pair: overlap of 15-NN sets (Jaccard) on a
                    val subsample, next to the random-overlap level

Severity is a coarse, documented threshold (see THRESHOLDS); the agent decides
what each flag means for THIS objective (challenge skill).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Dataset, feature_path, load_features, load_json, rounded, save_json  # noqa: E402

THRESHOLDS = {
    "features_per_sample_high": 1.0,       # p/n above this -> high-dimensional
    "missing_fraction_flag": 0.05,
    "imbalance_ratio_high": 20.0, "imbalance_ratio_medium": 5.0,
    "rare_class_train": 30, "rare_class_test": 20,
    "low_conf_fraction_flag": 0.10,
    "knn_disagreement_flag": 0.15,
    "split_tv_flag": 0.10,
    "technical_r2_high": 0.30, "technical_r2_medium": 0.10,
    "batch_mixing_flag": 1.5,               # observed/expected same-batch neighbours
    "shortcut_literal_flag": 0.30, "shortcut_accuracy_flag": 0.90,
    "agreement_low": 2.0,                  # Jaccard / random-level below this -> modalities disagree
}
RNG = np.random.default_rng(0)


def flag(checks, name, severity, message, **evidence):
    checks.append({"challenge": name, "severity": severity, "message": message, "evidence": rounded(evidence)})


def knn_idx(X, k=15):
    from sklearn.neighbors import NearestNeighbors

    nn = NearestNeighbors(n_neighbors=k + 1).fit(X)
    return nn.kneighbors(X, return_distance=False)[:, 1:]


def top_pcs(X, tr, k=10):
    from sklearn.decomposition import PCA

    k = min(k, X.shape[1], len(tr) - 1)
    p = PCA(n_components=k, random_state=0).fit(X[tr])
    return p.transform(X), p.explained_variance_ratio_


def r2_on(Z, y, tr):
    from sklearn.linear_model import LinearRegression

    ok = np.isfinite(y)
    t = tr[ok[tr]]
    if len(t) < 20 or np.std(y[t]) == 0:
        return None
    return float(LinearRegression().fit(Z[t], y[t]).score(Z[t], y[t]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--features", required=True, help="comma list mod:spec of preprocessed matrices")
    ap.add_argument("--max-n", type=int, default=6000, help="subsample for kNN-based checks")
    a = ap.parse_args()

    ds = Dataset(a.data)
    out = Path(a.out)
    prof = load_json(out / "profile.json") if (out / "profile.json").exists() else {}
    tr, va, te = ds.idx("train"), ds.idx("val"), ds.idx("test")
    feats = {}
    for item in a.features.split(","):
        mod, spec = item.split(":", 1)
        X, _ = load_features(feature_path(out, mod, spec))
        feats[f"{mod}:{spec}"] = X
    checks, res = [], {"thresholds": THRESHOLDS}

    # ---- size
    dims = {}
    for m, info in ds.modalities.items():
        if info["kind"] == "counts":
            dims[m] = int(ds.counts(m).shape[1])
        elif info["kind"] == "text":
            dims[m] = int(prof.get("modalities", {}).get(m, {}).get("vocabulary_size_train", 0) or 0)
        else:
            dims[m] = None
    res["size"] = {"n_samples": len(ds), "splits": {s: int(len(ds.idx(s))) for s in ("train", "val", "test")},
                   "raw_features": dims}
    for m, d in dims.items():
        if d and d / len(tr) > THRESHOLDS["features_per_sample_high"]:
            flag(checks, "high_dimensional", "medium", f"{m}: {d} raw features vs {len(tr)} train samples "
                 "- reduce dimension / regularise before modelling", modality=m, features=d, n_train=len(tr))

    # ---- missing values and empty modality entries
    skip = {ds.meta.get("id_column", "sample_id"), ds.meta.get("split_column", "split")}
    miss = {c: float(ds.obs[c].isna().mean()) for c in ds.obs.columns if c not in skip}
    empty = {}
    for m, info in ds.modalities.items():
        if info["kind"] == "text":
            empty[m] = float(np.mean([len(t.strip()) == 0 for t in ds.texts(m)]))
        elif info["kind"] == "counts":
            empty[m] = float(np.mean(np.asarray(ds.counts(m).sum(1)).ravel() == 0))
        elif info["kind"] == "image":
            ps = ds.image_paths(m)
            sub = RNG.choice(len(ps), min(2000, len(ps)), replace=False)
            empty[m] = float(np.mean([not ps[i].exists() for i in sub]))
    res["missing"] = {"obs_columns": {k: v for k, v in miss.items() if v > 0}, "empty_modality_entries": empty}
    for c, v in miss.items():
        if v > THRESHOLDS["missing_fraction_flag"]:
            flag(checks, "missing_values", "medium" if c not in ds.label_columns else "high",
                 f"column {c} missing in {v:.0%} of samples", column=c, fraction=v)
    for m, v in empty.items():
        if v > 0:
            flag(checks, "missing_modality", "high" if v > 0.05 else "low",
                 f"{m}: {v:.1%} of samples have no data in this modality", modality=m, fraction=v)
    if not checks or all(c["challenge"] not in ("missing_values", "missing_modality") for c in checks):
        flag(checks, "missing_values", "none", "no missing values or empty modality entries found",
             max_column_missing=max(miss.values()) if miss else 0.0)

    # ---- duplicates
    dup = {"duplicate_ids": int(ds.obs[ds.meta.get("id_column", "sample_id")].duplicated().sum())}
    for m, info in ds.modalities.items():
        if info["kind"] == "text":
            t = ds.obs[info["column"]].fillna("").str.strip().str.lower()
            dup[f"{m}_duplicate_fraction"] = float(t.duplicated(keep=False).mean())
            trt, tet = set(t.iloc[tr]), t.iloc[te]
            dup[f"{m}_test_texts_also_in_train"] = float(tet.isin(trt).mean())
    res["duplicates"] = dup
    for k, v in dup.items():
        if k.endswith("in_train") and v > 0.02:
            flag(checks, "train_test_overlap", "medium", f"{v:.1%} of test texts appear verbatim in train "
                 "(generic captions) - inflates text-based scores", fraction=v)

    # ---- imbalance, split shift, label quality
    res["labels"] = {}
    for col in ds.label_columns:
        codes, names = ds.labels(col)
        ctr = np.bincount(codes[tr], minlength=len(names))
        cte = np.bincount(codes[te], minlength=len(names))
        ratio = float(ctr.max() / max(ctr.min(), 1))
        rare = [names[i] for i in range(len(names)) if ctr[i] < THRESHOLDS["rare_class_train"]]
        rare_te = {names[i]: int(cte[i]) for i in range(len(names)) if cte[i] < THRESHOLDS["rare_class_test"]}
        ptr, pte = ctr / ctr.sum(), cte / max(cte.sum(), 1)
        tv = float(0.5 * np.abs(ptr - pte).sum())
        res["labels"][col] = {"n_classes": len(names), "train_counts": dict(zip(names, ctr.tolist())),
                              "test_counts": dict(zip(names, cte.tolist())), "imbalance_ratio": ratio,
                              "rare_classes_train": rare, "rare_classes_test": rare_te, "train_test_tv": tv}
        sev = ("high" if ratio >= THRESHOLDS["imbalance_ratio_high"] else
               "medium" if ratio >= THRESHOLDS["imbalance_ratio_medium"] else "low")
        flag(checks, "class_imbalance", sev, f"{col}: largest/smallest class = {ratio:.0f}x; "
             f"{len(rare)} classes with < {THRESHOLDS['rare_class_train']} train samples"
             + (f"; rarest test classes {rare_te}" if rare_te else ""),
             label=col, ratio=ratio, rare_classes=rare, rare_test=rare_te)
        if tv > THRESHOLDS["split_tv_flag"]:
            flag(checks, "split_shift", "medium", f"{col}: label mix differs between train and test "
                 f"(TV distance {tv:.2f})", label=col, tv=tv)
        conf = f"{col}_conf"
        if conf in ds.obs:
            c = ds.obs[conf].astype(float).values
            lo5, lo8 = float(np.mean(c < 0.5)), float(np.mean(c < 0.8))
            res["labels"][col]["confidence"] = {"below_0.5": lo5, "below_0.8": lo8, "median": float(np.median(c))}
            if lo5 > THRESHOLDS["low_conf_fraction_flag"] or lo8 > 0.3:
                flag(checks, "label_uncertainty", "medium", f"{col}: labels are predictions, {lo5:.0%} with "
                     f"confidence < 0.5 and {lo8:.0%} < 0.8 - treat as noisy reference, not ground truth",
                     label=col, below_05=lo5, below_08=lo8)

    # ---- per-feature-matrix checks
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score

    label_cols = set(ds.label_columns) | {f"{c}_conf" for c in ds.label_columns}
    covs = {c: ds.obs[c].astype(float).values for c in ds.obs.columns
            if c not in skip and c not in label_cols and ds.obs[c].dtype.kind in "if"}
    for m, info in ds.modalities.items():
        if info["kind"] == "text":
            covs[f"{m}_length_words"] = np.array([len(t.split()) for t in ds.texts(m)], dtype=float)
    batch_cols = [c for c in ds.obs.columns if c not in skip and c not in label_cols
                  and ds.obs[c].dtype.kind == "O" and 2 <= ds.obs[c].nunique() <= 50]
    res["technical"], res["batch"], res["signal"], res["knn_label_disagreement"] = {}, {}, {}, {}
    sub = RNG.choice(len(ds), min(a.max_n, len(ds)), replace=False)
    nn_sets = {}
    for key, X in feats.items():
        Z, evr = top_pcs(X, tr)
        rows = {}
        Dl = None
        if ds.primary_label:
            codes, _ = ds.labels(ds.primary_label)
            Dl = np.eye(codes.max() + 1)[codes]
        for c, y in covs.items():
            r2 = r2_on(Z, y, tr)
            if r2 is None:
                continue
            ok = np.isfinite(y[tr])
            r1 = float(abs(np.corrcoef(Z[tr][ok, 0], y[tr][ok])[0, 1]))
            row = {"r2_top10_pcs": r2, "abs_corr_pc1": r1}
            # part of the association that the reference label (biology) does NOT already explain
            if Dl is not None:
                r2l = r2_on(Dl, y, tr) or 0.0
                r2b = (r2_on(np.hstack([Z, Dl]), y, tr) or 0.0) - r2l
                row.update(r2_label_only=r2l, r2_beyond_label=r2b)
            rows[c] = row
            score = row.get("r2_beyond_label", r2)
            sev = ("high" if score >= THRESHOLDS["technical_r2_high"] else
                   "medium" if score >= THRESHOLDS["technical_r2_medium"] else None)
            if sev:
                extra = (f"; {row['r2_label_only']:.0%} is explained by {ds.primary_label} alone, and adding the PCs to "
                         f"{ds.primary_label} raises R² by a further {row['r2_beyond_label']:.0%}" if Dl is not None else "")
                flag(checks, "technical_covariate", sev, f"{key}: '{c}' explains {r2:.0%} of its variation in the "
                     f"top 10 PCs (|corr| with PC1 {r1:.2f}){extra} - structure may partly reflect this covariate",
                     features=key, covariate=c, **row)
        res["technical"][key] = {"pc_explained_variance_top10": float(evr.sum()), "covariates": rows}
        nbr = knn_idx(X[sub])
        nn_sets[key] = nbr
        for c in batch_cols:
            b = ds.obs[c].astype(str).values[sub]
            same = float(np.mean(b[nbr] == b[:, None]))
            exp = float(sum((np.mean(b == v)) ** 2 for v in np.unique(b)))
            res["batch"].setdefault(key, {})[c] = {"same_batch_neighbours": same, "expected": exp}
            if same / max(exp, 1e-9) > THRESHOLDS["batch_mixing_flag"]:
                flag(checks, "batch_effect", "high", f"{key}: neighbours share '{c}' {same:.0%} of the time vs "
                     f"{exp:.0%} expected - batch effect", features=key, column=c, observed=same, expected=exp)
        for col in ds.label_columns:
            codes, names = ds.labels(col)
            Xs = X if X.shape[1] <= 512 else Z
            clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xs[tr], codes[tr])
            bal = float(balanced_accuracy_score(codes[va], clf.predict(Xs[va])))
            res["signal"].setdefault(key, {})[col] = {"val_balanced_accuracy": bal, "chance": 1 / len(names)}
            lab = codes[sub]
            dis = float(np.mean([np.bincount(lab[r], minlength=len(names)).argmax() != lab[i]
                                 for i, r in enumerate(nbr)]))
            res["knn_label_disagreement"].setdefault(key, {})[col] = dis
    if not batch_cols:
        flag(checks, "batch_effect", "unknown", "no batch / donor / site column in the metadata - batch effects "
             "cannot be tested directly; technical covariates are checked instead", candidate_columns=[])
    for col in ds.label_columns:
        best = max(res["signal"], key=lambda k: res["signal"][k][col]["val_balanced_accuracy"])
        dis = res["knn_label_disagreement"][best][col]
        if dis > THRESHOLDS["knn_disagreement_flag"]:
            flag(checks, "label_structure_mismatch", "medium", f"{col}: in the most informative features ({best}) "
                 f"{dis:.0%} of samples have neighbours mostly of another label - labels overlap or are noisy",
                 label=col, features=best, disagreement=dis)

    # ---- shortcut (text names its label)
    for m, info in ds.modalities.items():
        if info["kind"] != "text":
            continue
        p = prof.get("modalities", {}).get(m, {})
        for col in ds.label_columns:
            lit = ((p.get("texts_naming_own_label") or {}).get(col) or {}).get("mean")
            acc = (p.get("label_predictable_from_words_alone") or {}).get(col, {}).get("val_balanced_accuracy")
            if (lit or 0) > THRESHOLDS["shortcut_literal_flag"] or (acc or 0) > THRESHOLDS["shortcut_accuracy_flag"]:
                flag(checks, "text_shortcut", "high", f"{m} reveals {col}: {lit or 0:.0%} of texts name it "
                     f"literally, words alone give {acc or 0:.0%} balanced accuracy - text cannot be an honest input "
                     f"for predicting {col} if text is unavailable at use time", modality=m, label=col,
                     literal=lit, words_alone=acc)

    # ---- modality agreement
    keys = list(nn_sets)
    res["modality_agreement"] = {}
    k = nn_sets[keys[0]].shape[1] if keys else 15
    rand = k / (2 * len(sub) - k)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            if keys[i].split(":")[0] == keys[j].split(":")[0]:
                continue
            A, B = nn_sets[keys[i]], nn_sets[keys[j]]
            jac = float(np.mean([len(set(a_) & set(b_)) / len(set(a_) | set(b_)) for a_, b_ in zip(A, B)]))
            res["modality_agreement"][f"{keys[i]} vs {keys[j]}"] = {"knn_jaccard": jac, "random": rand}
            sev = "medium" if jac / rand < THRESHOLDS["agreement_low"] else "low"
            flag(checks, "modality_agreement", sev, f"{keys[i]} vs {keys[j]}: neighbourhoods overlap {jac:.3f} "
                 f"(random {rand:.4f}, {jac / rand:.0f}x) - " + ("modalities disagree; fusion must be weighed"
                 if sev == "medium" else "modalities share local structure"), pair=f"{keys[i]} vs {keys[j]}",
                 jaccard=jac, random=rand)
    for key, rows in res["signal"].items():
        for col, v in rows.items():
            flag(checks, "signal", "info", f"{key}: {col} val balanced accuracy {v['val_balanced_accuracy']:.2f} "
                 f"(chance {v['chance']:.2f})", features=key, label=col, **v)

    order = {"high": 0, "medium": 1, "low": 2, "unknown": 3, "info": 4, "none": 5}
    checks.sort(key=lambda c: order.get(c["severity"], 9))
    res["checks"] = checks
    save_json(rounded(res), out / "challenges.json")
    lines = ["| challenge | severity | evidence |", "|---|---|---|"]
    lines += [f"| {c['challenge']} | {c['severity']} | {c['message']} |" for c in checks]
    (out / "challenges.md").write_text("\n".join(lines) + "\n")
    plot(res, ds, out)
    print("\n".join(lines))
    print(f"\nwrote {out}/challenges.json, challenges.md, challenges.png")


def plot(res, ds, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    col = ds.primary_label
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    lab = res["labels"].get(col, {})
    if lab:
        items = sorted(lab["train_counts"].items(), key=lambda kv: -kv[1])
        ax[0].barh([k for k, _ in items][::-1], [v for _, v in items][::-1], color="#4C72B0")
        ax[0].set_xscale("log")
        ax[0].axvline(THRESHOLDS["rare_class_train"], color="#C44E52", ls="--", lw=1)
        ax[0].set_title(f"Train samples per class ({col}, log scale)\nratio {lab['imbalance_ratio']:.0f}x")
        ax[0].tick_params(axis="y", labelsize=7)
    names, vals = [], []
    for key, d in res["technical"].items():
        for c, v in d["covariates"].items():
            names.append(f"{c}\n[{key.split(':')[0]}]")
            vals.append(v["r2_top10_pcs"])
    if names:
        o = np.argsort(vals)[::-1][:10]
        ax[1].bar([names[i] for i in o], [vals[i] for i in o], color="#DD8452")
        ax[1].axhline(THRESHOLDS["technical_r2_high"], color="#C44E52", ls="--", lw=1)
        ax[1].set_ylim(0, 1)
        ax[1].tick_params(axis="x", labelsize=7, rotation=45)
    ax[1].set_title("Technical covariates: R² explained by top-10 PCs")
    keys = list(res["signal"])
    for j, c in enumerate(ds.label_columns):
        ax[2].bar(np.arange(len(keys)) + 0.8 * j / len(ds.label_columns),
                  [res["signal"][k][c]["val_balanced_accuracy"] for k in keys],
                  width=0.8 / len(ds.label_columns), label=c)
    ax[2].set_xticks(np.arange(len(keys)) + 0.4 - 0.4 / max(len(ds.label_columns), 1))
    ax[2].set_xticklabels([k.split(":")[0] for k in keys])
    ax[2].set_ylim(0, 1)
    ax[2].set_title("Label signal per modality (val balanced acc.)")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "challenges.png", dpi=130)


if __name__ == "__main__":
    main()
