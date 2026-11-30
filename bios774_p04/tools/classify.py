"""classify.py — supervised prediction of a label from chosen inputs, with honest evaluation.

  python tools/classify.py --data D --out O/<label> --label label --inputs image:biomedclip \
      --model logreg --class-weight balanced
  python tools/classify.py --data D --out O/<label> --label label --embedding O/clip_mlp_d32 --model knn
  python tools/classify.py ... --reference O/<other classify folder>      # paired difference

Protocol: fit on train; choose the hyperparameter (logreg: C; knn: k; mlp: alpha)
on VAL (--select-by balanced_accuracy | macro_f1); refit on train; report on TEST.
With --final-split val the test split is not touched (use while still choosing
between inputs/models; those val numbers are slightly optimistic because the
hyperparameter was also picked on val — fine for comparing, not for reporting).

Models
  logreg   multinomial logistic regression on z-scored inputs (C grid 0.01..10)
  knn      cosine k-NN (k grid 5, 15, 30)
  mlp      one hidden layer (256), early stopping (alpha grid)
--class-weight balanced  reweights classes inversely to their train frequency
                         (the standard first answer to imbalance; compare with none)
--max-train N            stratified subsample of train (speed)

Writes O/<label>/
  classify_metrics.json   accuracy, balanced accuracy, macro-F1 with 95% bootstrap CIs,
                          per-class precision / recall / F1 / support, the chosen
                          hyperparameter, majority-class and chance baselines, the most
                          frequent confusions; with --reference, the paired bootstrap
                          difference (this - reference) in balanced accuracy and macro-F1
  predictions_<split>.npz  per-sample true / predicted / probabilities (for paired tests)
  confusion.png           row-normalised confusion matrix (+ per-class recall bars)
  errors.csv              misclassified samples (id, true, predicted, confidence) for error analysis
Also in classify_metrics.json:
  calibration_ece   expected calibration error: does a "90% confident" prediction
                    come true 90% of the time?
  selective         abstention rule for practical use: for a target of keeping 95 / 90 /
                    80% of samples, the confidence threshold is chosen on VAL and then
                    applied to the evaluated split -> the coverage and accuracy it actually
                    achieves there. This is the rule to recommend (threshold never tuned on test).
  selective_oracle  the same, but the threshold re-picked on the evaluated split itself
                    (descriptive only: optimistic, never recommend these thresholds)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Dataset, load_json, rounded, save_json, set_seed  # noqa: E402
from inputs import describe, load_blocks  # noqa: E402

RNG = np.random.default_rng(0)


def make(model, hp, cw, seed):
    if model == "logreg":
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(C=hp, max_iter=3000, class_weight=cw, random_state=seed)
    if model == "knn":
        from sklearn.neighbors import KNeighborsClassifier

        return KNeighborsClassifier(n_neighbors=hp, metric="cosine", weights="distance")
    if model == "mlp":
        from sklearn.neural_network import MLPClassifier

        return MLPClassifier(hidden_layer_sizes=(256,), alpha=hp, early_stopping=True, max_iter=300,
                             random_state=seed)
    raise SystemExit(f"unknown model {model}")


GRID = {"logreg": [0.01, 0.1, 1.0, 10.0], "knn": [5, 15, 30], "mlp": [1e-4, 1e-3, 1e-2]}


def ece(conf, correct, bins=10):
    """Expected calibration error: |confidence - accuracy| averaged over 10 confidence bins."""
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (conf > lo) & (conf <= hi)
        if s.any():
            e += s.mean() * abs(conf[s].mean() - correct[s].mean())
    return float(e)


def selective(conf, correct):
    """Oracle version: threshold re-picked on the same samples it is scored on (descriptive only)."""
    o = np.argsort(-conf)
    rows = []
    for cov in (1.0, 0.95, 0.9, 0.8):
        k = max(1, int(round(cov * len(o))))
        rows.append({"coverage": cov, "accuracy": float(correct[o[:k]].mean()),
                     "confidence_threshold": float(conf[o[k - 1]])})
    return rows


def selective_from_val(conf_val, conf_eval, correct_eval, same_split):
    """Threshold chosen on VAL for each target coverage, then applied to the evaluated split."""
    rows = []
    for cov in (1.0, 0.95, 0.9, 0.8):
        thr = 0.0 if cov == 1.0 else float(np.quantile(conf_val, 1 - cov))
        keep = conf_eval >= thr
        rows.append({"target_coverage": cov, "threshold_from_val": thr,
                     "coverage": float(keep.mean()),
                     "accuracy_kept": float(correct_eval[keep].mean()) if keep.any() else None,
                     "n_sent_to_review": int((~keep).sum())})
    return {"rows": rows, "note": "threshold chosen on val" + (" = the evaluated split (descriptive only)"
                                                              if same_split else ", applied unchanged")}


def boot(y, p, fn, B=1000):
    n = len(y)
    v = [fn(y[i], p[i]) for i in (RNG.integers(0, n, n) for _ in range(B))]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default=None)
    ap.add_argument("--inputs", default=None)
    ap.add_argument("--embedding", default=None)
    ap.add_argument("--model", default="logreg", choices=list(GRID))
    ap.add_argument("--class-weight", default="balanced", choices=["balanced", "none"])
    ap.add_argument("--final-split", default="test", choices=["val", "test"])
    ap.add_argument("--select-by", default="balanced_accuracy", choices=["balanced_accuracy", "macro_f1"],
                    help="val metric used to pick the hyperparameter (match the objective's headline metric)")
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--reference", default=None, help="another classify output folder (same label, same split)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    set_seed(a.seed)

    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                                 precision_recall_fscore_support)

    ds = Dataset(a.data)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    col = a.label or ds.primary_label
    y, names = ds.labels(col)
    tr, va, te = ds.idx("train"), ds.idx("val"), ds.idx(a.final_split)
    if a.max_train and len(tr) > a.max_train:
        from sklearn.model_selection import train_test_split

        tr, _ = train_test_split(tr, train_size=a.max_train, stratify=y[tr], random_state=a.seed)
    X, inputs = load_blocks(out.parent, a.inputs, a.embedding, ds.idx("train"))
    if a.model != "knn":
        mu, sd = X[tr].mean(0), X[tr].std(0)
        X = (X - mu) / np.where(sd > 0, sd, 1)
    cw = None if a.class_weight == "none" else "balanced"
    t0 = time.time()
    sel = {}
    score = (balanced_accuracy_score if a.select_by == "balanced_accuracy" else
             (lambda t, p: f1_score(t, p, average="macro", labels=np.arange(len(names)), zero_division=0)))
    for hp in GRID[a.model]:
        clf = make(a.model, hp, cw, a.seed).fit(X[tr], y[tr])
        sel[str(hp)] = float(score(y[va], clf.predict(X[va])))
    best = max(sel, key=sel.get)
    hp = type(GRID[a.model][0])(float(best)) if a.model != "knn" else int(float(best))
    clf = make(a.model, hp, cw, a.seed).fit(X[tr], y[tr])
    prob = clf.predict_proba(X[te])
    prob_va = clf.predict_proba(X[va])
    pred = clf.classes_[prob.argmax(1)]
    yt = y[te]
    mf1 = lambda t, p: f1_score(t, p, average="macro", labels=np.arange(len(names)), zero_division=0)  # noqa: E731
    pr, rc, f1, sup = precision_recall_fscore_support(yt, pred, labels=np.arange(len(names)), zero_division=0)
    cm = confusion_matrix(yt, pred, labels=np.arange(len(names)))
    conf = [(names[i], names[j], int(cm[i, j])) for i in range(len(names)) for j in range(len(names))
            if i != j and cm[i, j] > 0]
    conf.sort(key=lambda t: -t[2])
    maj = np.bincount(y[tr]).argmax()
    res = {
        "label": col, "inputs": inputs, "description": describe(a.inputs, a.embedding), "model": a.model,
        "class_weight": a.class_weight, "split": a.final_split, "n_train": int(len(tr)), "n_eval": int(len(te)),
        "selection_metric": a.select_by, "selection_val_scores": sel, "chosen_hyperparameter": hp,
        "accuracy": float(accuracy_score(yt, pred)), "accuracy_ci": boot(yt, pred, accuracy_score),
        "balanced_accuracy": float(balanced_accuracy_score(yt, pred)),
        "balanced_accuracy_ci": boot(yt, pred, balanced_accuracy_score),
        "macro_f1": float(mf1(yt, pred)), "macro_f1_ci": boot(yt, pred, mf1),
        "baselines": {"chance_balanced_accuracy": 1 / len(names),
                      "majority_class": names[maj], "majority_accuracy": float(np.mean(yt == maj))},
        "per_class": {names[i]: {"precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f1[i]),
                                 "support": int(sup[i]), "n_train": int((y[tr] == i).sum())}
                      for i in range(len(names))},
        "top_confusions": [{"true": t, "predicted": p, "count": c} for t, p, c in conf[:8]],
        "calibration_ece": ece(prob.max(1), pred == yt),
        "selective": selective_from_val(prob_va.max(1), prob.max(1), pred == yt, a.final_split == "val"),
        "selective_oracle": selective(prob.max(1), pred == yt),
        "seconds": round(time.time() - t0, 1),
    }
    np.savez(out / f"predictions_{a.final_split}.npz", idx=te, y=yt, pred=pred, prob=prob.astype(np.float32))
    if a.reference:
        ref = np.load(Path(a.reference) / f"predictions_{a.final_split}.npz")
        if not np.array_equal(ref["idx"], te):
            raise SystemExit("reference was evaluated on different samples")
        rp = ref["pred"]
        n = len(yt)
        d_b, d_f = [], []
        for _ in range(1000):
            i = RNG.integers(0, n, n)
            d_b.append(balanced_accuracy_score(yt[i], pred[i]) - balanced_accuracy_score(yt[i], rp[i]))
            d_f.append(mf1(yt[i], pred[i]) - mf1(yt[i], rp[i]))
        res["vs_reference"] = {
            "reference": str(a.reference),
            "balanced_accuracy_diff": float(balanced_accuracy_score(yt, pred) - balanced_accuracy_score(yt, rp)),
            "balanced_accuracy_diff_ci": [float(np.percentile(d_b, 2.5)), float(np.percentile(d_b, 97.5))],
            "macro_f1_diff": float(mf1(yt, pred) - mf1(yt, rp)),
            "macro_f1_diff_ci": [float(np.percentile(d_f, 2.5)), float(np.percentile(d_f, 97.5))]}
    save_json(rounded(res), out / "classify_metrics.json")
    import pandas as pd

    wrong = np.flatnonzero(pred != yt)
    pd.DataFrame({"sample_id": ds.ids[te[wrong]], "true": [names[i] for i in yt[wrong]],
                  "predicted": [names[i] for i in pred[wrong]],
                  "confidence": prob[wrong].max(1).round(3)}).sort_values("confidence", ascending=False) \
        .to_csv(out / "errors.csv", index=False)
    plot(cm, names, rc, sup, res, out)
    print(f"{res['description']} | {a.model} cw={a.class_weight} hp={hp} | {a.final_split}: "
          f"bal.acc {res['balanced_accuracy']:.3f} {res['balanced_accuracy_ci']}  macro-F1 {res['macro_f1']:.3f}")
    if "vs_reference" in res:
        v = res["vs_reference"]
        print(f"  vs reference: bal.acc {v['balanced_accuracy_diff']:+.3f} {v['balanced_accuracy_diff_ci']}, "
              f"macro-F1 {v['macro_f1_diff']:+.3f} {v['macro_f1_diff_ci']}")


def plot(cm, names, rc, sup, res, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    k = len(names)
    fig, ax = plt.subplots(1, 2, figsize=(max(9, 0.55 * k + 6), max(4, 0.4 * k + 2)),
                           gridspec_kw={"width_ratios": [1.4, 1]})
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax[0].imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax[0].set_xticks(range(k)), ax[0].set_yticks(range(k))
    ax[0].set_xticklabels(names, rotation=60, ha="right", fontsize=7)
    ax[0].set_yticklabels(names, fontsize=7)
    if k <= 20:
        for i in range(k):
            for j in range(k):
                if cm[i, j]:
                    ax[0].text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=6,
                               color="white" if cmn[i, j] > 0.5 else "black")
    ax[0].set_xlabel("predicted"), ax[0].set_ylabel("true")
    ax[0].set_title(f"Confusion ({res['split']}, row-normalised)")
    o = np.argsort(sup)
    ax[1].barh([f"{names[i]} (n={sup[i]})" for i in o], rc[o], color="#4C72B0")
    ax[1].axvline(res["balanced_accuracy"], color="#C44E52", ls="--", lw=1, label="balanced acc.")
    ax[1].set_xlim(0, 1)
    ax[1].tick_params(axis="y", labelsize=7)
    ax[1].set_title(f"Recall per class (sorted by {res['split']} size)")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "confusion.png", dpi=130)


if __name__ == "__main__":
    main()
