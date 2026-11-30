---
name: planning
description: Write analysis_plan.md — map each question and each kept challenge to an analysis, a method choice with its baseline, and a success criterion — then choose the method for each analysis.
---

# When to apply
After the `challenges` decision and before any analysis tool. Write
`outputs/<run_id>/analysis_plan.md`, log one `plan` decision (the plan in
two lines), then one `method_selection` decision per analysis.

# Plan format (`analysis_plan.md`)

```
# Analysis plan — <run id>
Objective (user's words): ...
Reading: Q1 ..., Q2 ..., Q3 ...           Use-time constraint: ...   Label policy: ...

## Challenges and how they are handled
| # | challenge | evidence | consequence | handled by |

## Analyses
| step | question | analysis (tool) | inputs | method + key settings | baseline / comparison | success criterion |
| A1 | Q1 | ... | ... | ... | ... | ... |

## Order and dependencies
A1 -> A2 (needs A1's clusters) -> ...

## What would change the plan
- if <result>, then <revision>      (binding: evaluation skill)
```

Keep it to one page. Each analysis row names exactly one tool call (or a
small fixed group, e.g. "classify: image alone / text alone / both"). Every
kept challenge appears in "handled by", and every analysis serves a question
or a challenge — no analysis "because it is available".

# Choosing analyses — question type × data situation

**Structure discovery** (what groups exist)
- Inputs: the diagnostic features of the modality with the most structure;
  for two paired modalities, also each modality alone and the weighted joint
  (`cluster.py --inputs A:...,B:...`). A learned joint embedding
  (`--embedding`) only if a `train.py` model is planned anyway.
- Resolutions: 2–3 values spanning coarse to fine (e.g. 0.3,0.8,1.5 for
  10⁴ cells); choose the reported one by stability and interpretability, not
  by ARI to the labels.
- Always follow with: `differential.py` on the chosen clustering (what each
  cluster is), and the technical-drive check in `cluster_metrics.json`.
- "Supported by both modalities": cluster each modality alone at the same
  resolution, then `concordance.py` per-modality vs per-modality, and joint
  vs each.
- Baseline: the reference labels (as yardstick, via ARI/NMI + composition),
  and single-modality clustering vs joint.

**Supervised prediction** (predict label L)
- Inputs: only what exists at use time (objective skill). If several
  inputs are allowed, compare each alone and combined.
- Model: `logreg` first (strong on good pretrained/PCA features,
  interpretable, calibrated); `knn` as a non-parametric check; `mlp` only if
  logreg underfits (train ≫ val is not the symptom; low val on all is).
- Selection metric: `--select-by` the objective's headline metric
  (`balanced_accuracy` by default; `macro_f1` when precision on rare classes
  matters, e.g. when false alarms of a rare class are costly).
- Baselines change ONE factor at a time: the baseline uses the same model,
  class weighting and selection metric as the candidate except for the thing
  being tested (e.g. pixels vs pretrained features), so the difference has
  one cause.
- Imbalance: compare `--class-weight balanced` vs `none` on val
  (balanced accuracy and macro-F1 can disagree: balanced weighting raises
  rare-class recall at the cost of precision — choose by the objective).
- Choose on val (`--final-split val`, paired `--reference` between the
  candidates; a CI including 0 is a tie → evaluation skill), then final
  models on test with `--reference <baseline>` for the paired difference.
- Error analysis: `confusion.png`, `top_confusions`, `errors.csv`; for
  image/text data look at a few misclassified samples' ids/captions in
  `errors.csv` + obs to name the error source.
- Deployment: report `selective` (abstain on least confident) and
  `calibration_ece` if the objective implies real use.
- If a second modality is unavailable at use time but informative, it can
  still explain errors (e.g. `differential.py --modality text --groups <label>`
  shows which words go with each class; captions of misclassified images).

**Integration / does modality B add to A**
- Cheapest honest test first: `classify.py` A alone vs A+B (weighted
  concatenation) with `--reference`; per-modality vs joint clustering
  concordance.
- Learned integration (`train.py` CLIP/VICReg; integration skill) only when
  the objective needs a shared space (retrieval, cross-modal prediction) or
  the cheap test suggests complementary information worth extracting.

**Cross-modal** (find/predict one modality from the other) → `train.py` +
`evaluate.py --tasks retrieval,cross` (integration skill).

**Technical assessment** → `diagnose.py` (done), `cluster.py` technical
drive, markers of suspicious clusters; a preprocessing variant as a
revision if a covariate drives structure.

# Budget and order
Cheap, decisive analyses first (seconds to a minute each); expensive
training only if a cheaper analysis cannot answer the question. Plan at most
~8 analysis steps; revisions come on top (≤ 3).

# What to log per analysis (`method_selection`)
`--short` "Cluster RNA+ATAC jointly (Leiden)"; `--why` the question it answers
and the challenge it handles; `--decision` the tool + inputs + settings;
`--evidence` the numbers from profile/challenges that justify it;
`--alternatives` what you considered and why not.
