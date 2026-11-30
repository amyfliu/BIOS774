---
name: objective
description: Turn the user's plain-language objective into explicit questions, deliverables, a use-time constraint, a label policy and success criteria — before looking for challenges.
---

# When to apply
Right after inspecting the data. Log ONE `objective` decision.

# What to write down (in the decision and later in the plan)

1. **Questions.** Split the objective into 2–4 concrete questions, each
   answerable by one analysis. "Find the cell populations and what defines
   them" = (Q1) what groups exist, (Q2) what distinguishes each group,
   (Q3) are the groups real (stable, not technical, supported by both
   modalities)? Keep the user's words next to your reading.
2. **Task type of each question** — this decides the tool family later:

| The user asks... | Task type | Main tools |
|---|---|---|
| what groups / populations / subtypes exist; "discover", "characterise" | structure discovery (unsupervised) | `cluster.py`, `differential.py`, `concordance.py` |
| what distinguishes groups; markers; which features | differential / interpretation | `differential.py` |
| predict / classify / identify / label X | supervised prediction | `classify.py` (+ baselines) |
| do the modalities agree; does modality B add to A; integrate | multimodal integration | `concordance.py`, `classify.py` per modality vs joint, `train.py` + `evaluate.py` |
| find B from A, retrieve, match, impute one modality from the other | cross-modal | `train.py` + `evaluate.py --tasks retrieval,cross` |
| is the structure technical; quality control; confounding | technical assessment | `diagnose.py`, `cluster.py` technical drive |

3. **Use-time constraint.** What will exist when the result is USED? If the
   user wants a model to label new samples that come with only one modality
   (e.g. "images that come without captions", "cells with RNA only"), the
   other modality may be used for training/diagnosis but **must not be an
   input of the deployed model**. Write this down explicitly; it is the most
   common way an analysis answers the wrong question.
4. **Label policy.** Which label column is the reference for each question,
   and may labels be used to fit anything? For structure discovery labels are
   a yardstick only. For prediction they are the target. If labels are
   themselves predictions (a `*_conf` column, "predicted by", "reference
   model" in DATA.md), they are a noisy reference — note it.
5. **Success criteria.** One falsifiable sentence per question, e.g.
   "clusters count as populations if stability ARI ≥ 0.7 and no cluster is
   explained by a technical covariate"; "the image-only classifier is useful
   if balanced accuracy ≥ 0.9 and every class, including the rarest, has
   recall ≥ 0.8 — with its CI reported"; "the second modality adds value only
   if the paired macro-F1 difference CI excludes 0".
6. **Deliverables** the user expects (a population table with markers; a
   classifier with per-class performance; a recommendation).

# Pitfalls
- Do not let the dataset's available labels pick the question. If the user
  asks for discovery, a high classification accuracy is not an answer.
- "Use both modalities" is not a reason to fuse; the question is whether
  fusing helps the stated goal.
- If the objective names something the data cannot support (e.g. batch
  correction with no batch column), say so in the decision and plan the
  closest honest substitute (e.g. technical-covariate checks).
