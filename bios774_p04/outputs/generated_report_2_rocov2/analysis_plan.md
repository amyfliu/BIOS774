# Analysis plan — generated_report_2_rocov2
Objective (user's words): "We want to automatically label the imaging modality (CT, MRI, X-ray, ultrasound, angiography, PET) of radiology figures that will come WITHOUT captions. Build and evaluate such a labeller, tell me how reliable it is for each modality including the rare ones, what the main sources of error are, and how it should be used in practice."
Reading: Q1 how well can modality be predicted from the image alone; Q2 per-class reliability (incl. PET, n=13 test); Q3 main error sources; Q4 how to use it (abstention thresholds, calibration).
Use-time constraint: input = image only. Captions are NOT a model input (only for interpreting errors).
Label policy: `label` is a curated (radiologist-checked) reference; target only; fit on train, choose on val, report on test.

## Challenges and how they are handled
| # | challenge | evidence | consequence | handled by |
|---|---|---|---|---|
| 1 | class imbalance (high) | 62x ratio; PET train 113, test 13 | accuracy misleading; PET CI wide | balanced acc/macro-F1 headline, per-class recall+CI+support, weighting balanced vs none (A2) |
| 2 | text shortcut (high) | words alone 0.91 bal.acc; 42% name label | text input would answer wrong question | image-only inputs; text used only in A5 |
| 3 | no batch/site column | batch unknown | test papers differ from train; optimism possible | report on paper-disjoint test; state limitation |
| 4 | text-length covariate (medium, text only) | R2 0.28 text, ~0.10 image | irrelevant to image-only | noted |

## Analyses
| step | question | analysis (tool) | inputs | method + settings | baseline | success criterion |
| A1 | Q1 | classify, val | image:biomedclip | logreg, balanced, select by balanced_accuracy | pixels32_pca50 same model (A1b); majority/chance | beats pixel baseline, paired CI excludes 0 |
| A2 | Q1/Q2 | classify, val | image:biomedclip | balanced vs none weights; also knn check | none-weight logreg | balanced wins only if paired CI excludes 0 on val, else tie -> simpler (none) |
| A3 | Q1-Q4 | classify, test final | chosen config | final model, --reference pixel baseline on test | pixels baseline | macro recall (balanced acc) >= 0.90 AND every class recall >= 0.80 (CI reported); ECE < 0.05; selective rule from val |
| A4 | Q3 | error analysis | errors.csv + obs captions | top_confusions, confusion.png, read confident errors | - | each major confusion named with a cause |
| A5 | Q3 | differential text by label (tool) | text, groups=label | words per class (interpretation only) | - | descriptive |

## Order and dependencies
A1 -> A2 -> A3 -> A4 -> A5. No train.py (budget unused: frozen encoder + linear head suffices).

## What would change the plan
- if PET recall on val < 0.5 with balanced weights, then try knn/mlp or a PET-focused variant (revision).
- if image features fail to beat pixels (CI incl. 0), then reconsider encoder.
- if val bal.acc < 0.90, then try mlp / more flexible head.
