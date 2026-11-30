---
name: challenges
description: Read challenges.json (diagnose.py) and decide which analytical challenges matter for THIS objective, how severe they are, and what each one forces the plan to do.
---

# When to apply
After preprocessing the diagnostic features and running `diagnose.py`. Log
ONE `challenges` decision. The challenges then become the backbone of the
plan: every challenge you keep gets a "how handled" entry there.

# How to read the output
`challenges.json → checks` lists every check with a coarse severity from a
documented threshold. The severity is **not** the decision — relevance to the
objective is. A "high" imbalance is irrelevant to unsupervised discovery of
the big populations but central to "classify the rare types". A "low"
modality-agreement flag may be the most important result for "do the
modalities agree". For each check decide: **keep** (matters here), **note**
(true but does not change the plan), or **dismiss** (with a reason).

Also look at `challenges.png` and `profile.png`, and at the raw evidence
(`challenges.json → technical / signal / modality_agreement / labels`).

# Challenge → consequence → what the plan must do

| Challenge (check) | Why it threatens the analysis | Typical response in the plan |
|---|---|---|
| `class_imbalance` (ratio ≥ 5–20×, rare classes) | accuracy is dominated by big classes; rare-class metrics have huge CIs; classifiers ignore rare classes; clustering merges rare types into neighbours | headline = balanced accuracy / macro-F1 + per-class recall; compare `--class-weight balanced` vs `none`; for supervised results report rare-class CIs and the number of TEST samples behind each; in clustering (all samples, no split) check whether rare reference types get their own cluster (composition) and give their TOTAL sample counts — train/test counts mean nothing there |
| `label_uncertainty` (labels predicted, low confidence) | "errors" may be reference errors; fine labels may be finer than the data supports | call it agreement with reference labels; prefer the coarser label for headline claims; inspect whether disagreements concentrate in low-confidence samples (`errors.csv`) |
| `label_structure_mismatch` (kNN disagreement high) | the reference classes overlap in feature space → discovery will not recover them one-to-one | expect partial recovery; judge clusters by stability + markers, not only ARI to labels |
| `technical_covariate` (high R² **beyond label**) | the main structure partly reflects depth / quality / length, not biology; clusters can be technical artefacts | in clustering, read `technical.eta2` and `clusters_far_from_median`; for any cluster far from the median in a QC covariate, check its markers (e.g. mitochondrial / ribosomal / stress genes, or nothing specific) before calling it a population; consider a preprocessing variant (e.g. dropping a depth-tracking component) as a revision |
| `technical_covariate` with high R² but small beyond-label part | the covariate differs between real groups (e.g. cell size differs between cell types) | note it; do not "correct" it away — that would remove biology |
| `batch_effect` flagged | samples group by batch/site/donor instead of biology | evaluate within-batch, check batch mixing of clusters; recommend correction only if the objective needs cross-batch comparison |
| `batch_effect: unknown` (no batch column) | batch cannot be tested | state it as a limitation; use technical covariates as the proxy check |
| `text_shortcut` / words-alone accuracy ≈ label accuracy | the text names the label; any model using text as input "solves" the label by reading it | if the use-time constraint says text is absent → text must not be a classifier input; text may still serve as a weak supervision source or for interpretation (which words go with which class); report text-only accuracy only as a "label is written in the caption" fact |
| `train_test_overlap` (verbatim duplicate texts) | inflated text-based scores | note; evaluate text-based results with care |
| `high_dimensional` (features ≫ samples) | overfitting; distances concentrate | use the reduced features (PCA/LSI/pretrained) for every analysis; regularised models; choose hyperparameters on val |
| `missing_values` / `missing_modality` | biased results if missingness relates to the outcome | none found → say so; present → restrict to complete samples or analyse per modality, and say which |
| `modality_agreement` low (kNN overlap close to random) | the modalities describe different structure; naive fusion may dilute the stronger one | compare each modality alone vs joint for each question; concordance of per-modality clusters |
| `modality_agreement` well above random | shared structure → fusion and cross-modal analyses are justified | test whether fusion adds beyond the stronger modality (paired difference) |
| `signal` per modality | tells you which modality carries the label information | the weaker modality is not useless (it may help rare/fine groups); test it, don't assume |
| `split_shift` | test distribution differs from train | report per-class results; do not tune on test |

# What to log
`--decision`: the kept challenges in order of importance, each as
"challenge (severity for this objective): consequence → response";
`--evidence`: the numbers from `challenges.json`; `--alternatives`: the
checks you noted or dismissed, with why. Aim for 3–6 kept challenges — the
ones that would change a conclusion if ignored.
