# Analysis plan — extra_report_A_pbmc_multiome
Objective (user's words): "Does chromatin accessibility help tell immune cell types apart beyond what gene expression alone gives, especially for the rare types? I want a clear yes or no per cell type."
Reading: Q1 per cell type, does adding ATAC to RNA improve identification of that type? Q2 how much does ATAC alone carry per type vs RNA alone? Q3 (unsupervised cross-check) do clusters from joint/ATAC recover rare types better than RNA clusters?
Use-time constraint: none stated; both modalities assumed available (question is added value). Label policy: `label` (8 coarse CellTypist types, predicted from RNA = noisy reference, biased toward RNA); fit on train, choose on val, report on test.

## Challenges and how they are handled
| # | challenge | evidence | consequence | handled by |
|---|---|---|---|---|
| 1 | class imbalance (high) | 397x; test n = 2/6/7 for rarest | rare-type recall has huge CIs | balanced weighting vs none on val; per-class recall + CI + n; rare types with CI too wide = inconclusive, not "no" |
| 2 | labels derived from RNA | CellTypist on RNA | RNA favoured; ATAC gain understated | wording "agreement with reference labels"; a "no" is labelled conservative |
| 3 | ceiling | RNA val BA 0.98 | little room to improve | paired bootstrap differences per class |
| 4 | technical covariates | high R2 for n_genes, n_counts_atac | structure partly depth | check `technical` in clustering; no correction |
| 5 | modality agreement 24x random | kNN overlap 0.030 | fusion is testable | A3 vs A1 |

## Analyses
| step | question | analysis (tool) | inputs | method + settings | baseline | success criterion |
| A1 | Q1/Q2 | classify val: RNA, ATAC, RNA+ATAC | rna:log1p_hvg2000_pca50, atac:tfidf_lsi50_drop1 | logreg, balanced vs none, select by balanced_accuracy, final-split val | RNA alone | choose class weight; tie -> simpler (none) |
| A2 | Q1/Q2 | classify test: RNA (baseline), ATAC, RNA+ATAC | same | chosen weighting, final-split test, --reference RNA | RNA alone | per type: ATAC helps = paired recall diff (joint - RNA) CI excludes 0 and >0; overall: BA diff CI excludes 0 |
| A3 | Q3 | cluster: rna, atac, rna+atac | same features | resolutions 0.3,0.8,1.5 | RNA clusters | joint "helps" rare type if it gets its own cluster (purity>=0.8) where RNA does not; stability ARI >= 0.7 |
| A4 | Q3 | concordance clusters vs label (rna vs joint) | A3 clusters | per-group Jaccard | RNA | rare type supported (Jaccard >= 0.5) |

## Order and dependencies
A1 -> A2 ; A3 -> A4 (independent of A1/A2)

## What would change the plan
- if RNA/ATAC/joint val differences all include 0 and class weight ties, use `none` and skip further tuning;
- if ATAC-alone BA < 0.8 on val, drop ATAC-weighted variants and report ATAC as weak;
- if a cluster is far from median in a QC covariate with generic markers, run differential.py on it;
- if any rare type has < 10 test cells, report it as inconclusive regardless of point estimate.
