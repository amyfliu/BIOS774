# Analysis plan — generated_report_1_pbmc_multiome
Objective (user's words): "Find the cell populations in this blood sample using both gene expression and chromatin accessibility. Tell me what defines each population (marker genes), which populations are supported by both data types, and whether any of the structure is driven by technical factors such as sequencing depth or cell quality rather than biology."
Reading: Q1 what populations exist (unsupervised); Q2 what defines each (marker genes, plus marker peaks); Q3 which are supported by both RNA and ATAC; Q4 is structure technical.
Use-time constraint: none (descriptive); both modalities allowed. Label policy: CellTypist labels are predicted from RNA = noisy reference, yardstick only ("agreement with reference labels"); never used to form clusters.

## Challenges and how they are handled
| # | challenge | evidence | consequence | handled by |
|---|---|---|---|---|
| 1 | technical covariates (high) | RNA n_genes R2 0.51 of top-10 PCs; ATAC n_counts 0.11, beyond-label +33-37% | clusters may be depth/quality artefacts | A1-A3 eta2 + far-from-median clusters; A5 markers; revision if driven |
| 2 | class imbalance (high) | 397x; rarest 15/39/48 cells in total | rare types merge into neighbours | composition per cluster, total counts, finer resolution |
| 3 | modality agreement | kNN overlap 0.030 vs random 0.0013 | shared but weak local structure | A4 concordance, per-population support |
| 4 | label uncertainty (medium) | fine labels 16% conf < 0.5 | labels imperfect | coarse label headline; wording "agreement" |
| 5 | batch unknown | no batch column | cannot test | limitation; technical covariates as proxy |

## Analyses
| step | question | analysis (tool) | inputs | method + key settings | baseline / comparison | success criterion |
| A1 | Q1,Q4 | cluster.py rna_clusters | rna PCA50 | Leiden res 0.3,0.8,1.5, plot 0.8 | reference labels (ARI/NMI) | stability mean ARI >= 0.7 at the reported resolution |
| A2 | Q1,Q3,Q4 | cluster.py atac_clusters | atac LSI49 | same resolutions | RNA clustering | same |
| A3 | Q1,Q4 | cluster.py joint_clusters | rna + atac | same resolutions | single modality | joint stability >= single-modality; no cluster far from median on QC without biology |
| A4 | Q3 | concordance.py (RNA vs ATAC; joint vs each) | clusters at 0.8 | Jaccard of best match | chance-level ARI = 0 | population supported if best-match Jaccard >= 0.5 |
| A5 | Q2 | differential.py on joint clusters, RNA and ATAC | raw counts | Wilcoxon one-vs-rest | reference-label markers (sanity) | each population has markers with log2FC > 1 and known lineage genes |
| A6 | Q4 | read eta2/far-from-median; inspect markers of flagged clusters | A1-A3 outputs | eta2 per covariate | share explained by label | cluster is technical if flagged and markers nonspecific / stress genes |

## Order and dependencies
A1, A2, A3 -> A4 -> A5 (needs chosen joint clustering) -> A6.

## What would change the plan
- if stability < 0.7 at 0.8, choose a coarser resolution among those run and log it
- if a cluster is far (>1.5 SD) from the median in a QC covariate and has nonspecific markers, revise: rerun with a depth-variant preprocessing (e.g. regress/drop depth component) and compare
- if a rare reference type (Megakaryocyte, Plasma, pDC) gets no cluster at 1.5, note as not recoverable
- if RNA and ATAC concordance is below Jaccard 0.2 for a large population, revisit ATAC preprocessing

## Revision 1 (2026-11-30)
Trigger: joint cluster 4 (723 cells) has median RNA counts 490 vs ~2,500 elsewhere, flagged far from median in n_genes_rna, with generic markers (JUN, ID2, MALAT1). Plan line "far-from-median + nonspecific markers" fired.
Change: A7 — add RNA preprocessing variant with first PC dropped (rna:log1p_hvg2000_pca50_drop1), recluster jointly at 0.8 (joint_clusters_nodepth) and check via concordance whether cluster 4 persists. Criterion: if cluster 4 members scatter into other T-cell clusters, it is depth-driven.

## Revision 2 (2026-11-30)
Trigger: the variant preprocessing in Revision 1 reports first-PC correlation with depth r=-0.02 (rna__log1p_hvg2000_pca50_drop1.json), so dropping it would remove biology, not depth. A7 (recluster with the variant) is cancelled. Replacement test (no new tool): use existing concordance — cluster 4 is "not supported" by ATAC (Jaccard 0.165, conc_joint_atac) and has half the ATAC counts; read its composition/markers as low-depth/low-quality T cells, and report the population structure with and without it.
