# generated_report_1: PBMC Multiome — cell populations, markers, cross-modal support, technical drivers

**Objective (user's words):** "Find the cell populations in this blood sample using both gene expression and chromatin accessibility. Tell me what defines each population (marker genes), which populations are supported by both data types, and whether any of the structure is driven by technical factors such as sequencing depth or cell quality rather than biology."

**Answer:** Ten populations are well defined and stable (CD4 T cells in two subsets, cytotoxic T cells, NK/ILC, classical and non-classical monocytes, B cells, dendritic cells, plasmacytoid dendritic cells, plasma cells); most are supported by both data types. One cluster of 723 cells is driven by low sequencing depth and should not be called a population, and one small cluster (73 cells) cannot be interpreted.

## 1. Summary

- **Question:** Which populations exist, what marks them, which are seen in both RNA and chromatin data, and is any structure technical?
- **Approach:** Graph clustering (Leiden) on RNA, on chromatin accessibility (ATAC) and on both together; marker tests per cluster; overlap between RNA and ATAC clusters; QC-covariate checks per cluster. Reference cell-type labels were used only as a yardstick.
- **Findings:** Joint clusters are stable (stability ARI 0.85; 12 clusters). 11 of 12 joint clusters overlap an ATAC cluster with Jaccard ≥ 0.5, and RNA-only and ATAC-only clusters agree moderately (ARI 0.46; 7 of 12 RNA clusters supported). Cluster 4 has about one fifth of the typical RNA counts and generic markers.
- **Recommendation:** Use the joint clustering at resolution 0.8, excluding cluster 4 (likely quality artefact) and treating cluster 9 as undetermined; validate with doublet/quality filtering and more donors.

## 2. Data at a glance

- 10,405 nuclei from one healthy donor, paired RNA (25,598 genes, 94.2% zeros) and ATAC (111,698 peaks, 91.8% zeros) in the same cells; no batch column.
- Reference labels (8 coarse types) come from a model run on RNA, so they are an imperfect yardstick; largest/smallest class ratio is 397× (15 megakaryocyte precursors, 39 plasma cells, 48 pDC in total).
- Both modalities carry type information (balanced accuracy of the reference labels from RNA 0.98, ATAC 0.91, chance 0.12).

![Data profile: left, cells per reference class (T cells and monocytes dominate); middle and right, total counts per cell for RNA and ATAC, with a low-count tail in both.](../outputs/generated_report_1_pbmc_multiome/profile.png){width=90%}

## 3. Analytical challenges

| challenge | evidence | why it matters here | how the plan handles it |
|:---|:---|:---|:---|
| Technical covariates (high) | Gene count explains 51% of the top RNA components' variation, 33 points beyond cell type; ATAC counts 11% (+37) | Clusters could reflect depth or quality | Per-cluster covariate checks, markers of flagged clusters, revision if driven |
| Class imbalance (high) | 397× ratio; rarest types 15–48 cells | Rare types merge into neighbours | Report cluster composition and totals |
| Modalities share only weak local structure | Neighbour overlap 0.030 vs 0.0013 random (24×) | Agreement cannot be assumed | Per-modality clusters + overlap per cluster |
| Noisy reference labels (medium) | 16% of fine labels with confidence < 0.5 | Labels are not truth | Use coarse labels as yardstick; wording "agreement with reference" |
| No batch column | — | Batch effects untestable | Limitation; technical covariates as proxy |

![Challenges: cells per class (log scale), share of each QC covariate explained by leading RNA/ATAC components (gene count highest, about 0.5), and reference-label signal per modality.](../outputs/generated_report_1_pbmc_multiome/challenges.png){width=90%}

## 4. Analysis plan
Cluster RNA, ATAC and both (three resolutions; criterion: stability ARI ≥ 0.7) → compare RNA and ATAC clusters (supported if best-match Jaccard ≥ 0.5) → marker genes/peaks per joint cluster (clear fold change, lineage genes) → technical check (cluster far from the median in a QC covariate with non-specific markers is technical).
**Revision 1:** cluster 4 had a very low RNA count; I planned to recluster with the first RNA component removed. **Revision 2:** that variant's first component had correlation −0.02 with depth, so it would not remove depth; the step was cancelled and cluster 4 was judged from ATAC support, QC and markers instead.

## 5. Decision path

| # | Step | Decision | Why |
|:---|:------|:------------------|:-------------------------|
| 1 | Goal | Find populations, markers, cross-modal support, technical drivers | Unsupervised discovery plus technical check; labels only a yardstick |
| 2 | Data prep | Standard normalisation per modality | RNA is overdispersed counts; ATAC near-binary, depth-linked first component |
| 3 | Challenges | Technical covariates and rare types matter most | Depth and gene count track PCs; rare cell types risk being merged |
| 4 | Plan | Cluster per modality and jointly, then markers | Discovery question; support and technical checks need per-modality clusters |
| 5 | Method | Graph clustering on RNA, ATAC, joint | Stability and technical drive come with clustering |
| 6 | Method | Compare RNA and ATAC clusters | Support by both data types needs partition overlap |
| 7 | Method | Marker tests per joint cluster | Defining genes and peaks per population |
| 8 | Analysis | Joint clusters stable; one low-depth cluster | Stability met; cluster 4 has far lower counts and generic markers |
| 9 | Adjust | Skip depth-drop recluster; first component isn't depth | RNA first component barely tracks depth, so dropping removes biology |
| 10 | Evaluate | Criteria outcomes for discovery | Report every planned criterion as met, failed or inconclusive |
| 11 | Recommend | Use ten populations; drop low-depth cluster | Lineage populations are stable and cross-modal; one cluster is depth-driven |

The turning point was cluster 4: its low RNA and ATAC counts, missing lineage markers and lack of ATAC support made it technical, and the planned depth correction proved inapplicable.

## 6. Results

### 6.1 What populations exist (joint clustering, resolution 0.8)
Twelve clusters with stability ARI 0.85 (lowest subsample 0.79) — **criterion met**. Stability was 0.90 for RNA alone and 0.76 for ATAC alone (also ≥ 0.7). Agreement with the 8 coarse reference labels is moderate (ARI 0.39, NMI 0.61) because clusters split T cells and monocytes more finely than the labels. Megakaryocyte precursors (15 cells) got no cluster of their own: **not recoverable**.

![Joint clusters: left, 12 clusters on the map (T-cell clusters 0, 2, 3, 4 bottom left; monocytes 1, 7 right; B cells 5 top left; small clusters 8–11 are separate islands); middle, reference labels; right, genes per cell, lowest in cluster 4.](../outputs/generated_report_1_pbmc_multiome/joint_clusters/cluster.png){width=90%}

### 6.2 What defines each population (top RNA markers; fold changes in the marker table)

| cluster | cells | markers (RNA) | reading |
|:---|---:|:---|:---|
| 0 | 2603 | INPP4B, RORA, LTB, IL32, IL7R | CD4 T (central memory/naive) |
| 2 | 2048 | BACH2, LEF1, BCL11B, MAML2, FOXP1 | naive T |
| 3 | 1091 | CCL5, NKG7, IL32, PRKCH, DUSP2 | cytotoxic T |
| 6 | 471 | GNLY, NKG7, PRF1, CD247, GZMB | NK/ILC |
| 1 | 2266 | LYZ, VCAN, PLXDC2, FCN1, NAMPT | classical monocytes |
| 7 | 334 | TCF7L2, FCGR3A, LST1, MTSS1, LYN | non-classical monocytes |
| 5 | 542 | BANK1, AFF3, MS4A1, RALGPS2, CD79A | B cells |
| 8 | 157 | HLA-DRB1, HLA-DRA, HLA-DPB1, HLA-DQA1, CST3 | dendritic cells |
| 10 | 51 | TCF4, EPHB1, PLD4, FCHSD2, APP | plasmacytoid DC |
| 11 | 46 | IGHA1, JCHAIN, MZB1, TXNDC5, ITM2C | plasma cells |
| 4 | 723 | PLCG2, JUN, ID2, MALAT1, HIST1H4C | no lineage identity; low depth (see 6.4) |
| 9 | 73 | RUNX1, RPS6, GAS5, RPL12, RPL18A | ribosomal; cannot tell |

Names for the lineage populations match known blood biology and the reference labels' majority types; this criterion is **met** for the ten populations and **inconclusive** for cluster 9. Marker peaks (accessibility) are listed in the appendix tables; for example cluster 3 has an open peak at CD8A and RUNX3, cluster 6 at GZMB, cluster 7 at MAFB, cluster 11 at TXNDC5.

![Marker heatmap of top RNA markers per joint cluster: each cluster lights up on its own markers; T-cell clusters share some genes.](../outputs/generated_report_1_pbmc_multiome/joint_markers_rna/markers.png){width=90%}

### 6.3 Which populations are supported by both data types
Two views. Joint vs ATAC clusters (partly circular, since ATAC is half of the joint input): 11 of 12 supported (Jaccard ≥ 0.5); only cluster 4 not (Jaccard 0.17). The more independent view, RNA-only vs ATAC-only clusters: ARI 0.46, NMI 0.60; 7 of 12 RNA clusters supported, 3 partial, 2 not. Supported by both: B cells (Jaccard 0.95), plasma cells (0.87), one monocyte group (0.84), the main monocyte cluster (0.63), NK/ILC (0.60), and two T-cell clusters (0.63, 0.57). Partial: the other T-cell clusters (0.35–0.44) and DC (0.40). Not supported: RNA cluster 4 (the low-depth cluster, 0.17) and a small 44-cell monocyte cluster (0.02). pDC (51 cells) is a distinct ATAC cluster (94% pure) but no separate RNA-only cluster at this resolution; the joint clustering recovers it. The T-cell subdivision is therefore only partly shared by the two data types. Criterion **met** for the lineage populations, **failed** for cluster 4 and fine T-cell substructure.

![Joint-versus-ATAC overlap: strong one-to-one blocks for clusters 5, 6, 7, 8, 10, 11 and 3; clusters 0 and 2 are split across two ATAC clusters; cluster 4 is spread thinly (labelled not supported).](../outputs/generated_report_1_pbmc_multiome/conc_joint_atac/concordance.png){width=60%}

### 6.4 Is the structure technical?
Cluster membership explains a large share of gene count (36–40% of variance for RNA counts and genes) and a smaller share of ATAC peaks (21%), and almost none of mitochondrial fraction (13%). Cluster 4 is the one cluster that looks technical: median RNA counts 490 vs about 2,200–2,600 in other T-cell clusters, median ATAC counts about 10,200 vs about 21,000–22,000, reference-label confidence 0.81 (1.00 elsewhere), non-specific markers (JUN, MALAT1, histone genes) and no ATAC support. It is **likely a low-depth/quality artefact** (criterion **failed** for this cluster). Clusters 8 (DC) and 11 (plasma) also have far-from-median counts, but these cell types are known to be larger and carry specific markers, so they are biology. Mitochondrial fraction is not a driver (no cluster far from median). Cluster 9 has high ATAC counts, ribosomal markers and only 73 cells; it could be a doublet or low-quality group, **cannot tell**.

## 7. Recommendations

- **Use with restrictions:** the joint clustering at resolution 0.8 as the population map, with ten populations as named above (stability 0.85; 11/12 supported by ATAC). Treat T-cell subdivisions as tentative (RNA vs ATAC ARI 0.46, partial support).
- **Do not use:** cluster 4 (723 cells) as a population; remove or re-examine it with depth filtering.
- **Cannot tell:** cluster 9, and megakaryocyte precursors (15 cells).
- Next steps: run doublet detection and a stricter depth/quality filter; collect more donors/batches; verify rare types (pDC 51, plasma 46 cells) with more cells.
- What would change this: if cluster 4 persists after depth filtering and shows lineage markers, it is a real state.

## 8. Limitations

- One donor, no batch column; batch effects cannot be tested.
- Reference labels are predicted from RNA and favour RNA; agreement with them is a yardstick, not accuracy.
- One random seed and three resolutions; rare clusters (< 100 cells) are fragile and supportive statistics are on small counts.
- Joint-vs-ATAC overlap is partly circular; the RNA-vs-ATAC comparison depends on both clusterings having comparable resolution.
- The depth-correction was not performed; the technical verdict for cluster 4 rests on QC, markers and ATAC non-support.

## Appendix A. Full decision log

1. **Goal** *(objective skill)* — Q1 what groups exist (cluster RNA, ATAC, joint); Q2 markers per group (differential on RNA and ATAC); Q3 supported by both modalities (concordance RNA vs ATAC clusters) and Q4 technical drivers (depth/mito/QC eta2 per cluster). Use-time: none, descriptive; both modalities allowed. Labels (CellTypist, predicted from RNA, noisy) are yardstick only. Criteria: Q1 clusters stable (ARI>=0.7 across resolutions/seeds); Q2 each population has markers with clear log-fold-change; Q3 population supported if RNA and ATAC clusters concordant (high per-group agreement); Q4 population technical if QC covariate explains it and markers are nonspecific.
   - *Evidence:* profile.json: 10405 cells, 8 coarse labels, smallest train class 11; rna 94.2% zeros, atac 91.8% zeros
   - *Alternatives rejected:* Supervised classification rejected: user asks for discovery, not prediction
2. **Data prep** *(preprocessing skill)* — rna: log1p_hvg2000_pca50; atac: tfidf_lsi50_drop1 (first component dropped, r=0.86 with depth)
   - *Evidence:* profile.json: rna 68% nonzeros equal 1; atac 10% equal 1 (but ATAC library 22774 median, 91.8% zeros); atac__tfidf_lsi50_drop1.json first_component_corr_with_depth=0.856
   - *Alternatives rejected:* no drop1: rejected since |r|>=0.7 so first component is depth
3. **Challenges** *(challenges skill)* — Kept: (1) technical_covariate high (rna n_genes R2 0.51 of top-10 PCs, beyond-label +33%; atac n_counts 0.11, +37%): check cluster eta2 and far-from-median clusters, inspect markers, revise preprocessing if driven; (2) class_imbalance high (397x; 15 Megakaryocyte, 39 Plasma, 48 pDC total): check whether rare types get own cluster, report total counts; (3) modality_agreement 24x random but only 0.03 overlap: per-modality clusters + concordance, not assume agreement; (4) label_uncertainty medium: say agreement with reference labels, coarse label for headline; (5) batch unknown: limitation, technical covariates are proxy. Noted: high_dimensional (use reduced features), missing none.
   - *Evidence:* challenges.json: n_genes_rna R2 0.51; n_counts_atac 0.11; imbalance 397x; kNN overlap 0.030 vs random 0.0013; signal rna label BA 0.98, atac 0.91
   - *Alternatives rejected:* Dismissed supervised-focused imbalance handling (class weighting) since no classifier is planned
4. **Plan** *(planning skill)* — A1 RNA clusters, A2 ATAC clusters, A3 joint clusters, A4 concordance, A5 markers (RNA+ATAC), A6 technical check; see analysis_plan.md
   - *Evidence:* challenges.json; analysis_plan.md
   - *Alternatives rejected:* learned joint embedding (train.py) rejected: no cross-modal question, budget unused
5. **Method** *(planning skill)* — cluster.py Leiden res 0.3,0.8,1.5 on rna PCA50, atac LSI49, both
   - *Evidence:* RNA balanced acc 0.98, ATAC 0.91 signal (challenges.json)
   - *Alternatives rejected:* kmeans: needs k; learned embedding: not needed
6. **Method** *(planning skill)* — concordance.py RNA vs ATAC, joint vs each, Jaccard>=0.5 = supported
   - *Evidence:* kNN overlap 0.030 vs random 0.0013
   - *Alternatives rejected:* kNN overlap only: not per population
7. **Method** *(planning skill)* — differential.py Wilcoxon one-vs-rest on RNA and ATAC for joint clusters
   - *Evidence:* raw counts, no preprocessing needed
   - *Alternatives rejected:* label-based markers only as sanity check
8. **Analysis** *(evaluation skill)* — Reported resolution 0.8 joint (12 clusters, stability 0.85; ATAC 0.76, RNA 0.90). Concordance joint vs ATAC 11/12 supported, RNA vs ATAC 7 supported/3 partial/2 not (ARI 0.457). Joint cluster 4 (723 cells, median RNA counts 490 vs ~2500, label_conf 0.81, markers JUN/ID2/MALAT1/HIST1H4C) is flagged technical-looking: criterion for technical drive FIRED. Cluster 9 (73) has ribosomal markers, high ATAC counts: ambiguous, uncertain. DC/plasma clusters have high counts but specific markers (HLA-DR, JCHAIN/MZB1): biology.
   - *Evidence:* joint_clusters/cluster_metrics.json; cluster_qc_medians.csv; conc_*/concordance.json; joint_markers_rna/markers.md
   - *Alternatives rejected:* res 0.3/1.5: less/more fragmented, 1.5 stability RNA 0.77
9. **Adjust** *(evaluation skill)* — Cancel A7; label joint cluster 4 as probable low-depth/low-quality artefact using ATAC non-support, QC medians, generic markers
   - *Evidence:* rna__log1p_hvg2000_pca50_drop1.json r=-0.02; conc_joint_atac c4 Jaccard 0.165 not supported; cluster_qc_medians.csv c4 RNA counts 490, ATAC counts 10209
   - *Alternatives rejected:* recluster excluding low-depth cells: cluster tools have no cell filter
10. **Evaluate** *(evaluation skill)* — Stability >=0.7 at 0.8: met (RNA 0.90, ATAC 0.76, joint 0.85). Support Jaccard>=0.5: met for 11/12 joint clusters vs ATAC, 7/12 RNA vs ATAC clusters; failed for T-cell subclusters c4 and (RNA c11, ATAC-side). Markers log2FC clear for lineage populations (T, mono, B, NK, DC, pDC, plasma): met; c9 ribosomal markers: inconclusive. Technical: failed for c4 (depth-driven). Megakaryocyte precursors (15 cells) get no cluster: not recoverable. Unclear whether c9 is platelet-like/doublet.
   - *Evidence:* cluster_metrics.json, concordance.json, markers.md in outputs
   - *Alternatives rejected:* none
11. **Recommend** *(reporting skill)* — Use joint clusters at 0.8 as populations except cluster 4 (likely low-depth artefact) and cluster 9 (cannot tell). Cross-modal support is solid for monocytes, B, NK/ILC, plasma, DC; T-cell subdivision is weakly supported. Megakaryocyte precursors not recoverable. Next steps: doublet detection, rerun with depth-filtered cells, add donors/batches.
   - *Evidence:* joint stability 0.85; joint vs ATAC 11/12 supported; RNA vs ATAC ARI 0.457, 7/12 supported; c4 RNA counts 490 vs ~2500
   - *Alternatives rejected:* Calling cluster 4 a new T-cell state: rejected, no lineage markers and ATAC does not support it

## Appendix B. Full analysis plan
# Analysis plan — generated_report_1_pbmc_multiome
Objective (user's words): "Find the cell populations in this blood sample using both gene expression and chromatin accessibility. Tell me what defines each population (marker genes), which populations are supported by both data types, and whether any of the structure is driven by technical factors such as sequencing depth or cell quality rather than biology."
Reading: Q1 what populations exist (unsupervised); Q2 what defines each (marker genes, plus marker peaks); Q3 which are supported by both RNA and ATAC; Q4 is structure technical.
Use-time constraint: none (descriptive); both modalities allowed. Label policy: CellTypist labels are predicted from RNA = noisy reference, yardstick only ("agreement with reference labels"); never used to form clusters.

## Challenges and how they are handled

| # | challenge | evidence | consequence | handled by |
|:---|:---|:---|:---|:---|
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

## Appendix C. Additional results
Per-cluster medians of QC covariates (joint clusters, resolution 0.8):

res_0.8,n_counts_rna,n_genes_rna,pct_mt,n_counts_atac,n_peaks_atac,label_conf,n,majority
0,2574.0,1362.0,7.12,22348.0,8645.0,1.0,2603,Tcm/Naive helper T cells
1,3750.5,1868.5,9.47,28544.5,11605.0,1.0,2266,Classical monocytes
2,2244.5,1225.5,7.77,21008.5,8257.5,1.0,2048,Tcm/Naive helper T cells
3,2244.0,1249.0,7.99,22062.0,8507.0,1.0,1091,Tem/Trm cytotoxic T cells
4,490.0,362.0,7.5,10209.0,4283.0,0.81,723,Tcm/Naive helper T cells
5,2594.0,1363.0,9.14,25071.0,9777.5,1.0,542,Memory B cells
6,2383.0,1393.0,7.83,21595.0,8427.0,1.0,471,CD16+ NK cells
7,5079.5,2287.5,10.91,27774.0,11240.5,1.0,334,Non-classical monocytes
8,6516.0,2610.0,10.29,34115.0,13590.0,1.0,157,DC2
9,3029.0,1562.0,8.49,42642.0,14027.0,1.0,73,Tcm/Naive helper T cells
10,4267.0,2144.0,6.98,32740.0,12749.0,1.0,51,pDC
11,10728.0,2772.0,7.19,31527.0,11738.5,1.0,46,Plasma cells


Top accessibility peaks per joint cluster:

| group | n | top markers |
|:---|---:|:---|
| c0 | 2603 | chr1:6460083-6460934 (ESPN;TNFRSF25), chr12:119988564-119989460 (BICDL1), chr15:69468206-69469128 (DRAIC), chr19:49500574-49501476 (RPS11), chr14:99603920-99604793 (AL160313.1;CCDC85C) |
| c1 | 2266 | chr6:44058424-44059566 (AL109615.2;AL109615.3), chr6:13302504-13303436 (AL008729.1), chr17:78442411-78443328 (DNAH17;DNAH17-AS1), chr3:46089194-46089992 (XCR1), chr9:107489491-107490392 (KLF4) |
| c10 | 51 | chr19:15197188-15197994 (NOTCH3), chr17:73560819-73561747 (AC124804.1;SDK2), chr6:4281554-4282471 (AL159166.1), chr1:31505645-31506525 (LINC01226), chr6:11730342-11731158 (ADTRP;AL022724.3) |
| c11 | 46 | chr7:131123857-131124794 (LINC-PINT;MKLN1), chr18:51153639-51154550 (MEX3C), chr20:62339434-62340341 (LAMA5;LAMA5-AS1), chr6:7910399-7911261 (TXNDC5), chr5:1294643-1295564 (TERT) |
| c2 | 2048 | chr17:82126424-82127354 (CCDC57), chr1:59814300-59815204 (HOOK1), chr6:111086974-111087872 (SLC16A10), chr11:60985911-60986812 (CD6), chr19:16368818-16369527 (AC020917.3;EPS15L1) |
| c3 | 1091 | chr2:86785950-86786671 (CD8A), chr1:24910851-24911755 (RUNX3), chr2:241762705-241763636 (AC114730.2;D2HGDH), chr17:47829593-47830459 (MRPL10), chr1:15949318-15950232 (ZBTB17) |
| c4 | 723 | chr19:18281284-18282209 (JUND), chr3:120094331-120095286 (AC092910.3;GSK3B), chr1:58783709-58784625 (JUN), chr4:8409191-8410120 (ACOX3), chr11:64778430-64779373 (AP001462.1;SF1) |
| c5 | 542 | chr16:88045656-88046572 (AC134312.3;BANP), chr2:231672397-231673266 (PTMA), chr14:64235488-64236422 (ESR2;SYNE2), chr16:88069208-88070088 (AC134312.3;BANP), chr10:48671199-48672120 (AC068898.1) |
| c6 | 471 | chr17:83083348-83084272 (METRNL), chr13:24618218-24619113 (ATP12A), chr1:24910851-24911755 (RUNX3), chr9:114369276-114370228 (AKNA), chr14:24633895-24634808 (AL136018.1;GZMB) |
| c7 | 334 | chr20:40688851-40689735 (MAFB), chr14:100553840-100554751 (BEGAIN), chr9:133855595-133856538 (SARDH;VAV2), chr17:1607080-1608005 (SLC43A2), chr5:172799890-172800812 (AC110011.1) |
| c8 | 157 | chr9:34986293-34987205 (DNAJB5-DT), chr6:44058424-44059566 (AL109615.2;AL109615.3), chr3:122233071-122233987 (CASR), chr20:47740456-47741311 (SULF2), chr17:78198683-78199616 (AFMID) |
| c9 | 73 | chr10:12265512-12266358 (AL512770.1), chr19:13102598-13103484 (LYL1), chr2:149069075-149069966 (LYPD6B), chr3:93470134-93471048 (nan), chr3:128603692-128604482 (LINC01565) |

![RNA-only clusters](../outputs/generated_report_1_pbmc_multiome/rna_clusters/cluster.png){width=90%}

![ATAC-only clusters](../outputs/generated_report_1_pbmc_multiome/atac_clusters/cluster.png){width=90%}

## Appendix D. Glossary

- **Leiden clustering:** groups cells by nearest-neighbour graph communities.
- **Stability ARI:** agreement between clusterings of random 80% subsamples and the full one; 1 = identical.
- **ARI / NMI:** agreement scores between two groupings (0 = chance, 1 = identical).
- **Jaccard overlap:** shared cells divided by combined cells of two clusters; ≥ 0.5 is "supported".
- **ATAC:** assay of open chromatin (accessible DNA regions, "peaks").
- **Marker:** gene or peak higher in a cluster than in the rest.
- **pDC / DC / ILC:** plasmacytoid dendritic / dendritic / innate lymphoid cells.
- **eta²:** share of a covariate's variance explained by cluster membership.

## Appendix E. Reproduce
Tool calls in the order the agent ran them (smoke tests and --help omitted):

```bash
python3 tools/inspect_data.py --data data/pbmc_multiome --out outputs/generated_report_1_pbmc_multiome
python3 tools/preprocess.py --data data/pbmc_multiome --out outputs/generated_report_1_pbmc_multiome --modality rna --spec log1p_hvg2000_pca50
python3 tools/preprocess.py --data data/pbmc_multiome --out outputs/generated_report_1_pbmc_multiome --modality atac --spec tfidf_lsi50_drop1
python3 tools/diagnose.py --data data/pbmc_multiome --out outputs/generated_report_1_pbmc_multiome --features rna:log1p_hvg2000_pca50,atac:tfidf_lsi50_drop1
python3 tools/cluster.py --data data/pbmc_multiome --out outputs/generated_report_1_pbmc_multiome/rna_clusters --inputs rna:log1p_hvg2000_pca50 --resolutions 0.3,0.8,1.5 --plot-resolution 0.8
python3 tools/cluster.py --data data/pbmc_multiome --out outputs/generated_report_1_pbmc_multiome/atac_clusters --inputs atac:tfidf_lsi50_drop1 --resolutions 0.3,0.8,1.5 --plot-resolution 0.8
python3 tools/cluster.py --data data/pbmc_multiome --out outputs/generated_report_1_pbmc_multiome/joint_clusters --inputs rna:log1p_hvg2000_pca50,atac:tfidf_lsi50_drop1 --resolutions 0.3,0.8,1.5 --plot-resolution 0.8
python3 tools/concordance.py --data data/pbmc_multiome --out outputs/generated_report_1_pbmc_multiome/conc_rna_atac --a outputs/generated_report_1_pbmc_multiome/rna_clusters/clusters.csv:res_0.8 --b outputs/generated_report_1_pbmc_multiome/atac_clusters/clusters.csv:res_0.8 --names "RNA clusters,ATAC clusters"
python3 tools/concordance.py --data data/pbmc_multiome --out outputs/generated_report_1_pbmc_multiome/conc_joint_rna --a outputs/generated_report_1_pbmc_multiome/joint_clusters/clusters.csv:res_0.8 --b outputs/generated_report_1_pbmc_multiome/rna_clusters/clusters.csv:res_0.8 --names "Joint,RNA"
python3 tools/concordance.py --data data/pbmc_multiome --out outputs/generated_report_1_pbmc_multiome/conc_joint_atac --a outputs/generated_report_1_pbmc_multiome/joint_clusters/clusters.csv:res_0.8 --b outputs/generated_report_1_pbmc_multiome/atac_clusters/clusters.csv:res_0.8 --names "Joint,ATAC"
python3 tools/differential.py --data data/pbmc_multiome --out outputs/generated_report_1_pbmc_multiome/joint_markers_rna --modality rna --groups outputs/generated_report_1_pbmc_multiome/joint_clusters/clusters.csv:res_0.8
python3 tools/differential.py --data data/pbmc_multiome --out outputs/generated_report_1_pbmc_multiome/joint_markers_atac --modality atac --groups outputs/generated_report_1_pbmc_multiome/joint_clusters/clusters.csv:res_0.8
python3 tools/preprocess.py --data data/pbmc_multiome --out outputs/generated_report_1_pbmc_multiome --modality rna --spec log1p_hvg2000_pca50_drop1
```
