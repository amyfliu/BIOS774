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
