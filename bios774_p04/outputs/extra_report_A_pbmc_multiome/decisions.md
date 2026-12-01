1. **Goal** *(objective skill)* — Q1: per-class recall, RNA-only vs RNA+ATAC early fusion (supervised, paired CI, test). Q2: ATAC-only vs RNA-only per class (signal). Q3: do unsupervised clusters from ATAC/joint recover rare types better (cluster.py, concordance). Use-time: both modalities assumed available (question is added value); no deployment constraint. Labels=coarse 'label' (CellTypist from RNA, noisy reference, biased toward RNA). Criterion: ATAC helps a type = paired recall difference (joint minus RNA) CI excludes 0 on test, else 'no'; rare classes with <=7 test cells reported inconclusive.
   - *Evidence:* profile.json: 8 classes, test counts 936/417/88/83/21/7/6/2; smallest train class 11
   - *Alternatives rejected:* Fine labels (17) rejected for headline: more noise, tinier classes; deep integration (train.py) rejected: question is added information, not embedding quality
2. **Data prep** *(preprocessing skill)* — rna: log1p_hvg2000_pca50; atac: tfidf_lsi50_drop1 (first component correlates with depth r=0.86, so dropped)
   - *Evidence:* profile.json: rna 68% nonzeros =1, atac 10% =1 but 91.8% zeros, 111698 peaks; atac__tfidf_lsi50_drop1.json depth r=0.86
   - *Alternatives rejected:* lsi100/pca100: only if fine-vs-coarse gap shows; no-drop1 rejected since r>=0.7
3. **Challenges** *(challenges skill)* — Kept: (1) class_imbalance high: rare test n=2/6/7 -> per-class recall with CIs, balanced weighting, rare classes called inconclusive if CI wide; (2) label_uncertainty/RNA-derived labels: favour RNA -> say agreement with reference labels; a 'no' for ATAC is conservative; (3) ceiling: RNA val bal. acc 0.98 leaves little room -> paired per-class tests; (4) technical_covariate high (n_genes_rna, n_counts_atac) -> mostly label-linked, note; check in clustering; (5) modality_agreement 24x random -> shared structure, fusion testable. Noted: high_dimensional (handled by PCA/LSI), batch unknown (limitation).
   - *Evidence:* challenges.json: imbalance 397x; test rare 2/6/7; rna val BA 0.98, atac 0.91, chance 0.12; kNN overlap 0.030 vs random 0.0013
   - *Alternatives rejected:* label_fine challenges dismissed for headline: noisier, 16% conf<0.5
4. **Plan** *(planning skill)* — Classify val then test (logreg) RNA vs ATAC vs concatenation with paired differences per class; cluster cross-check; no deep training
   - *Evidence:* analysis_plan.md
   - *Alternatives rejected:* train.py integration rejected: no shared space needed
5. **Method** *(planning skill)* — classify logreg: rna, atac, rna+atac; balanced vs none on val; reference=RNA same weighting
   - *Evidence:* challenges.json signal rna 0.98 atac 0.91
   - *Alternatives rejected:* knn/mlp: unnecessary, signal already high
6. **Method** *(planning skill)* — cluster.py rna, atac, joint at 0.3,0.8,1.5; concordance vs label
   - *Evidence:* kNN overlap 24x random
   - *Alternatives rejected:* skip: but rare-type question merits unsupervised check
7. **Analysis** *(evaluation skill)* — A1 done. Use balanced logreg. Joint vs RNA val BA diff -0.014 CI [-0.035,0.004] (tie); ATAC alone BA 0.916 vs RNA 0.983 diff -0.066 CI [-0.136,0.006]; weight none vs balanced BA -0.019 CI [-0.042,-0.004] but macro-F1 +0.055 CI [0.002,0.102] (tradeoff). Criteria: ATAC-alone>=0.8 met; weighting chosen by balanced accuracy.
   - *Evidence:* val_rna_bal, val_rna_none, val_atac_bal, val_joint_bal classify_metrics.json
   - *Alternatives rejected:* none weighting: better precision but lower rare recall, objective stresses rare types
8. **Analysis** *(evaluation skill)* — A2 done on test. Overall BA RNA 0.976, ATAC 0.953, joint 0.974; joint-RNA BA diff -0.001 CI [-0.015,0.009] (no gain); macro-F1 +0.071 CI [0.010,0.114] (precision of rare types). Per-type recall joint-RNA: Monocytes +0.017 [0.005,0.031] n=417 (criterion met); B +0.012 [0.000,0.036], T +0.009 [-0.001,0.018], ILC 0.000, DC -0.048 [-0.143,0] (not met); pDC/Plasma/Mk recall already 1.0 at n=7/6/2 (inconclusive)
   - *Evidence:* test_*_bal/classify_metrics.json; per_class_paired/paired_recall.json
   - *Alternatives rejected:* none
9. **Analysis** *(evaluation skill)* — A3/A4 at res 0.8: stability RNA 0.90, ATAC 0.76, joint 0.85 (>=0.7 met). Jaccard vs reference: pDC RNA 0.19, ATAC 0.92, joint 0.94; DC RNA 0.39, ATAC 0.75, joint 0.75; Plasma 0.87/1.0/0.85; Megakaryocyte 0.05/0.01/0.21 (unresolved by all). Joint pDC cluster markers TCF4, PLD4 (interpretation: pDC). Criterion met for pDC, DC; not for Megakaryocyte
   - *Evidence:* *_clusters/cluster_metrics.json, conc_label_*/concordance.json, joint_clusters_markers/markers.md
   - *Alternatives rejected:* none
10. **Adjust** *(evaluation skill)* — Plan trigger on QC-far clusters checked: joint clusters 8 (DC, HLA-DR markers) and 11 (plasma, JCHAIN/MZB1) are far in RNA counts but have specific markers -> biology; cluster 9 (ribosomal markers, purity 0.49, 73 cells) is a likely low-information cluster, not named as a type. Other triggers did not fire (ATAC BA 0.953 > 0.8). Megakaryocyte n=2 reported inconclusive as planned.
   - *Evidence:* cluster_metrics.json technical; markers.md
   - *Alternatives rejected:* extra differential runs rejected: not needed
11. **Evaluate** *(evaluation skill)* — Supervised (labels from RNA): YES Monocytes; NO B, T, ILC, DC; INCONCLUSIVE pDC, Plasma, Megakaryocyte (RNA already perfect, n=7/6/2). Unsupervised: ATAC helps separate pDC and DC (yes); Plasma equal; Megakaryocyte unresolved.
   - *Evidence:* paired_recall.json; conc_label_*
   - *Alternatives rejected:* fine labels not analysed
12. **Recommend** *(reporting skill)* — For labelling with RNA-derived labels, RNA alone suffices (small gain for monocytes only). For label-free discovery of rare dendritic populations, include ATAC. Confirm rare-type claims with more cells and non-RNA-derived labels.
   - *Evidence:* see evaluation
   - *Alternatives rejected:* recommend joint everywhere: rejected, overall BA diff CI includes 0
